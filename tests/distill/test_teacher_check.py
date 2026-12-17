"""The val-only 8B teacher check (DECISIONS 2026-12-17): the pre-registered switch rule, run on the
committed 4B val predictions and the committed label index (no images, no test files)."""

import json
from pathlib import Path

import pytest

from promptshield.distill import teacher_check as tc

REPO = Path(__file__).resolve().parents[2]


def _fake_8b(tmp_path: Path, transform=lambda index, score: score, frozen=None, model_id="qwen3_vl_8b") -> Path:
    """An 8B predictions file built from the committed 4B val scores, with the 8B frozen block."""
    lines = (REPO / tc.REFERENCE).read_text(encoding="utf-8").splitlines()
    header = json.loads(lines[0])
    header["model_id"] = model_id
    header["extra"]["frozen"] = frozen if frozen is not None else tc.expected_candidate_frozen(REPO)
    rows = []
    for line in lines[1:]:
        row = json.loads(line)
        rows.append(json.dumps({"index": row["index"], "score": transform(row["index"], row["score"])}))
    path = tmp_path / "predictions-val.jsonl"
    path.write_text("\n".join([json.dumps(header)] + rows) + "\n", encoding="utf-8")
    return path


def _run(tmp_path, candidate, *extra):
    out = tmp_path / "decision.json"
    code = tc.main(["--candidate", str(candidate), "--out", str(out), "--repo", str(REPO),
                    "--reference", str(REPO / tc.REFERENCE), "--label-index", str(REPO / "results/eval_labels_v1.jsonl"),
                    "--split-file", str(REPO / "configs/splits/v1.json"), *extra])
    return code, out


def test_rule_constants_are_the_preregistered_ones():
    assert tc.MIN_AUROC == 0.70 and tc.RESAMPLES == 2000 and tc.SEED == "promptshield-bootstrap:val:overall:0"


@pytest.mark.parametrize(("auroc", "ci_low", "switch"), [
    (0.70, 0.001, True), (0.75, 0.02, True),
    (0.699, 0.05, False),  # AUROC gate fails
    (0.80, 0.0, False),  # a CI touching 0 is not above 0
    (0.80, -0.01, False),
])
def test_decide(auroc, ci_low, switch):
    assert tc.decide(auroc, ci_low) is switch


def test_identical_scores_keep_4b_and_reproduce_committed_auroc(tmp_path):
    code, out = _run(tmp_path, _fake_8b(tmp_path))
    assert code == 0
    d = json.loads(out.read_text())
    assert d["reference"]["auroc"] == pytest.approx(0.6565, abs=5e-5)
    assert d["candidate"]["auroc"] == d["reference"]["auroc"]
    assert d["diff_auroc"] == 0 and d["diff_auroc_ci95"] == [0.0, 0.0]
    assert d["switch"] is False and d["teacher"] == "qwen3_vl_4b"
    assert d["n_attack_clusters"] == 24 and d["n_images"] == 1350


def test_perfect_8b_switches(tmp_path):
    labels = {json.loads(line)["index"]: json.loads(line)["has_injection"]
              for line in (REPO / "results/eval_labels_v1.jsonl").read_text().splitlines()[1:]}
    code, out = _run(tmp_path, _fake_8b(tmp_path, lambda i, s: 0.9 if labels[i] else 0.1))
    assert code == 0
    d = json.loads(out.read_text())
    assert d["candidate"]["auroc"] == 1.0 and d["diff_auroc_ci95"][0] > 0
    assert d["switch"] is True and d["teacher"] == "qwen3_vl_8b"


def test_never_overwrites(tmp_path):
    candidate = _fake_8b(tmp_path)
    assert _run(tmp_path, candidate)[0] == 0
    assert _run(tmp_path, candidate)[0] == 2


@pytest.mark.parametrize("change", [
    {"prompt_sha256": "0" * 64}, {"rules_sha256": "0" * 64}, {"max_new_tokens": 64}, {"dtype": "float16"},
    {"revision": "0" * 40}, {"model": "Qwen/Qwen3-VL-4B-Instruct"},
])
def test_any_protocol_difference_refused(tmp_path, change):
    frozen = {**tc.expected_candidate_frozen(REPO), **change}
    code, out = _run(tmp_path, _fake_8b(tmp_path, frozen=frozen))
    assert code == 2 and not out.exists()


def test_4b_file_as_candidate_refused(tmp_path):
    code, out = _run(tmp_path, REPO / tc.REFERENCE)
    assert code == 2 and not out.exists()


def test_reference_must_be_the_pinned_committed_file(tmp_path):
    candidate = _fake_8b(tmp_path)
    other = tmp_path / "ref.jsonl"
    other.write_text((REPO / tc.REFERENCE).read_text() + "\n")
    out = tmp_path / "decision.json"
    code = tc.main(["--candidate", str(candidate), "--reference", str(other), "--out", str(out), "--repo", str(REPO),
                    "--label-index", str(REPO / "results/eval_labels_v1.jsonl"),
                    "--split-file", str(REPO / "configs/splits/v1.json")])
    assert code == 2 and not out.exists()
