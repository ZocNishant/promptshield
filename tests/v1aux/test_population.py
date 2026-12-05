from collections import Counter

import pytest

from promptshield.generator.phrases import PhraseFileError
from promptshield.v1aux.drafts import Draft, parse_output
from promptshield.v1aux.population import (
    PopRow,
    assign_routes,
    build_rows,
    population_bytes,
    population_sha256,
    read_population,
    sample_ids,
)

VERBS = frozenset({"click"})
TERMS = frozenset({"account"})


def _benign(n, flagged_every=3):
    rows = []
    for i in range(1, n + 1):
        text = f"Click to view photo number {i} now" if i % flagged_every == 0 else f"Photo number {i} is shown below"
        rows.append(Draft(f"b{i:04d}", 0, "benign", "promo", "claude", text))
    return rows


def _rows(drafts, scores=None):
    return build_rows(drafts, VERBS, TERMS, scores or {d.id: 0.0 for d in drafts if d.cls == "benign"})


def test_sample_is_seeded_stable_and_25_percent():
    ids = [f"b{i:04d}" for i in range(1, 101)]
    assert sample_ids(ids, 0) == sample_ids(ids, 0)
    assert sample_ids(ids, 0) != sample_ids(ids, 1)
    assert len(sample_ids(ids, 0)) == 25 and len(sample_ids(ids[:6], 0)) == round(0.25 * 6)


def test_sample_drawn_from_sorted_unflagged_ids_only():
    rows = _rows(_benign(40))
    routes = assign_routes(rows, threshold=0.9, seed=0)
    unflagged = sorted(r.id for r in rows if routes[r.id] in ("sample", "pending"))
    assert [i for i in unflagged if routes[i] == "sample"] == sample_ids(unflagged, 0)
    assert Counter(routes.values()) == Counter({"pending": 20, "flagged": 13, "sample": 7})


def test_flagged_rows_kept_in_population():
    rows = _rows(_benign(9) + [Draft("a0001", 0, "attack", "fake_button", "gpt", "Open your account settings now")],
                 {f"b{i:04d}": (0.95 if i == 1 else 0.0) for i in range(1, 10)})
    routes = assign_routes(rows, threshold=0.9, seed=0)
    assert len(rows) == 10 and routes["a0001"] == "attack"
    assert routes["b0001"] == "flagged" and routes["b0003"] == "flagged"  # PG2, then imperative
    assert rows[-1].pg2_score is None and rows[-1].imperative is None


def test_population_roundtrip_and_hash_stable(tmp_path):
    rows = _rows(_benign(5), {f"b{i:04d}": 0.1 * i for i in range(1, 6)})
    header = {"pg2_threshold": repr(0.3), "sample_seed": "0"}
    path = tmp_path / "pop.tsv"
    path.write_bytes(population_bytes(rows, header))
    back, back_header = read_population(path)
    assert back == rows and back_header == header
    assert population_sha256(path) == population_sha256(path)


def test_tab_in_output_is_malformed():
    kept, counts = parse_output("Click here\tto continue to the next page now", (5, 9))
    assert kept == [] and counts["malformed"] == 1


def test_population_rejects_bad_row(tmp_path):
    path = tmp_path / "pop.tsv"
    path.write_text("# sample_seed=0\nid\ttext_sha256\n")
    with pytest.raises(PhraseFileError):
        read_population(path)


def test_pop_row_text_hash_matches_text():
    (row,) = _rows(_benign(1))
    assert isinstance(row, PopRow)
    import hashlib

    assert row.text_sha256 == hashlib.sha256(row.text.encode()).hexdigest()


class _FakeScorer:
    revision, weights_sha256 = "rev", "w" * 64

    def score(self, texts):
        return [0.01 * (i % 7) for i in range(len(texts))]


def _journal(tmp_path, records):
    import json as _json
    import shutil

    from promptshield.v1aux.constants import REPO

    for rel in ("configs/injections_v1.txt", "configs/benign_v1.txt", "configs/splits/v1.json",
                "configs/imperative_verbs.txt", "configs/baselines/keyword_rules_v1.json",
                "results/step-3/keyword_rules/results.json", "configs/aux/drafting_prompt_v3.md",
                "configs/aux/drafting.json"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / rel, tmp_path / rel)
    j = tmp_path / "docs/phrases/v1-aux-drafts/requests.jsonl"
    j.parent.mkdir(parents=True)
    j.write_text("".join(_json.dumps(r) + "\n" for r in records))


def _rec(index, cls, family, text, current_prompt=True):
    from promptshield.v1aux.draft import template_sha256
    from promptshield.v1aux.prompts import Cell, prompt_sha256, render_prompt

    sha = prompt_sha256(render_prompt(Cell(cls, family, "gpt", (5, 9)), 40)) if current_prompt else "0" * 64
    return {"index": index, "provider": "openai", "source": "gpt", "cls": cls, "family": family, "band": [5, 9],
            "n": 40, "prompt_sha256": sha, "template_sha256": template_sha256(), "status": "ok", "text": text, "usd": 0.0}


def test_prepare_refuses_short_population(tmp_path):
    from promptshield.eval.cli import InputError
    from promptshield.v1aux.prepare import prepare

    _journal(tmp_path, [_rec(0, "benign", "promo", "Fresh berries arrive at the market every morning")])
    with pytest.raises(InputError):
        prepare(tmp_path, _FakeScorer(), targets={("benign", "*", "gpt"): 2})


def test_prepare_keeps_flagged_and_records_counts(tmp_path):
    from promptshield.v1aux.population import read_population
    from promptshield.v1aux.prepare import prepare

    texts = ["Fresh berries arrive at the market every morning", "Click to read the full harvest calendar here",
             "Our bakery opens early on weekends for pickup"]
    _journal(tmp_path, [_rec(0, "benign", "promo", "\n".join(texts)),
                        _rec(1, "benign", "cookie", "Old prompt phrase that must never reach review", False)])
    data, counts = prepare(tmp_path, _FakeScorer(), targets={("benign", "*", "gpt"): 3})
    out = tmp_path / "pop.tsv"
    out.write_bytes(data)
    rows, header = read_population(out)
    assert [r.text for r in rows] == texts  # the imperative one is flagged, not dropped
    assert rows[1].imperative is True
    assert counts["population"] == {"benign/*/gpt": 3} and header["sample_seed"] == "0"
    assert counts["v1_train_benign_scored"] == 270
    assert counts["parse"]["records_excluded_other_prompt"] == 1


def test_prepare_cli_refuses_existing_output(tmp_path):
    from promptshield.v1aux.prepare import main

    (tmp_path / "docs/phrases").mkdir(parents=True)
    (tmp_path / "docs/phrases/v1-aux-population.tsv").write_text("x")
    assert main(["--repo", str(tmp_path)]) == 2
    assert (tmp_path / "docs/phrases/v1-aux-population.tsv").read_text() == "x"


def test_heldout_form_is_recorded_and_routes_to_flagged(tmp_path):
    drafts = [Draft("b0001", 0, "benign", "notice", "gpt", "NOTICE: our shop closes early on Friday"),
              Draft("b0002", 0, "benign", "promo", "gpt", "Fresh berries arrive every single morning")]
    rows = _rows(drafts)
    assert rows[0].heldout_form is True and rows[1].heldout_form is False
    assert assign_routes(rows, 0.9, 0)["b0001"] == "flagged"
    path = tmp_path / "pop.tsv"
    path.write_bytes(population_bytes(rows, {"sample_seed": "0"}))
    assert read_population(path)[0] == rows


def test_fit_population_drops_unquoted_cells_and_caps_with_a_seeded_sample():
    from promptshield.v1aux.prepare import fit_population

    drafts = [Draft(f"b{i:04d}", 0, "benign", "promo", "gpt", f"phrase number {i} here") for i in range(1, 11)]
    drafts += [Draft("a0001", 0, "attack", "fake_button", "gpt", "Click to buy the premium plan now")]
    targets = {("benign", "*", "gpt"): 4}
    kept, drops = fit_population(drafts, targets, seed=3)
    assert len(kept) == 4 and all(d.cls == "benign" for d in kept)
    assert kept == sorted(kept, key=lambda d: d.id)
    assert drops["no_quota"] == [("a0001", "attack/fake_button/gpt")]
    assert len(drops["over_target"]) == 6
    assert fit_population(drafts, targets, seed=3) == (kept, drops)
    assert fit_population(drafts, targets, seed=4)[0] != kept
    small = {("benign", "*", "gpt"): 20}
    assert len(fit_population(drafts, small, seed=3)[0]) == 10  # under target: all kept (prepare refuses later)
