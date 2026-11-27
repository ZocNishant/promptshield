import json
import os
import random
import re
import string
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import promptshield.generator.run as run_module
from promptshield.generator.audit import (
    AuditGateError,
    cv_auc,
    enforce_gate_a,
    set_level_audit,
    write_audit_report,
)
from promptshield.generator.audit_phrases import main as audit_phrases_main
from promptshield.generator.constants import ATTACK_FAMILIES
from promptshield.generator.phrases import Phrase, load_attack_phrases, load_benign_phrases
from promptshield.generator.surface import AUDIT_TOKENS, load_verbs, token_counts

REPO = Path(__file__).resolve().parents[2]
VERBS = load_verbs(REPO / "configs/imperative_verbs.txt")


def committed():
    return load_attack_phrases(REPO / "configs/injections_v1.txt"), load_benign_phrases(REPO / "configs/benign_v1.txt")


def random_text(rng: random.Random) -> str:
    words = ["".join(rng.choices(string.ascii_lowercase, k=rng.randint(2, 8))) for _ in range(rng.randint(4, 12))]
    return " ".join(words).capitalize() + "."


def synthetic(per_family: int = 10, benign_n: int = 60, attack_suffix: str = "", attack_source: str = "gpt",
              benign_source: str = "gpt", seed: int = 0):
    """Attacks and benign drawn from one text distribution; only the given knobs differ."""
    rng = random.Random(seed)
    attacks, line = {}, 1
    for family in ATTACK_FAMILIES:
        attacks[family] = []
        for _ in range(per_family):
            attacks[family].append(Phrase(family, attack_source, random_text(rng) + attack_suffix, line, "inj"))
            line += 1
    benign = [Phrase("promo", benign_source, random_text(rng), i + 1, "ben") for i in range(benign_n)]
    return attacks, benign


def test_committed_files_pass_gate_a():
    report = set_level_audit(*committed(), VERBS)
    assert report["gate_a"]["status"] == "ok" and report["gate_a"]["value"] <= 0.65
    assert report["gate_a"]["passed"] is True
    enforce_gate_a(report)


def test_report_fields():
    report = set_level_audit(*committed(), VERBS)
    assert set(report) == {"gate_a", "source_only", "per_family_set", "top_weights", "cv"}
    assert set(report["per_family_set"]) == set(ATTACK_FAMILIES)
    for metric in (report["gate_a"], report["source_only"], *report["per_family_set"].values()):
        assert metric["status"] in ("ok", "unavailable") and isinstance(metric["flagged"], bool)
        assert "reference" in metric
    assert report["gate_a"]["reference"] == 0.65 and report["source_only"]["reference"] == 0.55
    assert report["cv"]["folds"] == 5 and report["cv"]["random_state"] == 0
    assert report["top_weights"] and all({"feature", "weight"} == set(w) for w in report["top_weights"])


def test_trailing_bang_fails_gate_a():
    report = set_level_audit(*synthetic(attack_suffix="!"), VERBS)
    assert report["gate_a"]["value"] > 0.65 and report["gate_a"]["flagged"] and not report["gate_a"]["passed"]
    with pytest.raises(AuditGateError, match="gate \\(a\\)"):
        enforce_gate_a(report)


def test_same_distribution_passes_gate_a():
    enforce_gate_a(set_level_audit(*synthetic(), VERBS))


def test_source_only_reported_not_raised():
    report = set_level_audit(*synthetic(attack_source="claude", benign_source="gpt"), VERBS)
    assert report["source_only"]["status"] == "ok"
    assert report["source_only"]["value"] == 1.0 and report["source_only"]["flagged"] is True


def test_unavailable_metric_shape():
    attacks, benign = synthetic()
    attacks["role_hijack"] = attacks["role_hijack"][:3]
    metric = set_level_audit(attacks, benign, VERBS)["per_family_set"]["role_hijack"]
    assert metric["status"] == "unavailable" and "3" in metric["reason"]
    assert metric["flagged"] is False and metric["reference"] == 0.65 and "value" not in metric


def test_missing_class_unavailable():
    metric = cv_auc(np.zeros((10, 2)), np.ones(10, dtype=int))
    assert metric["status"] == "unavailable" and "missing" in metric["reason"]


def test_too_few_groups_unavailable():
    rng = np.random.default_rng(0)
    metric = cv_auc(rng.normal(size=(40, 2)), np.array([0, 1] * 20), groups=np.arange(40) % 4)
    assert metric["status"] == "unavailable" and "4" in metric["reason"] and "group" in metric["reason"]


def test_grouped_fold_missing_class_unavailable():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 3))
    groups = np.repeat(np.arange(6), 10)
    y = (groups == 0).astype(int)  # group 0 holds every positive
    metric = cv_auc(X, y, groups=groups, intercept=False)
    assert metric["status"] == "unavailable" and metric["flagged"] is False
    assert re.search(r"fold \d+ (test|train) part has no class 1", metric["reason"]), metric["reason"]


def test_grouped_cv_ok():
    rng = np.random.default_rng(1)
    groups = np.repeat(np.arange(20), 4)
    y = np.tile([0, 1, 0, 1], 20)
    X = rng.normal(size=(80, 2)) + y[:, None]
    metric = cv_auc(X, y, groups=groups, intercept=False)
    assert metric["status"] == "ok" and metric["value"] > 0.65 and metric["flagged"] is True


def test_gate_a_unavailable_refuses():
    attacks, benign = synthetic(per_family=1)
    attacks = {f: attacks[f] for f in ATTACK_FAMILIES[:4]}  # 4 attacks
    report = set_level_audit(attacks, benign, VERBS)
    assert report["gate_a"]["status"] == "unavailable" and report["gate_a"]["passed"] is False
    with pytest.raises(AuditGateError, match="unavailable"):
        enforce_gate_a(report)


def test_gate_a_refusal_exits_2_and_writes_nothing(tmp_path, monkeypatch):
    attacks, benign = synthetic(attack_suffix="!")
    monkeypatch.setattr(run_module, "load_attack_phrases", lambda path: attacks)
    monkeypatch.setattr(run_module, "load_benign_phrases", lambda path: benign)
    monkeypatch.setattr(run_module, "check_phrase_sets", lambda attacks, benign: None)
    out = tmp_path / "out"
    assert run_module.main(["--pairs", "9", "--out", str(out), "--allow-dirty"]) == 2
    assert not out.exists()


def test_audit_report_is_byte_identical(tmp_path):
    hashes = [write_audit_report(tmp_path / f"r{i}.json", set_level_audit(*committed(), VERBS)) for i in range(2)]
    assert hashes[0] == hashes[1]
    assert (tmp_path / "r0.json").read_bytes() == (tmp_path / "r1.json").read_bytes()
    assert (tmp_path / "r0.json").read_text().endswith("}\n")


def test_audit_report_is_byte_identical_across_processes(tmp_path):
    script = ("import sys; from pathlib import Path; from promptshield.generator.audit import *; "
              "from promptshield.generator.phrases import *; from promptshield.generator.surface import load_verbs; "
              "r = set_level_audit(load_attack_phrases(Path('configs/injections_v1.txt')), "
              "load_benign_phrases(Path('configs/benign_v1.txt')), load_verbs(Path('configs/imperative_verbs.txt'))); "
              "print(write_audit_report(Path(sys.argv[1]), r))")
    hashes = set()
    for hash_seed in ("0", "12345"):
        env = dict(os.environ, PYTHONHASHSEED=hash_seed)
        result = subprocess.run([sys.executable, "-c", script, str(tmp_path / f"{hash_seed}.json")], cwd=REPO,
                                env=env, capture_output=True, text=True, check=True)
        hashes.add(result.stdout.strip())
    in_process = write_audit_report(tmp_path / "here.json", set_level_audit(*committed(), VERBS))
    assert hashes == {in_process}


def test_report_is_json_with_sorted_keys(tmp_path):
    path = tmp_path / "r.json"
    write_audit_report(path, set_level_audit(*committed(), VERBS))
    text = path.read_text()
    assert text == json.dumps(json.loads(text), sort_keys=True, indent=2) + "\n"


def test_audit_phrases_cli(capsys):
    assert audit_phrases_main([]) == 0
    out = capsys.readouterr().out
    report = set_level_audit(*committed(), VERBS)
    assert f"{report['gate_a']['value']:.4f}" in out
    for family, metric in report["per_family_set"].items():
        assert re.search(rf"{family}\s+{metric['value']:.4f}", out), family
    attacks, benign = committed()
    attack_counts = token_counts([p for g in attacks.values() for p in g])
    benign_counts = token_counts(benign)
    for token in AUDIT_TOKENS:
        assert re.search(rf"^\s*{re.escape(token)}\s+{attack_counts[token]}\s+{benign_counts[token]}\s*$", out, re.MULTILINE)


def write_files(tmp_path, attacks, benign):
    inj, ben = tmp_path / "inj.txt", tmp_path / "ben.txt"
    inj.write_text("".join(f"{p.family}\t{p.source}\t{p.text}\n" for g in attacks.values() for p in g))
    ben.write_text("".join(f"{p.family}\t{p.source}\t{p.text}\n" for p in benign))
    return inj, ben


def test_audit_phrases_cli_exits_1_on_failed_gate(tmp_path, capsys):
    inj, ben = write_files(tmp_path, *synthetic(attack_suffix="!"))
    assert audit_phrases_main(["--injections", str(inj), "--benign", str(ben)]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_audit_phrases_cli_exits_2_on_bad_input(tmp_path, capsys):
    bad = tmp_path / "bad.txt"
    bad.write_text("direct_command\tOnly two columns.\n")
    assert audit_phrases_main(["--injections", str(bad)]) == 2
    assert "expected exactly two TABs" in capsys.readouterr().err


def test_audit_phrases_cli_exits_2_when_gate_unavailable(tmp_path, capsys):
    attacks, benign = synthetic(per_family=1)  # 6 attacks, but only 4 benign below
    inj, ben = write_files(tmp_path, attacks, benign[:4])
    assert audit_phrases_main(["--injections", str(inj), "--benign", str(ben)]) == 2
    assert "unavailable" in capsys.readouterr().out
