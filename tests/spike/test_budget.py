"""Task 7: the spec's budget formulas and go/reopen decisions, from a hand-built report."""

import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from fixtures import NAMES, part, report

from promptshield.spike import budget
from promptshield.spike.configs import SpikeInputError


def test_t_upd_takes_max_and_names_term():
    cases = [({"gpu_s": 0.5, "loader_ips": 1000, "e2e_s": 0.4}, 0.5, "gpu_mean"),
             ({"gpu_s": 0.5, "loader_ips": 16, "e2e_s": 0.4}, 1.0, "loader_bound"),
             ({"gpu_s": 0.5, "loader_ips": 1000, "e2e_s": 0.7}, 0.7, "e2e_mean")]
    for kwargs, t, term in cases:
        row = budget.config_hours(part("resnet50", **kwargs), updates=9564, images_per_run=9450)
        assert row["t_upd_s"] == pytest.approx(t) and row["t_upd_term"] == term
        assert row["gpu_mean_s"] == kwargs["gpu_s"] and row["loader_bound_s"] == pytest.approx(16 / kwargs["loader_ips"])


def test_step4_planned_hand_computed():
    out = budget.compute_budget(report())
    train_h, infer_h = 9564 * 0.5 / 3600, 9450 / 20 / 3600
    assert out["step4"]["cap"] == 150
    assert out["step4"]["planned"] == pytest.approx(2.0 * (1.0 + 6 * (train_h + infer_h)), abs=1e-9)
    assert out["step4"]["two_thirds_cap"] == 100
    assert out["step4"]["fits"] is True and out["decisions"]["epoch_cut_needed"] is False
    assert out["step5"]["budget"] == 151


def test_step4_fits_boundary():
    assert budget.fits_two_thirds(100.0, 150) is True
    assert budget.fits_two_thirds(101.0, 150) is False
    assert budget.fits_two_thirds(0.0, 0) is True


def test_step5_12_vs_15_runs():
    rep = report()
    rep["configs"]["resnet50_mlp"] = part("resnet50_mlp", gpu_s=1.0)
    out = budget.compute_budget(rep)
    row = {n: budget.config_hours(rep["configs"][n], 9564, 9450) for n in NAMES}
    twelve = 2.0 * 3 * sum(row[n]["run_h"] for n in ("resnet50", "deit_s16", "mambavision_t", "resnet50_kan"))
    fifteen = twelve + 2.0 * 3 * row["resnet50_mlp"]["run_h"]
    assert out["step5"]["projection_12"] == pytest.approx(twelve)
    assert out["step5"]["projection_15"] == pytest.approx(fifteen)
    assert out["step5"]["runs_used"] == 15 and out["step5"]["projection"] == pytest.approx(fifteen)


def test_step5_decision_is_anchored_to_15_runs_when_only_12_fit():
    """Codex P2: the spec decides on 15 runs; a fitting 12-run figure must not hide a 15-run overrun."""
    tight = report(n=2 * 50.0)
    tight["configs"]["resnet50_mlp"] = part("resnet50_mlp", gpu_s=10.0)
    out = budget.compute_budget(tight)
    assert out["step5"]["fits_12_reference_only"] is True
    assert out["step5"]["fits"] is False and out["decisions"]["reopen_step5_scope"] is True
    with pytest.raises(TypeError):
        budget.compute_budget(tight, step5_runs=12)
    md = budget.render_md(tight, out)
    assert "decided on the 15-run projection: fits = false" in md and "decides nothing" in md


def test_reopen_input_on_failed_config():
    rep = report()
    rep["configs"]["mambavision_t"] = part("mambavision_t", status="failed")
    out = budget.compute_budget(rep)
    assert out["decisions"]["reopen_input"] is True
    assert out["decisions"]["failed_configs"] == ["mambavision_t"]
    assert out["decisions"]["reopen_step5_scope"] is None
    assert "mambavision_t" in out["decisions"]["reopen_step5_scope_reason"]
    assert out["step5"]["projection"] is None
    assert out["step4"]["fits"] is True  # Step 4 needs only ResNet-50


def test_resnet50_failed_makes_step4_unavailable():
    rep = report()
    rep["configs"]["resnet50"] = part("resnet50", status="failed")
    out = budget.compute_budget(rep)
    assert out["step4"]["planned"] is None and out["decisions"]["epoch_cut_needed"] is None
    assert out["decisions"]["reopen_no_resume"] is None and out["decisions"]["suggested_epochs"] is None


def test_reopen_no_resume_over_2h():
    over = 2.0001 * 3600 / 9564
    rep = report()
    rep["configs"]["resnet50"] = part("resnet50", gpu_s=over, e2e_s=0.1)
    assert budget.compute_budget(rep)["decisions"]["reopen_no_resume"] is True
    rep["configs"]["resnet50"] = part("resnet50", gpu_s=1.9999 * 3600 / 9564, e2e_s=0.1)
    out = budget.compute_budget(rep)
    assert out["per_config"]["resnet50"]["train_h"] == pytest.approx(1.9999)
    assert out["decisions"]["reopen_no_resume"] is False
    assert budget.over_two_hours(2.0) is False and budget.over_two_hours(2.0001) is True


def test_suggested_epochs():
    rep = report(n=18.0, r=1.0, spike_hours=0.0)
    rep["configs"]["resnet50"] = part("resnet50", gpu_s=0.5, e2e_s=0.1, infer_ips=1e12)
    out = budget.compute_budget(rep)
    assert out["decisions"]["epoch_cut_needed"] is True and out["decisions"]["suggested_epochs"] == 9
    assert out["decisions"]["suggested_updates"] == 797 * 9
    rep = report(n=1.0, r=1.0, spike_hours=5.0)
    out = budget.compute_budget(rep)
    assert out["decisions"]["suggested_epochs"] is None
    assert "no epoch count" in out["decisions"]["suggested_epochs_reason"]


def test_updates_override_recomputes_and_new_filenames(tmp_path):
    path = tmp_path / "spike.json"
    path.write_text(json.dumps(report()))
    assert budget.main(["--report", str(path), "--out", str(tmp_path)]) == 0
    assert budget.main(["--report", str(path), "--out", str(tmp_path), "--updates", "7173"]) == 0
    base = json.loads((tmp_path / "budget.json").read_text())
    cut = json.loads((tmp_path / "budget-U7173.json").read_text())
    assert base["inputs"]["updates"] == 9564 and cut["inputs"]["updates"] == 7173
    assert cut["per_config"]["resnet50"]["train_h"] == pytest.approx(7173 * 0.5 / 3600)
    assert (tmp_path / "spike.md").exists() and (tmp_path / "spike-U7173.md").exists()
    assert budget.main(["--report", str(path), "--out", str(tmp_path)]) == 2  # no-clobber


@pytest.mark.parametrize("bad", ["0", "-5", "abc"])
def test_budget_refuses_bad_updates(tmp_path, bad):
    path = tmp_path / "spike.json"
    path.write_text(json.dumps(report()))
    assert budget.main(["--report", str(path), "--out", str(tmp_path / "o"), "--updates", bad]) == 2
    assert not (tmp_path / "o").exists()


def test_budget_refuses_malformed_report(tmp_path):
    rep = report()
    rep["n_units"] = math.nan
    path = tmp_path / "spike.json"
    path.write_text(json.dumps(rep, allow_nan=True))
    assert budget.main(["--report", str(path), "--out", str(tmp_path / "o")]) == 2
    with pytest.raises(SpikeInputError):
        budget.validate_report({"schema": "step4a-spike/1"})


def test_spike_md_lists_every_config_and_decision(tmp_path):
    rep = report()
    rep["configs"]["mambavision_t"] = part("mambavision_t", status="failed")
    md = budget.render_md(rep, budget.compute_budget(rep))
    for name in NAMES:
        assert name in md
    for key in ("reopen_input", "reopen_no_resume", "reopen_step5_scope", "epoch_cut_needed"):
        assert key in md
    assert "BackboneFailure: boom" in md and "12-run" in md and "15-run" in md


def test_each_config_is_costed_at_its_own_gpus_rate():
    """Parts from different GPU types (DECISIONS 2026-12-05): MambaVision on an A100 at 5/h, the rest on a
    G4 at 12/h; the spike's units are each session's hours at its rate. The md shows each row's GPU."""
    from promptshield.spike.report import normalize

    g4, a100 = "NVIDIA RTX PRO 6000 Blackwell Server Edition", "NVIDIA A100-SXM4-40GB"
    rep = normalize(report(r=12.0, spike_hours=0.5, gpu=g4))
    rep["sessions"][0]["configs"].remove("mambavision_t")
    rep["sessions"].append({"gpu": a100, "r_gpu": 5.0, "colab_text": "A100 page", "hours": 1.0,
                            "configs": ["mambavision_t"]})
    rep["configs"]["mambavision_t"] = part("mambavision_t", gpu=a100, gpu_s=2.0, e2e_s=0.1)
    rep["spike_hours"], rep["spike_units"] = 1.5, 0.5 * 12.0 + 1.0 * 5.0
    out = budget.compute_budget(rep)
    row = {n: budget.config_hours(rep["configs"][n], 9564, 9450) for n in NAMES}
    assert out["per_config"]["mambavision_t"]["gpu"] == a100 and out["per_config"]["mambavision_t"]["r_gpu"] == 5.0
    assert out["step4"]["planned"] == pytest.approx(11.0 + 6 * 12.0 * row["resnet50"]["run_h"])
    expected = 3 * (5.0 * row["mambavision_t"]["run_h"]
                    + 12.0 * sum(row[n]["run_h"] for n in NAMES if n != "mambavision_t"))
    assert out["step5"]["projection_15"] == pytest.approx(expected)
    assert out["inputs"]["spike_units"] == 11.0
    md = budget.render_md(rep, out)
    assert f"| mambavision_t | {a100} | 5.0 | ok |" in md and f"| resnet50 | {g4} | 12.0 | ok |" in md
    assert "Session 2:** NVIDIA A100-SXM4-40GB, R_gpu = 5.0" in md
