"""Task 1: the spike config file (pins and counts)."""

import json
import re
from pathlib import Path

import pytest

from promptshield.spike.configs import SpikeInputError, load_spike_config, resolve_workers

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs/step4/spike.json"


def _write(tmp_path: Path, **changes) -> Path:
    data = json.loads(CONFIG.read_text(encoding="utf-8"))
    for key, value in changes.items():
        if value is None:
            data.pop(key)
        else:
            data[key] = value
    path = tmp_path / "spike.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_config_loads_committed_file():
    cfg = load_spike_config(CONFIG)
    for rev in (cfg.deit_revision, cfg.mambavision_revision, cfg.efficient_kan_commit):
        assert re.fullmatch(r"[0-9a-f]{40}", rev)
    assert cfg.warmup == 5 and cfg.timed == 20 and cfg.e2e_timed == 50
    assert cfg.micro_candidates == (8, 4, 2, 1)
    assert cfg.images_per_run == 9450 and cfg.updates == 9564
    assert cfg.num_workers == "auto"
    assert cfg.mamba_ssm_version and cfg.causal_conv1d_version


def test_config_refuses_missing_key(tmp_path):
    with pytest.raises(SpikeInputError, match="deit_revision"):
        load_spike_config(_write(tmp_path, deit_revision=None))


@pytest.mark.parametrize("key", ["warmup", "timed", "e2e_timed", "images_per_run", "updates"])
def test_config_refuses_nonpositive_count(tmp_path, key):
    with pytest.raises(SpikeInputError, match=key):
        load_spike_config(_write(tmp_path, **{key: 0}))


@pytest.mark.parametrize("bad", [[8, 4, 2], [4, 8, 2, 1], [8, 4, 4, 1], []])
def test_config_refuses_micro_candidates_not_descending_to_1(tmp_path, bad):
    with pytest.raises(SpikeInputError, match="micro_candidates"):
        load_spike_config(_write(tmp_path, micro_candidates=bad))


def test_config_refuses_bad_revision_and_workers(tmp_path):
    with pytest.raises(SpikeInputError, match="mambavision_revision"):
        load_spike_config(_write(tmp_path, mambavision_revision="main"))
    with pytest.raises(SpikeInputError, match="num_workers"):
        load_spike_config(_write(tmp_path, num_workers=-1))


def test_resolve_workers_auto():
    cfg = load_spike_config(CONFIG)
    assert resolve_workers(cfg, 4) == 4
    assert resolve_workers(cfg, 12) == 8
