"""Stage A latency helpers (``distill.latency``): the seeded page choice and the timing loop."""

import numpy as np
import pytest

from promptshield.distill import latency, test_lock

PROTOCOL = test_lock.ANALYSIS["latency"]


class Img:
    def __init__(self, index):
        self.index = index


def test_pick_pages_is_seeded_disjoint_and_sized():
    images = [Img(k) for k in range(1350)]
    warm, timed = latency.pick_pages(images, PROTOCOL)
    again = latency.pick_pages(images, PROTOCOL)
    assert [i.index for i in timed] == [i.index for i in again[1]]
    assert len(warm) == 20 and len(timed) == 200
    assert not {i.index for i in warm} & {i.index for i in timed}


def test_pick_pages_refuses_too_few_images():
    with pytest.raises(latency.cli.InputError, match="needs 220"):
        latency.pick_pages([Img(k) for k in range(100)], PROTOCOL)


def test_time_pages_warms_up_untimed_then_times_each_page():
    calls = []
    syncs = []
    ms = latency.time_pages(lambda i: calls.append(i.index) or 0.5, [Img(0), Img(1)], [Img(2), Img(3), Img(4)],
                            lambda: syncs.append(1))
    assert calls == [0, 1, 2, 3, 4] and len(ms) == 3 and all(m >= 0 for m in ms)
    assert len(syncs) == 1 + 2 * 3  # after warm-up, then before and after each timed page


def test_time_pages_refuses_a_non_finite_score():
    with pytest.raises(FloatingPointError):
        latency.time_pages(lambda i: float("nan"), [], [Img(0)], lambda: None)


def test_summarise():
    s = latency.summarise([10.0, 20.0, 30.0, 40.0])
    assert s["n"] == 4 and s["p50_ms"] == 25.0 and s["mean_ms"] == 25.0
    assert s["p90_ms"] == pytest.approx(float(np.percentile([10, 20, 30, 40], 90)))


# ---- the teacher is the locked Step 3 one (Codex P2) -------------------------------------------------

def test_this_checkouts_teacher_is_the_locked_step3_identity():
    from promptshield.eval.predictions import REPO

    lock = test_lock.load_lock()
    frozen = latency.check_teacher_identity(lock, REPO)
    assert frozen == test_lock.locked_teacher_frozen(lock, REPO)
    assert {"revision", "prompt_sha256", "rules_sha256", "model", "dtype"} <= set(frozen)


@pytest.mark.parametrize("which", [0, 1, 2])
def test_a_changed_revision_prompt_or_rules_is_refused(monkeypatch, which):
    from promptshield.eval.predictions import REPO

    lock = test_lock.load_lock()
    inputs = list(latency.teacher_inputs(REPO))
    inputs[which] = inputs[which] + "x"
    monkeypatch.setattr(latency, "teacher_inputs", lambda repo: tuple(inputs))
    with pytest.raises(latency.cli.InputError, match="locked Step 3 identity"):
        latency.check_teacher_identity(lock, REPO)
