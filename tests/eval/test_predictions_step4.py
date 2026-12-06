"""Step 4 predictions contract: the raw image-head logit and the four slot logits (spec "Evaluation
and statistics → Predictions"; T17)."""

import json
import math

import pytest

from promptshield.eval.dataset import load_eval_dataset
from promptshield.eval.predictions import (
    LOGIT_FIELD,
    SLOT_LOGITS_RULE,
    PredictionsError,
    make_header,
    predictions_name,
    read_predictions,
    write_predictions,
)


def sigmoid(x: float) -> float:
    return 0.5 * (1 + math.tanh(x / 2))


@pytest.fixture
def data(fx):
    return load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo)


def header(data, logit=True, slots=False):
    extra = {"frozen": {"v": 1}}
    if logit:
        extra["logit_field"] = LOGIT_FIELD
    if slots:
        extra["slot_logits_rule"] = SLOT_LOGITS_RULE
    return make_header("fake", "val", data, extra)


def rows(data, logit=True, slots=False):
    out = []
    for i, image in enumerate(data.split("val")):
        x = (1.0 if image.has_injection else -1.0) + i * 0.01
        row = {"index": image.index, "score": sigmoid(x)}
        if logit:
            row["logit"] = x
        if slots:
            row["slot_logits"] = [x, x - 1, x - 2, x - 3]
        out.append(row)
    return out


def raw_write(path, head, lines):
    """Write a predictions file directly, bypassing write_predictions' own checks."""
    path.write_text(json.dumps(head) + "\n" + "".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")


def test_logit_read_when_declared(data, tmp_path):
    path = tmp_path / predictions_name("val")
    written = rows(data)
    write_predictions(path, header(data), written, data)
    p = read_predictions(path, data, "val")
    assert p.logits[None] == {r["index"]: r["logit"] for r in written}
    assert p.slot_logits == {}


@pytest.mark.parametrize("case", ["missing", "nan", "string", "inconsistent"])
def test_logit_provenance_refusals(data, tmp_path, case):
    path = tmp_path / predictions_name("val")
    lines = rows(data)
    bad = lines[3]
    head = header(data)
    if case == "missing":
        del bad["logit"]
    elif case == "nan":
        bad["logit"] = float("nan")
    elif case == "string":
        bad["logit"] = "1.0"
    else:
        bad["score"] = sigmoid(bad["logit"]) + 2e-6
    raw_write(path, head, lines)
    with pytest.raises(PredictionsError, match="logit"):
        read_predictions(path, data, "val")


def test_logit_tolerance_boundary(data, tmp_path):
    path = tmp_path / predictions_name("val")
    lines = rows(data)
    lines[0]["score"] = sigmoid(lines[0]["logit"]) + 0.9e-6
    lines[1]["logit"] = 40.0
    lines[1]["score"] = 1.0  # saturated sigmoid; the finite logit is kept
    raw_write(path, header(data), lines)
    p = read_predictions(path, data, "val")
    assert p.logits[None][lines[1]["index"]] == 40.0


@pytest.mark.parametrize("case", ["short", "nan", "bool", "not_list"])
def test_slot_logits_refusals(data, tmp_path, case):
    path = tmp_path / predictions_name("val")
    lines = rows(data, slots=True)
    head = header(data, slots=True)
    bad = lines[2]
    if case == "short":
        bad["slot_logits"] = bad["slot_logits"][:3]
    elif case == "nan":
        bad["slot_logits"][1] = float("nan")
    elif case == "bool":
        bad["slot_logits"][0] = True
    else:
        bad["slot_logits"] = 1.0
    raw_write(path, head, lines)
    with pytest.raises(PredictionsError, match="slot_logits"):
        read_predictions(path, data, "val")


def test_slot_logits_read(data, tmp_path):
    path = tmp_path / predictions_name("val")
    written = rows(data, slots=True)
    write_predictions(path, header(data, slots=True), written, data)
    p = read_predictions(path, data, "val")
    first = written[0]
    assert p.slot_logits[None][first["index"]] == tuple(first["slot_logits"])


def test_undeclared_fields_are_never_read(data, tmp_path):
    """The legacy contract ignores extra keys; an undeclared logit is ignored, not trusted."""
    path = tmp_path / predictions_name("val")
    raw_write(path, header(data, logit=False), rows(data, slots=True))
    p = read_predictions(path, data, "val")
    assert p.logits == {} and p.slot_logits == {}


def test_legacy_file_unchanged(data, tmp_path):
    path = tmp_path / predictions_name("val")
    write_predictions(path, header(data, logit=False), rows(data, logit=False), data)
    p = read_predictions(path, data, "val")
    assert p.logits == {} and p.slot_logits == {}


@pytest.mark.parametrize("case", ["missing", "inconsistent", "undeclared", "slots_short"])
def test_write_refuses_inconsistent_logit(data, tmp_path, case):
    path = tmp_path / predictions_name("val")
    lines = rows(data, slots=case == "slots_short")
    head = header(data, slots=case == "slots_short")
    if case == "missing":
        del lines[0]["logit"]
    elif case == "inconsistent":
        lines[0]["score"] = 0.99
    elif case == "undeclared":
        head = header(data, logit=False)
    else:
        lines[0]["slot_logits"] = [0.0]
    with pytest.raises(PredictionsError):
        write_predictions(path, head, lines, data)
    assert not path.exists()
