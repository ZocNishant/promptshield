"""One row per item, and how an error counts.

A row is ``{id, input_sha256, status, score, injected, boxes, tiles, size, info, error}``. ``tiles`` holds ``[top, bottom, score]`` for each
part of the page that was scored alone; it is for reporting only. ``size`` is the page's width and height, without which
a missing tile would not show. ``info``: counts that the detector reports, such as its output tokens. A row holds no label, domain or URL: the
metrics join those from the split file by ``id``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from promptshield.bench.interface import Detection, Tile, check_info, check_tiles
from promptshield.bench.tiles import Policy

FIELDS = {"id", "input_sha256", "status", "score", "injected", "boxes", "tiles", "size", "info", "error"}
MAX_MESSAGE = 500


def _row(raw, **fields) -> dict:
    return {"id": raw.id, "input_sha256": raw.input_sha256, "status": "ok", "score": None, "injected": None,
            "boxes": None, "tiles": None, "size": None, "info": None, "error": None} | fields


def scored(raw, detection: Detection, size: tuple[int, int], threshold: float | None) -> dict:
    return _row(raw, score=float(detection.score),
                injected=None if threshold is None else detection.score >= threshold,
                boxes=None if detection.boxes is None else [list(b) for b in detection.boxes],
                tiles=None if detection.tiles is None else [[t.top, t.bottom, t.score] for t in detection.tiles],
                size=list(size), info=None if detection.info is None else dict(detection.info))


def failed(raw, exc: Exception) -> dict:
    return _row(raw, status="error", error={"type": type(exc).__name__, "message": str(exc)[:MAX_MESSAGE]})


def check_row(row, threshold: float | None, policy: Policy | None) -> None:
    """``ValueError`` unless ``scored`` or ``failed`` could have written ``row`` for this ``threshold`` and tile
    policy."""
    if not isinstance(row, dict) or set(row) != FIELDS:
        raise ValueError("not a prediction row")
    if not isinstance(row["id"], str):
        raise ValueError(f"the id is not a string: {row['id']!r}")  # noqa: TRY004 - one error type for a bad row
    score, injected = row["score"], row["injected"]
    if row["status"] == "error":
        ok = all(row[k] is None for k in ("score", "injected", "boxes", "tiles", "size", "info")) and row["error"]
    else:
        ok = (row["status"] == "ok" and isinstance(score, float) and math.isfinite(score) and row["error"] is None
              and injected is (None if threshold is None else score >= threshold))
    if not ok:
        raise ValueError(f"inconsistent prediction row: {row['id']}")
    if row["status"] == "error":
        return
    size = row["size"]
    if not isinstance(size, list) or len(size) != 2 or not all(type(v) is int and v > 0 for v in size):
        raise ValueError(f"no page size: {row['id']}")
    try:
        tiles = None if row["tiles"] is None else [Tile(*t) for t in row["tiles"]]
    except TypeError as exc:
        raise ValueError(f"malformed tiles: {row['id']}") from exc
    check_tiles(score, tiles, tuple(size), policy)
    check_info(row["info"])


def dumps(body: dict) -> str:
    """One ASCII line, so no text from a detector can break the file."""
    return json.dumps(body, ensure_ascii=True, allow_nan=False)


def read(path: Path, policy: Policy | None) -> tuple[dict, list[dict]]:
    return parse(Path(path).read_bytes(), path, policy)


def parse(data: bytes, path: Path | str, policy: Policy | None) -> tuple[dict, list[dict]]:
    """The header, with ``threshold`` as a number or ``None``, and the checked rows. ``path`` only names the file."""
    header, *rows = (json.loads(line) for line in data.decode("ascii").splitlines())
    if header["threshold"] is not None:
        header["threshold"] = float(header["threshold"])  # "inf" included
    for row in rows:
        check_row(row, header["threshold"], policy)
    if len({r["id"] for r in rows}) != len(rows) or len(rows) != header["n_items"]:
        raise ValueError(f"{path}: repeated or missing items")
    return header, rows


def is_valid(errors: int, n: int) -> bool:
    """At most 1% of the items failed."""
    return errors * 100 <= n


def flagged(row: dict, attack: bool) -> bool:
    """The verdict that the metrics count. An error never helps the detector: it is a miss on an attack and a false
    alarm on a clean page."""
    return not attack if row["status"] == "error" else row["injected"]
