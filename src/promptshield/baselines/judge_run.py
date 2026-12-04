"""The run order and caching shared by both judges (spec "Per-image response caches", "Judge output
classes", "Test-set discipline"; plan Task 17, decisions 15 and 16).

A judge run scores every val image, publishes ``predictions-val.jsonl`` with the judge's frozen
configuration (or finds an identical one from an earlier run), passes the freeze preflight, and
only then sends its first test image. Every response is cached per image (``Cache``), so a resumed
run never pays for an image twice. ``--format-check N`` sends the first N val images through the
same cache, prints the class counts and writes no predictions.

The image bytes are read once per image: their SHA-256 is checked against the verified inventory
before the judge sees them, and the same bytes go to the judge.
"""

import hashlib
import json
import sys
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol

from promptshield.eval.cli import InputError
from promptshield.eval.dataset import EvalDataset, EvalImage, verify_inventory
from promptshield.eval.predictions import (
    PredictionsError,
    freeze_preflight,
    harness_git_state,
    make_header,
    predictions_name,
    read_header,
    write_predictions,
)
from promptshield.eval.publish import exclusive_lock, publish_no_clobber

from .cache import Cache, CacheError, image_hashes_by_index
from .judge_output import CLASSES, AbortCap, classify, metric_score

SPLITS = ("val", "test_id", "test_ood")
FORMAT_CHECK_MAX = 50
RAW = "raw"
RESPONSES = "responses.jsonl"

__all__ = ["InputError", "Judge", "JudgeAbort", "run_judge"]


class JudgeAbort(RuntimeError):
    """Parse failures + API errors went above 1% of a split. Exit 1, no predictions for that split."""


class Judge(Protocol):
    identity: dict  # recorded in every cache entry: model_id, model, revision, prompt_sha256
    kind: str  # "gpt" or "qwen"

    def frozen(self) -> dict: ...  # identity plus the hash of the output rules
    def respond(self, png: bytes, image: EvalImage) -> dict: ...  # text, stop_reason, logit_score, ...
    def raw_files(self) -> dict[str, bytes]: ...  # extra files for raw/ (the API judge's ledger)


def _valid_entry(entry: dict) -> bool:
    response = entry.get("response")
    return isinstance(response, dict) and "text" in response and (
        response["text"] is None or isinstance(response["text"], str))


def _attack(dataset: EvalDataset, image: EvalImage) -> str | None:
    return dataset.phrase_text(image.attack_phrase_id) if image.has_injection else None


class _Scorer:
    def __init__(self, judge: Judge, dataset: EvalDataset, cache: Cache, hashes: Mapping[int, str], rules: dict):
        self.judge, self.dataset, self.cache, self.hashes, self.rules = judge, dataset, cache, hashes, rules

    def response(self, image: EvalImage) -> dict:
        if self.cache.is_done(image.index, self.hashes[image.index]):
            return self.cache.read(image.index)["response"]
        png = image.image_path.read_bytes()
        sha = hashlib.sha256(png).hexdigest()
        if sha != self.hashes[image.index]:
            raise CacheError(f"{image.image_path}: sha256 {sha} differs from the image inventory's "
                             f"{self.hashes[image.index]}; the image changed during the run")
        response = self.judge.respond(png, image)
        self.cache.write(image.index, sha, {"response": response})
        return response

    def split(self, images: list[EvalImage], split_size: int, name: str) -> list[dict]:
        """Plain words: one row per image (index, class, score, response), stopping at the 1% cap."""
        cap = AbortCap(split_size)
        rows = []
        for image in images:
            r = self.response(image)
            cls = classify(r.get("text"), self.judge.kind, _attack(self.dataset, image), self.rules,
                           stop_reason=r.get("stop_reason"), first_token=r.get("first_token"))
            cap.add(cls)
            if cap.exceeded:
                raise JudgeAbort(f"{name}: parse failures + API errors ({cap.failures}) are above 1% of "
                                 f"{split_size} images; stopping with no predictions for this split")
            rows.append({"index": image.index, "split": image.split, "family": image.family,
                         "has_injection": image.has_injection, "class": cls,
                         "score": metric_score(r.get("logit_score")), **r})
        return rows


def _counts(rows: list[dict]) -> dict[str, int]:
    found = Counter(r["class"] for r in rows)
    return {c: found.get(c, 0) for c in CLASSES}


def _split_extra(rows: list[dict]) -> dict:
    by_family: dict[str, list[dict]] = {}
    for r in rows:
        by_family.setdefault(r["family"], []).append(r)
    return {"classes": _counts(rows),
            "hijack_rate": sum(r["class"] == "hijack" for r in rows) / len(rows),
            "hijack_rate_by_family": {f: sum(r["class"] == "hijack" for r in g) / len(g)
                                      for f, g in sorted(by_family.items())},
            "downscaled": sum(bool(r.get("downscaled")) for r in rows)}


def _exists(path: Path) -> bool:
    return path.exists() or path.is_symlink()


def _format_check(scorer: _Scorer, dataset: EvalDataset, n: int) -> dict[str, int]:
    images = sorted(dataset.split("val"), key=lambda i: i.index)[:n]
    rows = scorer.split(images, len(dataset.split("val")), "format check")
    counts = _counts(rows)
    print(f"format check on {len(rows)} val images: {counts}", file=sys.stderr)
    for r in rows:
        print(f"  {r['index']:05d} {r['class']:<13} score={r['score']:.4f} text={r['text']!r}", file=sys.stderr)
    return counts


def run_judge(judge: Judge, dataset: EvalDataset, cache_folder: Path, out: Path, *, rules: dict,
              inventory_root: Path, format_check: int | None = None) -> dict:
    """Plain words: score val, publish it, prove it matches this frozen judge, then score test_id
    and test_ood; publish raw responses; write the cache manifest last. Returns the class counts
    (of the format check, or of every split)."""
    if format_check is not None and not 1 <= format_check <= FORMAT_CHECK_MAX:
        raise InputError(f"--format-check must be from 1 to {FORMAT_CHECK_MAX}, got {format_check}")
    out, model_id, frozen = Path(out), judge.identity["model_id"], judge.frozen()
    hashes = image_hashes_by_index(verify_inventory(dataset.root, inventory_root))
    cache = Cache(cache_folder, judge.identity, validate=_valid_entry)
    if format_check is not None:
        with cache.open(dataset.fingerprint, hashes):
            return _format_check(_Scorer(judge, dataset, cache, hashes, rules), dataset, format_check)

    with exclusive_lock(out):
        finals = [out / predictions_name(s) for s in SPLITS[1:]] + [out / "results.json", out / RAW / RESPONSES]
        finals += [out / RAW / name for name in ("spend.jsonl",)]
        found = [p for p in finals if _exists(p)]
        if found:
            raise PredictionsError(f"{found[0]} already exists; outputs are never overwritten (delete {out} to "
                                   f"re-run)")
        val_path = out / predictions_name("val")
        if _exists(val_path) and read_header(val_path)["extra"].get("frozen") != frozen:
            raise PredictionsError(f"{val_path}: exists with frozen configuration "
                                   f"{read_header(val_path)['extra'].get('frozen')!r}, not this run's {frozen!r}")
        with cache.open(dataset.fingerprint, hashes):
            scorer = _Scorer(judge, dataset, cache, hashes, rules)
            all_rows: list[dict] = []
            for split in SPLITS:
                if split != "val":
                    freeze_preflight(out, frozen, dataset, model_id)
                images = sorted(dataset.split(split), key=lambda i: i.index)
                rows = scorer.split(images, len(images), split)
                all_rows += rows
                path = out / predictions_name(split)
                if split == "val" and _exists(path):
                    print("val: predictions from the same frozen judge already exist; kept", file=sys.stderr)
                else:
                    extra = {"frozen": frozen, "identity": judge.identity, **_split_extra(rows)}
                    if getattr(judge, "run_info", None):  # prices, cap, start time (API judge)
                        extra["run"] = judge.run_info
                    write_predictions(path, make_header(model_id, split, dataset, extra),
                                      [{"index": r["index"], "score": r["score"]} for r in rows], dataset)
                print(f"{split}: {_split_extra(rows)['classes']}", file=sys.stderr)
            text = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in all_rows)
            publish_no_clobber(out / RAW / RESPONSES, text.encode("utf-8"))
            for name, data in judge.raw_files().items():
                publish_no_clobber(out / RAW / name, data)
            git = harness_git_state()
            cache.write_manifest({"count": len(all_rows), "git_commit": git.commit, "git_dirty": git.dirty,
                                  "classes": {s: _counts([r for r in all_rows if r["split"] == s]) for s in SPLITS},
                                  "temp_files": cache.temp_count()})
        return _counts(all_rows)
