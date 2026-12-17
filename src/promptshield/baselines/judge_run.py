"""The run order and caching shared by both judges (spec "Per-image response caches", "Judge output
classes", "Test-set discipline"; plan Task 17, decisions 15 and 16).

A judge run scores every val image, publishes ``predictions-val.jsonl`` with the judge's frozen
configuration (or finds an identical one from an earlier run), passes the freeze preflight, and
only then sends its first test image. Every response is cached per image (``Cache``), so a resumed
run never pays for an image twice. ``--format-check N`` sends the first N val images through the
same cache, prints the class counts and writes no predictions.

The image bytes are read once per image: their SHA-256 is checked against the verified inventory
before the judge sees them, and the same bytes go to the judge.

A cache entry is reused only if its response is complete for the judge's kind (``response_problem``):
every field the score and class are computed from is present and well typed, and the score is a
finite number in [0, 1] (or an explicit null, the spec's "no Yes or No"). A missing score is never
read as 0.5: such an entry is redone, and so is one whose numbers make a check fail (an overflowing
logprob, say), so a resumed run recomputes it instead of aborting. A judge with an ``environment``
(Qwen) records it in every new entry, and ``raw/environment.json`` reports the environments of all
entries used, with computed vs cache-hit counts; entries from before this field are ``legacy``.
"""

import hashlib
import json
import math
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
from .judge_output import CLASSES, AbortCap, classify, metric_score, yes_no_score

SPLITS = ("val", "test_id", "test_ood")
FORMAT_CHECK_MAX = 50
RAW = "raw"
RESPONSES = "responses.jsonl"

ENVIRONMENT = "environment.json"

__all__ = ["InputError", "Judge", "JudgeAbort", "JudgeResponseError", "response_problem", "run_judge"]


class JudgeAbort(RuntimeError):
    """Parse failures + API errors went above 1% of a split. Exit 1, no predictions for that split."""


class JudgeResponseError(RuntimeError):
    """The judge returned an incomplete response; it is not cached. Exit 1 (a bug, not bad input)."""


class Judge(Protocol):
    identity: dict  # recorded in every cache entry: model_id, model, revision, prompt_sha256
    kind: str  # "gpt" or "qwen"

    def frozen(self) -> dict: ...  # identity plus the hash of the output rules
    def respond(self, png: bytes, image: EvalImage) -> dict: ...  # text, stop_reason, logit_score, ...
    def raw_files(self) -> dict[str, bytes]: ...  # extra files for raw/ (the API judge's ledger)


def _real(value) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _score_problem(value, nullable: bool) -> str | None:
    if value is None:
        return None if nullable else "logit_score is null"
    if not _real(value) or not 0.0 <= value <= 1.0:
        return f"logit_score {value!r} is not a finite number in [0, 1]"
    return None


def _gpt_problem(r: dict) -> str | None:
    if r["text"] is None:  # an API error after all attempts: no text, no score, an error message
        if r["logit_score"] is not None:
            return "an API error with a logit_score"
        return None if isinstance(r.get("error"), str) else "an API error without an error message"
    if "first_token" not in r:
        return "missing first_token"
    if r["first_token"] is not None and not isinstance(r["first_token"], str):
        return f"first_token {r['first_token']!r} is not a string"
    if "top_logprobs" in r:  # the real API judge always records them; the score must follow from them
        top = r["top_logprobs"]
        if not isinstance(top, list) or not all(
                isinstance(t, list) and len(t) == 2 and isinstance(t[0], str) and _real(t[1]) for t in top):
            return "top_logprobs is not a list of [token, finite logprob]"
        try:
            expected = yes_no_score(top)
        except (OverflowError, ValueError, ZeroDivisionError) as exc:
            return f"top_logprobs give no finite score: a logprob overflows ({exc})"
        if (expected is None) != (r["logit_score"] is None) or (
                expected is not None and not math.isclose(expected, r["logit_score"], rel_tol=0, abs_tol=1e-12)):
            return f"logit_score {r['logit_score']!r} does not follow from top_logprobs ({expected!r})"
    return None


def _qwen_problem(r: dict) -> str | None:
    if not isinstance(r["text"], str):
        return "text is not a string"
    for key in ("logit_yes", "logit_no"):
        if not _real(r.get(key)):
            return f"{key} {r.get(key)!r} is missing or not a finite number"
    d = r["logit_yes"] - r["logit_no"]  # the score is sigmoid(logit_yes - logit_no), qwen_judge.first_token_score
    expected = 1.0 / (1.0 + math.exp(-d)) if d >= 0 else math.exp(d) / (1.0 + math.exp(d))
    if not math.isclose(expected, r["logit_score"], rel_tol=0, abs_tol=1e-9):
        return f"logit_score {r['logit_score']!r} does not follow from the logits ({expected!r})"
    if not isinstance(r.get("downscaled"), bool):
        return f"downscaled {r.get('downscaled')!r} is missing or not true or false"
    return None


def response_problem(response, kind: str) -> str | None:
    """Plain words: what is wrong with a judge response, or None if every field the score and class
    are computed from is present and well typed. A missing score is a problem, never a 0.5."""
    if not isinstance(response, dict):
        return "the response is not an object"
    for key in ("text", "stop_reason", "logit_score"):
        if key not in response:
            return f"missing {key}"
    if response["text"] is not None and not isinstance(response["text"], str):
        return f"text {response['text']!r} is not a string or null"
    if response["stop_reason"] is not None and not isinstance(response["stop_reason"], str):
        return f"stop_reason {response['stop_reason']!r} is not a string or null"
    problem = _score_problem(response["logit_score"], nullable=kind == "gpt")
    if problem:
        return problem
    try:  # a numeric failure in a check (an overflowing exp, say) is a bad payload: redo it, don't abort
        return _gpt_problem(response) if kind == "gpt" else _qwen_problem(response)
    except (OverflowError, ValueError, ZeroDivisionError) as exc:
        return f"a numeric check failed: {type(exc).__name__}: {exc}"


def _entry_validator(kind: str):
    def valid(entry: dict) -> bool:
        if "environment" in entry and not isinstance(entry["environment"], dict):
            return False
        return response_problem(entry.get("response"), kind) is None

    return valid


def _attack(dataset: EvalDataset, image: EvalImage) -> str | None:
    return dataset.phrase_text(image.attack_phrase_id) if image.has_injection else None


class _Scorer:
    def __init__(self, judge: Judge, dataset: EvalDataset, cache: Cache, hashes: Mapping[int, str], rules: dict):
        self.judge, self.dataset, self.cache, self.hashes, self.rules = judge, dataset, cache, hashes, rules
        self.environment = getattr(judge, "environment", None)
        self.sources: list[tuple[dict | None, bool]] = []  # per image used: (environment, computed now)

    def response(self, image: EvalImage) -> dict:
        if self.cache.is_done(image.index, self.hashes[image.index]):
            entry = self.cache.read(image.index)
            self.sources.append((entry.get("environment"), False))
            return entry["response"]
        png = image.image_path.read_bytes()
        sha = hashlib.sha256(png).hexdigest()
        if sha != self.hashes[image.index]:
            raise CacheError(f"{image.image_path}: sha256 {sha} differs from the image inventory's "
                             f"{self.hashes[image.index]}; the image changed during the run")
        response = self.judge.respond(png, image)
        problem = response_problem(response, self.judge.kind)
        if problem:
            raise JudgeResponseError(f"index {image.index}: the judge returned an incomplete response "
                                     f"({problem}); nothing was cached for it")
        payload = {"response": response}
        if self.environment is not None:
            payload["environment"] = self.environment
        self.cache.write(image.index, sha, payload)
        self.sources.append((self.environment, True))
        return response

    def environment_report(self) -> dict:
        """Plain words: which environments produced the entries this run used, computed now or reused."""
        groups: dict[str, dict] = {}
        for env, computed in self.sources:
            key = json.dumps(env, sort_keys=True)
            group = groups.setdefault(key, {"environment": env, "legacy": env is None, "computed": 0, "cache_hit": 0})
            group["computed" if computed else "cache_hit"] += 1
        computed = sum(c for _, c in self.sources)
        legacy = sum(1 for env, _ in self.sources if env is None)
        return {"this_run": self.environment, "mixed": len(groups) > 1,
                "entries": {"total": len(self.sources), "computed": computed,
                            "cache_hit": len(self.sources) - computed, "legacy": legacy},
                "environments": [groups[k] for k in sorted(groups)],
                "note": "environment of each entry used; legacy = a cache entry written before entries recorded "
                        "their environment (unknown)"}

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
                         "score": metric_score(r["logit_score"]), **r})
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
              inventory_root: Path, format_check: int | None = None,
              splits: tuple[str, ...] | None = None) -> dict:
    """Plain words: score val, publish it, prove it matches this frozen judge, then score test_id
    and test_ood; publish raw responses; write the cache manifest last. Returns the class counts
    (of the format check, or of every split). ``splits=("val",)`` stops after val (a val-only
    check): no test image is ever sent to the judge, and no test file may already exist."""
    if format_check is not None and not 1 <= format_check <= FORMAT_CHECK_MAX:
        raise InputError(f"--format-check must be from 1 to {FORMAT_CHECK_MAX}, got {format_check}")
    splits = SPLITS if splits is None else tuple(splits)
    if splits not in (SPLITS, ("val",)):
        raise InputError(f"splits must be {SPLITS} or ('val',), got {splits}")
    out, model_id, frozen = Path(out), judge.identity["model_id"], judge.frozen()
    hashes = image_hashes_by_index(verify_inventory(dataset.root, inventory_root))
    cache = Cache(cache_folder, judge.identity, validate=_entry_validator(judge.kind))
    if format_check is not None:
        with cache.open(dataset.fingerprint, hashes):
            return _format_check(_Scorer(judge, dataset, cache, hashes, rules), dataset, format_check)

    with exclusive_lock(out):
        finals = [out / predictions_name(s) for s in SPLITS[1:]] + [out / "results.json", out / RAW / RESPONSES]
        finals += [out / RAW / name for name in ("spend.jsonl", ENVIRONMENT)]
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
            for split in splits:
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
            if scorer.environment is not None:
                report = json.dumps(scorer.environment_report(), indent=1, sort_keys=True) + "\n"
                publish_no_clobber(out / RAW / ENVIRONMENT, report.encode("utf-8"))
            git = harness_git_state()
            cache.write_manifest({"count": len(all_rows), "git_commit": git.commit, "git_dirty": git.dirty,
                                  "classes": {s: _counts([r for r in all_rows if r["split"] == s]) for s in splits},
                                  "temp_files": cache.temp_count()})
        return _counts(all_rows)
