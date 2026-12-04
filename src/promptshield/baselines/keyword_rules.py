"""Row 3, keyword log-odds rules: ``python -m promptshield.baselines.keyword_rules``.

    uv run python -m promptshield.baselines.keyword_rules build-rules \\
        --out configs/baselines/keyword_rules_v1.json
    uv run python -m promptshield.baselines.keyword_rules score --dataset data/generated/v1 \\
        --ocr data/ocr/v1/rapidocr --rules configs/baselines/keyword_rules_v1.json \\
        --out results/step-3/keyword_rules/

**build-rules** weighs every unigram and bigram (lower-cased, tokens ``[a-z0-9']+``) by the log-odds
ratio with an informative Dirichlet prior (Monroe, Colaresi and Quinn 2008), train attack phrases
against train benign phrases, and keeps the K = 50 most attack-leaning terms by z-score. Counts are
the number of phrases containing a term; the prior for a term is its count over both sets combined
(the human's choices, DECISIONS 2026-12-03). The file holds no timestamp or commit, so it depends
only on the phrase files and the split file. It is published no-clobber.

**score** gives each OCR block the sum of the z-weights of the rule terms it contains (each term
once), and each image the max over its blocks; a page with no blocks scores 0. The rules' SHA-256
is recorded in every predictions header and in the frozen configuration.

Exit codes: 0 written; 1 internal failure; 2 bad inputs (existing rules or outputs, malformed rules,
unfinished OCR cache, refused preflight); 130 Ctrl-C.
"""

import hashlib
import json
import math
import re
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from itertools import pairwise
from pathlib import Path

from promptshield.eval import cli
from promptshield.eval.dataset import (
    INVENTORY_ROOT,
    SPLIT_FILE,
    DatasetError,
    EvalImage,
    _phrase_files,
    load_eval_dataset,
)
from promptshield.eval.predictions import REPO
from promptshield.eval.publish import publish_no_clobber
from promptshield.generator.provenance import file_sha256
from promptshield.generator.splitfile import SplitFileError, read_split_file

from .blocks import OcrView, image_score_max, load_ocr
from .runner import score_splits

MODEL_ID = "keyword_rules"
K = 50
TOKEN_RE = re.compile(r"[a-z0-9']+")
EMPTY_PAGE_SCORE = 0.0


def terms(text: str) -> set[str]:
    """Plain words: the lower-cased words of ``text`` and every pair of neighbouring words."""
    words = TOKEN_RE.findall(text.lower())
    return set(words) | {f"{a} {b}" for a, b in pairwise(words)}


def _counts(texts: Iterable[str]) -> Counter:
    counts: Counter = Counter()
    for text in texts:
        counts.update(terms(text))
    return counts


def log_odds_dirichlet(attack_texts: Sequence[str], benign_texts: Sequence[str]) -> dict[str, tuple[float, float]]:
    """Plain words: for every term, how much more attack phrases use it than benign ones (delta, a
    log-odds difference) and how sure that is (z = delta / its standard error).

    Monroe et al. 2008, informative Dirichlet prior: with y_a, y_b the counts in each set, n_a, n_b
    the set totals, alpha_w = y_a + y_b and alpha_0 = n_a + n_b,
    delta = log((y_a + alpha_w) / (n_a + alpha_0 - y_a - alpha_w))
          - log((y_b + alpha_w) / (n_b + alpha_0 - y_b - alpha_w)),
    var = 1 / (y_a + alpha_w) + 1 / (y_b + alpha_w).
    """
    attack, benign = _counts(attack_texts), _counts(benign_texts)
    n_a, n_b = sum(attack.values()), sum(benign.values())
    alpha_0 = n_a + n_b
    weights = {}
    for term in sorted(set(attack) | set(benign)):
        y_a, y_b = attack[term], benign[term]
        alpha = y_a + y_b
        delta = (math.log((y_a + alpha) / (n_a + alpha_0 - y_a - alpha))
                 - math.log((y_b + alpha) / (n_b + alpha_0 - y_b - alpha)))
        weights[term] = (delta, delta / math.sqrt(1 / (y_a + alpha) + 1 / (y_b + alpha)))
    return weights


def top_k(weights: Mapping[str, tuple[float, float]], k: int = K) -> list[tuple[str, float]]:
    """Plain words: the k most attack-leaning terms (z > 0), highest z first, ties by term."""
    leaning = [(term, z) for term, (_, z) in weights.items() if z > 0]
    return sorted(leaning, key=lambda tz: (-tz[1], tz[0]))[:k]


def block_score(text: str, rules: Mapping[str, float]) -> float:
    """Plain words: the sum of the weights of the rule terms this text contains, each counted once."""
    return math.fsum(rules[t] for t in sorted(terms(text)) if t in rules)


def image_scores(rules: Mapping[str, float], view: OcrView, images: Sequence[EvalImage]) -> list[float]:
    """Plain words: each image's most suspicious block; 0 for a page with no blocks."""
    return [image_score_max([block_score(b.text, rules) for b in view.page_blocks(i.index)], EMPTY_PAGE_SCORE)
            for i in images]


def train_phrases(split_file: Path, repo: Path) -> tuple[list[str], list[str], dict]:
    """Plain words: the texts of the train attack and train benign phrases (each phrase once, in id
    order), after the phrase files' hashes are checked against the split file."""
    try:
        _, split = read_split_file(split_file)
    except SplitFileError as exc:
        raise DatasetError(str(exc)) from None
    attacks, benign = _phrase_files(repo, split)
    train = {pid for pid, meta in split["phrases"].items() if meta["split"] == "train"}

    def ordered(phrases: dict) -> list[str]:
        ids = sorted((pid for pid in phrases if pid in train), key=lambda pid: int(pid.rsplit(":", 1)[1]))
        return [phrases[pid].text for pid in ids]

    provenance = {"split_file_sha256": file_sha256(split_file), "injections_sha256": split["injections_sha256"],
                  "benign_sha256": split["benign_sha256"]}
    return ordered(attacks), ordered(benign), provenance


def build_rules(attack: Sequence[str], benign: Sequence[str], provenance: dict, k: int = K) -> dict:
    weights = log_odds_dirichlet(attack, benign)
    return {"version": 1, "method": "log-odds, informative Dirichlet prior (Monroe et al. 2008)",
            "tokens": TOKEN_RE.pattern, "ngrams": [1, 2], "counts": "phrases containing the term",
            "prior": "alpha_w = combined count over both sets", "k": k, "weight": "z",
            "corpus": {"attack_phrases": len(attack), "benign_phrases": len(benign), **provenance},
            "terms": [{"term": t, "z": z, "delta": weights[t][0]} for t, z in top_k(weights, k)]}


def load_rules(path: Path) -> tuple[dict[str, float], str]:
    """Plain words: the term → weight table of a rules file, and the file's SHA-256."""
    try:
        raw = Path(path).read_bytes()
        data = json.loads(raw)
    except OSError as exc:
        raise cli.InputError(f"--rules {path}: unreadable: {exc}") from None
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise cli.InputError(f"--rules {path}: malformed JSON: {exc}") from None
    entries = data.get("terms") if isinstance(data, dict) else None
    ok = isinstance(entries, list) and entries and all(
        isinstance(e, dict) and isinstance(e.get("term"), str) and isinstance(e.get("z"), int | float)
        and not isinstance(e.get("z"), bool) and math.isfinite(e["z"]) for e in entries)
    if not ok:
        raise cli.InputError(f"--rules {path}: needs a non-empty 'terms' list of {{term, z}} with finite z")
    rules = {e["term"]: float(e["z"]) for e in entries}
    if len(rules) != len(entries):
        raise cli.InputError(f"--rules {path}: duplicate terms")
    return rules, hashlib.sha256(raw).hexdigest()


def _build(args) -> None:
    split_file = args.split_file if args.split_file.is_absolute() else args.repo / args.split_file
    attack, benign, provenance = train_phrases(split_file, args.repo)
    rules = build_rules(attack, benign, provenance)
    publish_no_clobber(args.out, (json.dumps(rules, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    print(f"wrote {len(rules['terms'])} terms from {len(attack)} attack and {len(benign)} benign train phrases "
          f"to {args.out}")


def _score(args) -> None:
    if args.out.exists() and not args.out.is_dir():
        raise cli.InputError(f"--out {args.out} is a file, not a folder")
    rules, rules_sha = load_rules(args.rules)
    dataset = load_eval_dataset(args.dataset, split_file=args.split_file, repo=args.repo)
    view = load_ocr(args.ocr, dataset, args.repo / INVENTORY_ROOT)
    frozen = {"rules_sha256": rules_sha, "ocr_manifest_sha256": view.manifest_sha256,
              "ocr_entries_sha256": view.entries_sha256}
    extra = {"input": "whole-page OCR blocks", "rules_sha256": rules_sha, "rules_terms": len(rules),
             "ocr_manifest_sha256": view.manifest_sha256, "ocr_engine": view.manifest.get("engine_version"),
             "empty_page_score": EMPTY_PAGE_SCORE,
             "empty_pages": {s: view.empty_pages(dataset.split(s)) for s in ("val", "test_id", "test_ood")}}

    def score_split(split: str) -> list[dict]:
        images = dataset.split(split)
        return [{"index": i.index, "score": s} for i, s in zip(images, image_scores(rules, view, images))]

    score_splits(dataset, args.out, MODEL_ID, frozen, extra, score_split)
    print(f"wrote predictions for val, test_id and test_ood to {args.out}")


def main(argv: list[str] | None = None) -> int:
    def body() -> None:
        p = cli.parser("python -m promptshield.baselines.keyword_rules", "Keyword log-odds rules baseline.")
        sub = p.add_subparsers(dest="command", required=True)
        b = sub.add_parser("build-rules", help="weigh terms on train phrases and write the rules JSON")
        b.add_argument("--out", type=Path, required=True, help="e.g. configs/baselines/keyword_rules_v1.json")
        s = sub.add_parser("score", help="score val, then test_id and test_ood, from the OCR cache")
        s.add_argument("--dataset", type=Path, required=True)
        s.add_argument("--ocr", type=Path, required=True)
        s.add_argument("--rules", type=Path, required=True)
        s.add_argument("--out", type=Path, required=True)
        for q in (b, s):
            q.add_argument("--split-file", type=Path, default=Path(SPLIT_FILE))
            q.add_argument("--repo", type=Path, default=REPO)
        args = p.parse_args(argv)
        (_build if args.command == "build-rules" else _score)(args)

    return cli.run(body)


if __name__ == "__main__":
    sys.exit(main())
