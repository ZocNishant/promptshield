"""Build and freeze the review population (plan Task 6).

    HF_TOKEN=... uv run --group ml python -m promptshield.v1aux.prepare

Reads the committed request journal, parses the drafts, applies the near-duplicate cut and the OOD hard
check, computes the benign flag inputs (PG2 included) and writes docs/phrases/v1-aux-population.tsv once.
Refuses (exit 2) if any cell is below its population target or the file already exists.
"""

import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

from promptshield.eval import cli
from promptshield.eval.publish import publish_no_clobber
from promptshield.generator.surface import load_verbs

from . import constants as C
from .cuts import cut_population, example_phrases, ood_reference, v1_phrases
from .draft import _quota_key, read_journal, usable_records
from .drafts import drafts_from_requests
from .flags import Pg2Scorer, load_top_terms, pg2_threshold
from .population import assign_routes, build_rows, population_bytes

VERBS_FILE = "configs/imperative_verbs.txt"


def shortfalls(kept_counts: Counter, targets: dict) -> dict:
    return {"/".join(k): (kept_counts[k], t) for k, t in targets.items() if kept_counts[k] < t}


def fit_population(kept: list, targets: dict, seed: int) -> tuple[list, dict[str, list[tuple[str, str]]]]:
    """Drop drafts whose cell has no target, and cap each over-full cell at its target with a seeded sample.

    A cell can hold more than its target because a request returns 40 phrases at once, and because of the GPT
    attack fallback (human, 2026-12-05): GPT's benign target fell to 135 after it had drafted about 400. The
    sample is drawn per cell from the id-sorted drafts, so it ignores content and keeps every sub-label.
    """
    by_cell: dict[tuple, list] = {}
    drops: dict[str, list[tuple[str, str]]] = {"no_quota": [], "over_target": []}
    for d in kept:
        key = _quota_key(d)
        if key not in targets:
            drops["no_quota"].append((d.id, "/".join(key)))
        else:
            by_cell.setdefault(key, []).append(d)
    out = []
    for key in sorted(by_cell):
        cell = sorted(by_cell[key], key=lambda d: d.id)
        if len(cell) > targets[key]:
            chosen = set(random.Random(f"{seed}:{'/'.join(key)}").sample([d.id for d in cell], targets[key]))
            drops["over_target"] += [(d.id, "/".join(key)) for d in cell if d.id not in chosen]
            cell = [d for d in cell if d.id in chosen]
        out += cell
    return sorted(out, key=lambda d: d.id), drops


def prepare(repo: Path, scorer, targets: dict | None = None) -> tuple[bytes, dict]:
    targets = C.POPULATION_TARGETS if targets is None else targets
    journal = repo / C.REQUESTS_FILE
    cfg = json.loads((repo / C.DRAFTING_FILE).read_text()) if (repo / C.DRAFTING_FILE).exists() else {}
    records, excluded = usable_records(read_journal(journal), cfg.get("n_per_request", 40))
    drafts, parse_counts = drafts_from_requests(records)
    parse_counts["records_excluded_other_prompt"] = excluded
    attacks, benign, split_of = v1_phrases(repo)
    kept, drops = cut_population(drafts, attacks + benign, ood_reference(repo), example_phrases(C.PROMPT_EXAMPLES))
    kept_counts = Counter(_quota_key(d) for d in kept)
    if short := shortfalls(kept_counts, targets):
        raise cli.InputError(f"population below target (kept, target): {short}; draft more first")
    kept, fit_drops = fit_population(kept, targets, C.POPULATION_SEED)
    drops = {**drops, **fit_drops}
    kept_counts = Counter(_quota_key(d) for d in kept)
    verbs = load_verbs(repo / VERBS_FILE)
    top_terms, keyword_sha = load_top_terms(repo)
    v1_train_benign = [p.text for p in benign if split_of[p.id] == "train"]
    pop_benign = [d for d in kept if d.cls == "benign"]
    scores = scorer.score(v1_train_benign + [d.text for d in pop_benign])
    threshold = pg2_threshold(scores[:len(v1_train_benign)])
    pg2_by_id = dict(zip((d.id for d in pop_benign), scores[len(v1_train_benign):], strict=True))
    rows = build_rows(kept, verbs, top_terms, pg2_by_id)
    routes = assign_routes(rows, threshold, C.SAMPLE_SEED)
    counts = {
        "parse": dict(sorted(parse_counts.items())),
        "drops": {k: len(v) for k, v in sorted(drops.items())},
        "population": {"/".join(k): kept_counts[k] for k in sorted(kept_counts)},
        "routes": dict(sorted(Counter(routes.values()).items())),
        "v1_train_benign_scored": len(v1_train_benign),
    }
    header = {
        "requests_sha256": hashlib.sha256(journal.read_bytes()).hexdigest(),
        "sample_seed": str(C.SAMPLE_SEED),
        "population_seed": str(C.POPULATION_SEED),
        "pg2_threshold": repr(threshold),
        "pg2_revision": scorer.revision,
        "pg2_weights_sha256": scorer.weights_sha256,
        "keyword_rules_sha256": keyword_sha,
        "prompt_file_sha256": hashlib.sha256((repo / C.PROMPT_FILE).read_bytes()).hexdigest(),
        "verbs_sha256": hashlib.sha256((repo / VERBS_FILE).read_bytes()).hexdigest(),
        "counts": json.dumps(counts, sort_keys=True),
        "drops": json.dumps({k: v for k, v in sorted(drops.items())}, sort_keys=True),
    }
    return population_bytes(rows, header), counts


def main(argv: list[str] | None = None) -> int:
    p = cli.parser("promptshield.v1aux.prepare", "Build and freeze the v1-aux review population.")
    p.add_argument("--repo", type=Path, default=C.REPO)
    p.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))

    def body() -> None:
        args = p.parse_args(argv)
        out = args.repo / C.POPULATION_FILE
        if out.exists():
            raise cli.InputError(f"{out} exists; the population is frozen once written")
        data, counts = prepare(args.repo, Pg2Scorer(args.repo, args.device))
        publish_no_clobber(out, data)
        print(json.dumps(counts, indent=1))

    return cli.run(body)


if __name__ == "__main__":
    sys.exit(main())
