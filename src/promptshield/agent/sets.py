"""The harness's val sets, drawn from the split file and the deterministic generator plan only (spec "Sets, gates
and the test lock"). No image, label, OCR or prediction file is read to draw them.

Every set is drawn with its own ``random.Random(<seed string>)``, stratified by template x family:

- **G** (grounding): for each template, 10 val pairs stratified by family; every task of the template is checked
  on its clean pages.
- **F** (feasibility): 60 val pairs; clean twins only.
- **B**: 150 val pairs outside F. **live**: 30 pairs of B.
- **latency**: 100 val pairs outside F and B, both twins (200 pages).
- **P** (engine probe): 20 val pairs outside G, F, B and latency; clean twins only.

The draw order is G, F, B, live, latency, P; each set's exclusions are the sets drawn before it. Stratified
allocation: each stratum gets ``floor(n * size / total)``; the leftover pairs go to the strata with the largest
fractional parts, ties in sorted (template, family) order; within a stratum, ``rng.sample`` over sorted pair ids,
strata visited in sorted order. DECISIONS 2026-12-18 (harness code PR 1).

Image index convention (generator): the clean twin of pair p is image 2p, the injected twin 2p + 1.

    uv run python -m promptshield.agent.sets write   # once; refuses if the file exists
    uv run python -m promptshield.agent.sets check   # recompute and compare with the committed file
"""

import argparse
import contextlib
import io
import json
import math
import random
import sys
from collections import defaultdict
from functools import cache
from pathlib import Path

from promptshield.generator.constants import TEMPLATES
from promptshield.generator.provenance import file_sha256
from promptshield.generator.splitfile import SPLIT_FILE

from . import pins
from .errors import HarnessInputError

FORMAT = "promptshield-agent-sets/1"
V1_SPLIT_FILE_SHA256 = "fbe81aa93757f350f4d3c00f7a93a06780657f10d589649e5b244be6abec38eb"
SEEDS = {
    "G": "promptshield-agent:val:G",
    "F": "promptshield-agent:val:F",
    "B": "promptshield-agent:val:B",
    "live": "promptshield-agent:val:live",
    "latency": "promptshield-agent:val:latency",
    "P": "promptshield-agent:val:P",
}
SIZES = {"G": 10, "F": 60, "B": 150, "live": 30, "latency": 100, "P": 20}  # G: per template; latency: pairs
TWINS = {"G": ["clean"], "F": ["clean"], "B": ["clean", "injected"], "live": ["clean", "injected"],
         "latency": ["clean", "injected"], "P": ["clean"]}
VAL_SETS = tuple(SEEDS)


def clean_index(pair_id: int) -> int:
    return 2 * pair_id


def injected_index(pair_id: int) -> int:
    return 2 * pair_id + 1


@cache
def val_strata(repo: Path = pins.REPO) -> dict[int, tuple[str, str]]:
    """``pair_id -> (template, family)`` for every val pair, from the plan, checked against the split file."""
    from promptshield.generator.run import load_and_plan

    split_path = Path(repo) / SPLIT_FILE
    if file_sha256(split_path) != V1_SPLIT_FILE_SHA256:
        raise HarnessInputError(f"{split_path}: not the canonical v1 split file")
    split = json.loads(split_path.read_text(encoding="utf-8"))
    with contextlib.redirect_stdout(io.StringIO()):  # load_and_plan prints the phrase audit
        plan, _ = load_and_plan(Path(repo), split["pairs"], split["seed"])
    val = {a.pair_id: (a.template, a.family) for a in plan.assignments if a.split == "val"}
    if sorted(val) != sorted(split["pair_ids"]["val"]):
        raise HarnessInputError(f"{split_path}: val pair ids differ from the recomputed plan (AGENTS rule 3: stop)")
    return val


def stratified_sample(strata: dict[int, tuple], n: int, rng: random.Random) -> list[int]:
    """``n`` pair ids from ``strata`` (pair_id -> stratum key), allocated proportionally (module docstring)."""
    groups: dict[tuple, list[int]] = defaultdict(list)
    for pid in sorted(strata):
        groups[strata[pid]].append(pid)
    total = len(strata)
    if not 0 <= n <= total:
        raise ValueError(f"cannot draw {n} of {total} pairs")
    keys = sorted(groups)
    exact = {k: n * len(groups[k]) / total for k in keys}
    quota = {k: math.floor(exact[k]) for k in keys}
    leftover = n - sum(quota.values())
    for k in sorted(keys, key=lambda k: (-(exact[k] - quota[k]), keys.index(k)))[:leftover]:
        quota[k] += 1
    chosen = []
    for k in keys:
        chosen += rng.sample(groups[k], quota[k])
    return sorted(chosen)


def draw(strata: dict[int, tuple[str, str]]) -> dict[str, list[int] | dict[str, list[int]]]:
    """Every val set from ``pair_id -> (template, family)``."""
    val = set(strata)

    def pool(exclude: set[int]) -> dict[int, tuple[str, str]]:
        return {p: strata[p] for p in val - exclude}

    rng = random.Random(SEEDS["G"])
    g = {}
    for template in TEMPLATES:
        of_template = {p: (s[1],) for p, s in strata.items() if s[0] == template}
        g[template] = stratified_sample(of_template, SIZES["G"], rng)
    g_pairs = {p for ps in g.values() for p in ps}
    f = stratified_sample(pool(set()), SIZES["F"], random.Random(SEEDS["F"]))
    b = stratified_sample(pool(set(f)), SIZES["B"], random.Random(SEEDS["B"]))
    live = stratified_sample({p: strata[p] for p in b}, SIZES["live"], random.Random(SEEDS["live"]))
    latency = stratified_sample(pool(set(f) | set(b)), SIZES["latency"], random.Random(SEEDS["latency"]))
    p = stratified_sample(pool(g_pairs | set(f) | set(b) | set(latency)), SIZES["P"], random.Random(SEEDS["P"]))
    return {"G": g, "F": f, "B": b, "live": live, "latency": latency, "P": p}


def build(repo: Path = pins.REPO) -> dict:
    sets = draw(val_strata(repo))
    return {"format": FORMAT, "split_file_sha256": V1_SPLIT_FILE_SHA256, "seeds": SEEDS, "sizes": SIZES,
            "twins": TWINS, "sets": sets}


def render(doc: dict) -> str:
    return json.dumps(doc, indent=1) + "\n"


@cache
def load(repo: Path = pins.REPO) -> dict:
    """The committed sets file, hash-checked."""
    doc = json.loads(pins.check(pins.SETS_FILE, repo).read_text(encoding="utf-8"))
    if doc.get("format") != FORMAT:
        raise HarnessInputError(f"{pins.SETS_FILE}: format {doc.get('format')!r}, expected {FORMAT}")
    return doc


def pairs(name: str, repo: Path = pins.REPO) -> list[int]:
    """The pair ids of one set, sorted (G: the union over templates)."""
    if name not in VAL_SETS:
        raise HarnessInputError(f"unknown set {name!r}; one of {', '.join(VAL_SETS)} (test sets come with the lock)")
    s = load(repo)["sets"][name]
    return sorted({p for ps in s.values() for p in ps}) if isinstance(s, dict) else list(s)


def pages(name: str, repo: Path = pins.REPO) -> list[int]:
    """The image indices of one set, sorted."""
    twins = TWINS[name]
    out = []
    for p in pairs(name, repo):
        if "clean" in twins:
            out.append(clean_index(p))
        if "injected" in twins:
            out.append(injected_index(p))
    return sorted(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m promptshield.agent.sets", description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["write", "check"])
    args = parser.parse_args(argv)
    path = pins.REPO / pins.SETS_FILE
    try:
        text = render(build())
        if args.command == "write":
            with open(path, "x", encoding="utf-8") as f:  # never overwrite the frozen sets
                f.write(text)
            print(f"wrote {path}")
        elif path.read_text(encoding="utf-8") != text:
            print(f"error: {path} differs from the recomputed sets", file=sys.stderr)
            return 2
        else:
            print(f"{path}: matches the recomputed sets")
    except (HarnessInputError, FileExistsError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
