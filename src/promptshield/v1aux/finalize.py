"""Write the approval record and the quota-selected phrase files (plan Task 8).

    uv run python -m promptshield.v1aux.finalize

Refuses (exit 2, nothing written) if the review isn't finished, a quota cell can't be filled, or any
output already exists. The three files are checked with `load_aux` before the command reports success.
"""

import sys
from pathlib import Path

from promptshield.eval import cli
from promptshield.eval.publish import publish_no_clobber

from . import constants as C
from .approvals import build_outputs, load_aux, today
from .population import read_population
from .review import ReviewSession


def main(argv: list[str] | None = None) -> int:
    p = cli.parser("promptshield.v1aux.finalize", "Write v1-aux approvals and phrase files.")
    p.add_argument("--repo", type=Path, default=C.REPO)

    def body() -> None:
        args = p.parse_args(argv)
        repo = args.repo
        outs = [repo / C.INJECTIONS_FILE, repo / C.BENIGN_FILE, repo / C.APPROVALS_FILE]
        if existing := [str(o) for o in outs if o.exists()]:
            raise cli.InputError(f"outputs exist: {', '.join(existing)}")
        session = ReviewSession.open(repo / C.POPULATION_FILE, repo / C.JOURNAL_FILE)
        rows, header = read_population(repo / C.POPULATION_FILE)
        routes = {r.id: session.route(r.id) for r in rows}
        routes = {i: ("pending" if r in ("pending", "full_review") else r) for i, r in routes.items()}
        data = build_outputs(rows, routes, session.decisions(), header, session.population_sha256, today())
        for path, blob in zip(outs, data, strict=True):
            path.parent.mkdir(parents=True, exist_ok=True)
            publish_no_clobber(path, blob)
        attacks, benign = load_aux(repo)
        print(f"ok: {sum(map(len, attacks.values()))} attacks, {len(benign)} benign; approvals verified")

    return cli.run(body)


if __name__ == "__main__":
    sys.exit(main())
