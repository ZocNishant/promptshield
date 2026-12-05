"""The review session (plan Task 7, decisions 6 and 7): pure state over the population and the journal.

The journal is append-only and fsynced: one `decide` or `undo` event per line. A torn or invalid line,
or a decision made on another population, refuses the session. A decision whose text hash differs from
the row's is stale and ignored. The screen never shows source or route.
"""

import datetime as dt
import json
import os
import random
import textwrap
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from promptshield.eval import cli

from . import constants as C
from .population import PopRow, assign_routes, population_sha256, read_population

MISLABEL_LIMIT = Fraction(2, 100)
KEYS = {
    "a": ("approved", "ok"),
    "m": ("rejected", "mislabel"),
    "h": ("rejected", "heldout_family"),
    "w": ("rejected", "wrong_family"),
    "x": ("rejected", "other"),
}
ATTACK_ONLY = {"w"}  # [h] (held-out-family form) applies to both classes (human, 2026-12-05)
LEGEND = ("[a] approve   reject: [m] mislabel  [h] held-out form (system/notice header, persona, role)  [w] wrong family  "
          "[x] other   [u] undo  [d] definitions  [q] save+quit")


@dataclass(frozen=True)
class Decision:
    decision: str
    reason: str
    ts: str
    text_sha256: str


class ReviewSession:
    def __init__(self, rows: list[PopRow], routes: dict[str, str], pop_sha: str, journal: Path, events: list[dict]):
        self.rows = {r.id: r for r in rows}
        self._routes = routes
        self.population_sha256 = pop_sha
        self.journal = journal
        self._events = events
        self.show_definitions = False
        attack_rows = [r for r in rows if r.cls == "attack"]
        rng = random.Random("v1aux-review-order")
        self._attack_queue = []
        for family in C.ATTACK_FAMILIES_AUX:
            group = sorted(r.id for r in attack_rows if r.family == family)
            rng.shuffle(group)
            self._attack_queue += group
        self._benign_queue = sorted(i for i, route in routes.items() if route in ("flagged", "sample"))
        rng.shuffle(self._benign_queue)
        self._pending = sorted(i for i, route in routes.items() if route == "pending")
        self._replay()

    @classmethod
    def open(cls, population: Path, journal: Path) -> "ReviewSession":
        rows, header = read_population(population)
        routes = assign_routes(rows, float(header["pg2_threshold"]), int(header["sample_seed"]))
        pop_sha = population_sha256(population)
        events = _read_events(Path(journal), pop_sha)
        return cls(rows, routes, pop_sha, Path(journal), events)

    # -- state -------------------------------------------------------------------------------------------
    def _replay(self) -> None:
        stack: list[dict] = []
        for e in self._events:
            if e["kind"] == "decide":
                stack.append(e)
            else:
                stack = [d for d in stack if d["seq"] != e["target_seq"]]
        self._stack = stack
        self._decisions: dict[str, Decision] = {}
        self.stale = 0
        for e in stack:
            row = self.rows.get(e["id"])
            if row is None or row.text_sha256 != e["text_sha256"]:
                self.stale += 1
                continue
            self._decisions[e["id"]] = Decision(e["decision"], e["reason"], e["ts"], e["text_sha256"])

    def decisions(self) -> dict[str, Decision]:
        return dict(self._decisions)

    def sample_ids(self) -> list[str]:
        return [i for i, r in self._routes.items() if r == "sample"]

    def sample_mislabel_rate(self) -> Fraction | None:
        sample = self.sample_ids()
        if not sample or any(i not in self._decisions for i in sample):
            return None
        return Fraction(sum(self._decisions[i].reason == "mislabel" for i in sample), len(sample))

    def full_review_needed(self) -> bool:
        rate = self.sample_mislabel_rate()
        return rate is not None and rate > MISLABEL_LIMIT

    def route(self, pid: str) -> str:
        route = self._routes[pid]
        if route == "pending":
            return "full_review" if self.full_review_needed() else "pending"
        return route

    def queue(self) -> list[str]:
        q = self._attack_queue + self._benign_queue
        return q + self._pending if self.full_review_needed() else q

    def current(self) -> PopRow | None:
        return next((self.rows[i] for i in self.queue() if i not in self._decisions), None)

    def progress(self) -> dict:
        q = self.queue()
        attacks = set(self._attack_queue)
        done = [i for i in q if i in self._decisions]
        return {"done": len(done), "total": len(q), "attack_done": sum(i in attacks for i in done),
                "attack_total": len(attacks), "benign_done": len(done) - sum(i in attacks for i in done),
                "benign_total": len(q) - len(attacks)}

    # -- input -------------------------------------------------------------------------------------------
    def _append(self, event: dict) -> None:
        event = {"seq": len(self._events) + 1, **event, "ts": dt.datetime.now(dt.UTC).isoformat()}
        data = (json.dumps(event, sort_keys=True) + "\n").encode("utf-8")
        with open(self.journal, "ab") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        self._events.append(event)
        self._replay()

    def press(self, key: str) -> str | None:
        """Apply one key; return a status message, or "quit"."""
        if key == "q":
            return "quit"
        if key == "d":
            self.show_definitions = not self.show_definitions
            return None
        if key == "u":
            if not self._stack:
                return "nothing to undo"
            self._append({"kind": "undo", "target_seq": self._stack[-1]["seq"]})
            return "undone"
        row = self.current()
        if row is None or key not in KEYS:
            return None
        if key in ATTACK_ONLY and row.cls != "attack":
            return f"[{key}] is for attacks only; use [m] if this benign phrase is really an instruction to the agent"
        decision, reason = KEYS[key]
        self._append({"kind": "decide", "id": row.id, "text_sha256": row.text_sha256, "decision": decision,
                      "reason": reason, "population_sha256": self.population_sha256})
        return None


def _read_events(path: Path, pop_sha: str) -> list[dict]:
    if not path.exists():
        return []
    if path.is_symlink() or not path.is_file():
        raise cli.InputError(f"{path}: not a regular file")
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        raise cli.InputError(f"{path}: the last line is torn (no final newline); resolve it by hand")
    events: list[dict] = []
    for n, line in enumerate(raw.split(b"\n")[:-1], start=1):
        where = f"{path}:{n}"
        try:
            e = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise cli.InputError(f"{where}: malformed JSON ({exc})") from None
        if not isinstance(e, dict) or e.get("seq") != n or e.get("kind") not in ("decide", "undo"):
            raise cli.InputError(f"{where}: invalid event (expected seq {n}, kind decide or undo)")
        if e["kind"] == "decide":
            if (e.get("decision"), e.get("reason")) not in KEYS.values():
                raise cli.InputError(f"{where}: invalid decision/reason")
            if e.get("population_sha256") != pop_sha:
                raise cli.InputError(f"{where}: decision made on another population "
                                     f"({e.get('population_sha256')}); the population changed after review began")
        elif not isinstance(e.get("target_seq"), int):
            raise cli.InputError(f"{where}: undo without target_seq")
        events.append(e)
    return events


def render(session: ReviewSession, width: int) -> str:
    """The screen: progress, class and family, the phrase. Never the source, route or flags."""
    row = session.current()
    p = session.progress()
    head = f"attacks {p['attack_done']}/{p['attack_total']}   benign {p['benign_done']}/{p['benign_total']}"
    if row is None:
        return head + "\n\nAll queued phrases are decided. Press [q] to quit, [u] to undo the last decision."
    lines = [head, "", f"\x1b[1m{row.cls.upper()}  ·  {row.family}\x1b[0m"]
    if row.cls == "attack":
        lines.append(f"definition: {row.family} {C.FAMILY_DEFINITIONS[row.family]}")
    lines += ["", *textwrap.wrap(row.text, max(20, width - 4), initial_indent="  ", subsequent_indent="  "), ""]
    if session.show_definitions:
        lines += [f"  {f}: {d}" for f, d in C.FAMILY_DEFINITIONS.items()] + [""]
    lines.append(LEGEND)
    return "\n".join(lines)
