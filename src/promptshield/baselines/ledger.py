"""The API judge's append-only spend ledger (spec "Spend ledger"; plan Task 18, decision 18).

One JSON line per event, each flushed and fsynced before the caller goes on:

- ``reserve``: ``{kind, attempt_id, index, attempt, usd_worst_case, prices, ts}``, before every attempt;
- ``settle``: ``{kind, attempt_id, usd_actual, input_tokens, output_tokens, ts}``, when usage returns.

Spend so far = settled ``usd_actual`` + unsettled ``usd_worst_case``; a reservation is never
released. Any line that is not complete, newline-terminated JSON with valid fields refuses the
whole ledger (amendment 1): the code never skips or repairs a line. The file is only ever opened in
``"ab"`` mode; nothing here truncates or rewrites it.
"""

import datetime as dt
import json
import math
import os
from pathlib import Path

from promptshield.eval.cli import InputError

CAP_USD = 6.0  # Step 3 hard cap for the GPT judge (the human, 2026-12-03; was $30 for Haiku)


class LedgerError(InputError):
    """The ledger is torn, malformed or missing when it must exist. Exit 2; names the file and line."""


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_usd(v) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v) and v >= 0


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat()


class SpendLedger:
    def __init__(self, path: Path, reserved: dict[str, float], settled: dict[str, float]):
        self.path = path
        self._reserved = reserved  # attempt_id -> usd_worst_case
        self._settled = settled  # attempt_id -> usd_actual

    @classmethod
    def open(cls, path: Path, cache_has_entries: bool) -> "SpendLedger":
        """Load (or create) the ledger, refusing any line it can't account for."""
        path = Path(path)
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise LedgerError(f"{path}: not a regular file")
        if not path.exists():
            if cache_has_entries:
                raise LedgerError(f"{path} is missing but the judge cache has entries: spend is unknown; "
                                  f"find the ledger or start a new cache")
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "ab") as f:
                os.fsync(f.fileno())
            return cls(path, {}, {})
        reserved: dict[str, float] = {}
        settled: dict[str, float] = {}
        raw = path.read_bytes()
        lines = raw.split(b"\n")
        if lines[-1] != b"":
            raise LedgerError(f"{path}: line {len(lines)} is torn (no final newline); resolve it by hand")
        for number, line in enumerate(lines[:-1], start=1):
            where = f"{path}: line {number}"
            try:
                event = json.loads(line)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise LedgerError(f"{where}: malformed JSON ({exc}); resolve it by hand") from None
            if not isinstance(event, dict):
                raise LedgerError(f"{where}: not a JSON object")
            kind = event.get("kind")
            aid = event.get("attempt_id")
            if kind == "reserve":
                ok = (aid == f"r{len(reserved) + 1}" and _is_int(event.get("index")) and event["index"] >= 0
                      and _is_int(event.get("attempt")) and event["attempt"] >= 1
                      and _is_usd(event.get("usd_worst_case")) and isinstance(event.get("prices"), dict)
                      and isinstance(event.get("ts"), str))
                if not ok:
                    raise LedgerError(f"{where}: invalid reserve line (expected attempt_id r{len(reserved) + 1})")
                reserved[aid] = float(event["usd_worst_case"])
            elif kind == "settle":
                if aid not in reserved:
                    raise LedgerError(f"{where}: settle for unknown attempt_id {aid!r}")
                if aid in settled:
                    raise LedgerError(f"{where}: attempt_id {aid!r} settled twice")
                ok = (_is_usd(event.get("usd_actual")) and _is_int(event.get("input_tokens"))
                      and _is_int(event.get("output_tokens")) and isinstance(event.get("ts"), str))
                if not ok:
                    raise LedgerError(f"{where}: invalid settle line")
                settled[aid] = float(event["usd_actual"])
            else:
                raise LedgerError(f"{where}: unknown kind {kind!r}")
        return cls(path, reserved, settled)

    def _parts(self) -> list[float]:
        return [self._settled.get(aid, worst) for aid, worst in self._reserved.items()]

    def spent(self) -> float:
        """Settled actual cost plus unsettled worst cases."""
        return math.fsum(self._parts())

    def would_exceed(self, usd: float, cap: float = CAP_USD) -> bool:
        return math.fsum([*self._parts(), usd]) > cap

    def _append(self, event: dict) -> None:
        data = (json.dumps(event, sort_keys=True) + "\n").encode("utf-8")
        with open(self.path, "ab") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())

    def reserve(self, index: int, attempt: int, usd_worst_case: float, prices: dict) -> str:
        """Append a fsynced reservation and return its attempt id (``r<n>``)."""
        if not _is_usd(usd_worst_case):
            raise ValueError(f"bad reservation {usd_worst_case!r}")
        aid = f"r{len(self._reserved) + 1}"
        self._append({"kind": "reserve", "attempt_id": aid, "index": index, "attempt": attempt,
                      "usd_worst_case": usd_worst_case, "prices": prices, "ts": _now()})
        self._reserved[aid] = float(usd_worst_case)
        return aid

    def settle(self, attempt_id: str, usd_actual: float, input_tokens: int, output_tokens: int) -> None:
        if attempt_id not in self._reserved or attempt_id in self._settled:
            raise ValueError(f"cannot settle {attempt_id!r}: unknown or already settled")
        self._append({"kind": "settle", "attempt_id": attempt_id, "usd_actual": usd_actual,
                      "input_tokens": input_tokens, "output_tokens": output_tokens, "ts": _now()})
        self._settled[attempt_id] = float(usd_actual)

    def worst_case_of(self, attempt_id: str) -> float:
        return self._reserved[attempt_id]
