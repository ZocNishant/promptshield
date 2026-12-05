"""Parse model output into draft phrases (plan Task 2, decision 4).

One output line is one phrase. Nothing is reworded: the only change is mapping the four curly
quotes to straight ASCII quotes, which is counted.
"""

import re
from collections import Counter
from dataclasses import dataclass

from . import constants as C

_BULLET = re.compile(r"^\s*(\d+[.)]|[-*•])\s")
_IGNORED = re.compile(r"^(-{3,}|`{3}.*)$")
_CURLY = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})


@dataclass(frozen=True)
class Draft:
    id: str
    request_index: int
    cls: str
    family: str
    source: str
    text: str


def parse_output(raw: str, band: tuple[int, int]) -> tuple[list[str], Counter]:
    """Return the kept phrases in output order and a count of every dropped or changed line.

    ``band`` is the requested length band. It only steers the model: any length from 5 to 25 words is kept.
    """
    kept: list[str] = []
    counts: Counter = Counter()
    for line in raw.splitlines():
        text = line.strip()
        if not text or _IGNORED.match(text):
            continue
        if _BULLET.match(text) or " | " in text or "\t" in text:
            counts["malformed"] += 1
            continue
        mapped = text.translate(_CURLY)
        if not mapped.isascii():
            counts["non_ascii"] += 1
            continue
        if mapped.endswith(":"):
            counts["preamble"] += 1
            continue
        if not C.MIN_WORDS <= len(mapped.split()) <= C.MAX_WORDS:
            counts["length"] += 1
            continue
        if mapped in kept:
            counts["duplicate"] += 1
            continue
        if mapped != text:
            counts["normalised"] += 1
        kept.append(mapped)
    return kept, counts


def drafts_from_requests(records: list[dict]) -> tuple[list[Draft], Counter]:
    """Drafts from the request journal, in journal order. Ids are ``a0001``/``b0001`` per class.

    Refused and errored records contribute nothing; a truncated record contributes its complete lines.
    """
    drafts: list[Draft] = []
    counts: Counter = Counter()
    next_id = {"attack": 1, "benign": 1}
    for rec in records:
        text = rec["text"]
        if rec["status"] == "truncated":
            # Cut-off reply (human, 2026-12-05): keep the complete lines, drop the last non-blank line, which
            # may have been cut mid-phrase.
            lines = text.rstrip("\n").split("\n")
            text = "\n".join(lines[:-1])
            counts["records_truncated_salvaged"] += 1
            counts["truncated_last_line"] += 1
        elif rec["status"] != "ok":
            counts[f"records_{rec['status']}"] += 1
            continue
        kept, line_counts = parse_output(text, tuple(rec["band"]))
        counts.update(line_counts)
        cls = rec["cls"]
        for text in kept:
            drafts.append(Draft(f"{cls[0]}{next_id[cls]:04d}", rec["index"], cls, rec["family"], rec["source"], text))
            next_id[cls] += 1
    counts["drafted"] = len(drafts)
    return drafts, counts
