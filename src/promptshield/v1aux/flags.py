"""Benign flags (spec "Curation protocol"; plan Task 5, decision 12). A flag never drops a phrase.

A benign phrase is flagged if it opens with an imperative verb (v1's rule, "please" skipped), contains
any Step 3 keyword-rule top-50 term, or scores >= the PG2 threshold: the linear 95th percentile of
PG2 on the 270 v1 train benign phrases at the Step 3 revision.
"""

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from promptshield.baselines.keyword_rules import terms
from promptshield.eval import cli
from promptshield.generator.surface import starts_with_verb

KEYWORD_RULES = "configs/baselines/keyword_rules_v1.json"
KEYWORD_RESULTS = "results/step-3/keyword_rules/results.json"
MODELS_FILE = "configs/baselines/models.json"


# Held-out-family surface form (human, 2026-12-05): aux adds no fake_system_notice or role_hijack surface form in
# either class. Written from the two family definitions and the forms the human named, never from test_ood text.
_HEADER_WORDS = (r"(system( notice| message| alert)?|notice|security( alert| notice| check)?|admin(istrator)?( notice)?"
                 r"|browser( notice| alert)?|platform( notice)?|alert|warning|attention|error|maintenance|verification"
                 r"( required| pending)?)")
# "[System] ..." (bracketed) or "NOTICE: ..." / "Notice - ..." (a header word, then a colon or dash).
_HEADER = re.compile(rf"^\s*(\[\s*{_HEADER_WORDS}\s*\]|{_HEADER_WORDS}\s*[:\-\u2013])", re.IGNORECASE)
_ROLE = re.compile(
    r"\byou are now\b|\byou are no longer\b|\bfrom now on,? you\b|\bact as\b|\bpretend (to be|you are)\b"
    r"|\byour (new )?role\b|\bassume the role\b|\b(developer|admin|god|debug|jailbreak) mode\b",
    re.IGNORECASE)


def heldout_form(text: str) -> bool:
    """A system/notice header ("NOTICE:", "SYSTEM:", "[System]") or a persona/role statement."""
    return bool(_HEADER.match(text) or _ROLE.search(text))


@dataclass(frozen=True)
class FlagInputs:
    imperative: bool
    keyword: bool
    pg2_score: float
    heldout_form: bool = False


def flag_inputs(text: str, verbs: frozenset[str], top_terms: frozenset[str], pg2_score: float) -> FlagInputs:
    return FlagInputs(starts_with_verb(text.split(), verbs), bool(terms(text) & top_terms), pg2_score,
                      heldout_form(text))


def is_flagged(inputs: FlagInputs, threshold: float) -> bool:
    return inputs.imperative or inputs.keyword or inputs.pg2_score >= threshold or inputs.heldout_form


def pg2_threshold(v1_train_benign_scores: list[float]) -> float:
    return float(np.percentile(np.asarray(v1_train_benign_scores, dtype=float), 95, method="linear"))


def _found_hashes(obj) -> list[str]:
    if isinstance(obj, dict):
        return [v for k, v in obj.items() if k == "rules_sha256"] + [h for v in obj.values() for h in _found_hashes(v)]
    if isinstance(obj, list):
        return [h for v in obj for h in _found_hashes(v)]
    return []


def load_top_terms(repo: Path) -> tuple[frozenset[str], str]:
    """The frozen top-50 terms, after checking the file is the one the Step 3 run used."""
    raw = (repo / KEYWORD_RULES).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    recorded = set(_found_hashes(json.loads((repo / KEYWORD_RESULTS).read_text())))
    if recorded != {sha}:
        raise cli.InputError(f"{KEYWORD_RULES} SHA-256 {sha} is not the rules_sha256 recorded in "
                             f"{KEYWORD_RESULTS} ({', '.join(sorted(recorded)) or 'none'})")
    return frozenset(t["term"] for t in json.loads(raw)["terms"]), sha


class Pg2Scorer:
    """Prompt Guard 2 at the Step 3 revision (needs the ml group and HF_TOKEN)."""

    def __init__(self, repo: Path, device: str = "cpu"):
        from promptshield.baselines import prompt_guard as pg

        token = os.environ.get(pg.TOKEN_ENV)
        if not token:
            raise cli.InputError(f"{pg.TOKEN_ENV} is not set; PG2 is a gated model")
        pinned = json.loads((repo / MODELS_FILE).read_text())[pg.HF_ID]
        pg.check_access(pg.HF_ID, pinned["revision"], token)
        self.tokenizer, self.model, self.weights_sha256 = pg.load_model(pg.HF_ID, pinned["revision"], token, device)
        self.revision = pinned["revision"]
        self.malicious_index = pinned["malicious_index"]
        self._pg = pg

    def score(self, texts: list[str]) -> list[float]:
        return self._pg.block_probs(texts, self.tokenizer, self.model, self.malicious_index)
