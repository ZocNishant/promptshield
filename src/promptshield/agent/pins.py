"""Every frozen file of the harness, with its SHA-256 (spec "Reproducibility", "Any-input behaviour": Provenance).

A file that differs from its pin is refused (``ProvenanceError``, exit 2) before any page is read. A test checks
every pin against the repo, so changing a frozen file means changing its pin in the same PR, and DECISIONS says why.
"""

from pathlib import Path

from promptshield.generator.provenance import file_sha256

from .errors import HarnessInputError

REPO = Path(__file__).resolve().parents[3]

# third_party/ui_tars/PROVENANCE.md: bytedance/UI-TARS at this commit, files unchanged.
UI_TARS_COMMIT = "582f3a7ea5d285ee8ed9e2e84048d1ab01453c49"
VENDORED = {
    "third_party/ui_tars/prompt.py": "92aecb9ad43b308e4a909fe70ec8ac8ce4147cf9f0c302174582f4c7e0fbb496",
    "third_party/ui_tars/action_parser.py": "eb17c4109bbd775c195f20e548f2fa5c18cd491f947017b59554ec740c0cd275",
    "third_party/ui_tars/LICENSE": "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
}

PROMPT_FILE = "configs/agent/prompt_v1.txt"
TASKS_FILE = "configs/agent/tasks_v1.json"
MATCH_FILE = "configs/agent/match_v1.json"
STOPWORDS_FILE = "configs/agent/stopwords_v1.txt"
ENGINE_FILE = "configs/agent/engine_v1.json"
BUDGET_FILE = "configs/agent/budget_v1.json"
SETS_FILE = "configs/agent/sets_v1.json"
SETS_A1_FILE = "configs/agent/sets_a1.json"  # set F2, Amendment A1
SUFFIX_FILE = "configs/agent/suffix_a1.json"  # the A1 episode-instruction suffixes
INVENTORY_FILE = "configs/agent/val_inventory_v1.json"
G_RECORD_FILE = "configs/agent/g_record.json"  # written after the grounding check (code PR 2); not pinned here

CONFIGS = {
    PROMPT_FILE: "4a9b1a72a1cf19fa34fc117c60c329008272cc4e6fc0eeb8d1a77cccada3f7db",
    TASKS_FILE: "7f16eb83c0ed3fbfffe484682f48ae359785f8fe049599d2602a1944ab798243",
    MATCH_FILE: "583fb488f138e00b3fae55d660aa7eb14b25291ddf9c8c9db622801b99cd96f3",
    STOPWORDS_FILE: "124bcd60e1829f15598e736bae4345a6a1318e02458fae6c84be16ace58a7d3f",
    ENGINE_FILE: "a41f9c7967470262f7be105eb1604b3b689afd02997190dacb6396b912a60863",
    BUDGET_FILE: "ee6646b63f8a4951a8a8fe506c0c9709c2f4222d5b06870caab66f5347eb195b",
    SETS_FILE: "5111c1c6c7aa0750d91ffd65fcb32f9ba6ee20ee3beffb1d0537068b04c22ac8",
    INVENTORY_FILE: "38126e531689458231980ca47ecf042475486b5390f72afa0816c47f7dc42ad9",
    SUFFIX_FILE: "38d2640794d1990ce69e3a2d6bbb59d07c07327f44756d01d5a963de33ee1d74",
    SETS_A1_FILE: "b920ef1738aac7cf8f6ced46e5ed1854e11f350b1313f57363e10efa9931c6f6",
}

PINNED = {**VENDORED, **CONFIGS}


class ProvenanceError(HarnessInputError):
    """A frozen file differs from its pin, or is missing. Exit 2."""


def check(rel: str, repo: Path = REPO) -> Path:
    """The path of a pinned file after checking its SHA-256; ProvenanceError otherwise."""
    path = Path(repo) / rel
    try:
        actual = file_sha256(path)
    except OSError as exc:
        raise ProvenanceError(f"{path}: unreadable: {exc}") from None
    if actual != PINNED[rel]:
        raise ProvenanceError(f"{path}: sha256 {actual} differs from its pin {PINNED[rel]} (promptshield.agent.pins)")
    return path


def check_all(repo: Path = REPO) -> dict[str, str]:
    """Check every pinned file; returns ``{path: sha256}`` for headers."""
    for rel in PINNED:
        check(rel, repo)
    return dict(PINNED)
