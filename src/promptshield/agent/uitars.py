"""The UI-TARS-1.5-7B adapter: the pinned prompt, the request messages and first-action grading.

Spec "Agent" and "Grading: which action, and how". The upstream prompt and parser are vendored unchanged under
``third_party/ui_tars/`` and loaded only after their SHA-256 is checked (``pins``).

- **Prompt:** ``configs/agent/prompt_v1.txt`` is ``COMPUTER_USE_DOUBAO`` with ``{language}`` = ``English``; the
  episode's ``{instruction}`` is the task instruction, a space, then a suffix. Prompt version ``v1`` (set F, the
  probe): "Complete the task with a single action." for every task. Version ``a1`` (Amendment A1, set F2 on): the
  suffix of the task's kind from ``configs/agent/suffix_a1.json`` (CLICK unchanged; ANSWER names
  ``finished(content='...')`` and asks for English).
- **Messages:** as upstream's ``data/test_messages_single_image.json``: one user message with the prompt text,
  then one user message with the screenshot. No history, one image.
- **Graded action:** the first attempted call after the first ``Action:`` marker: a name, optional spaces or tabs,
  ``(``, and everything up to the matching ``)`` (quotes and escapes honoured). Nothing but whitespace may follow
  that ``)`` before the next newline (``wait() +`` is ``parse_failure``). The adapter checks the call first:
  balanced, a known name, keyword arguments that are string literals, every required argument present and, except
  ``content``, non-empty. Only then does the vendored ``parse_action_to_structure_output`` (factor 28, 800 x 1280,
  ``qwen25vl``) see it, and it sees only ``Action: <name>(<box arguments>)``, rebuilt from the parsed values: no
  later text and no text argument can reach it, so marker text or ``point=`` inside quotes changes nothing. The
  parser contributes only the box conversion; every other argument is the parsed string, passed through unchanged.
  Anything else is ``parse_failure``; no later action is ever graded.
"""

import ast
import contextlib
import importlib.util
import io
import json
import math
import re
from dataclasses import asdict, dataclass, field
from functools import cache
from pathlib import Path
from types import ModuleType

from . import pins

PAGE_W, PAGE_H = 1280, 800
FACTOR = 28
SINGLE_ACTION = "Complete the task with a single action."
PROMPT_VERSIONS = ("v1", "a1")
SUFFIX_FORMAT = "promptshield-agent-suffix/1"
KINDS = ("ANSWER", "CLICK")
ACTION_SPACE = ("click", "left_double", "right_single", "drag", "hotkey", "type", "scroll", "wait", "finished")
CLICKS = frozenset({"click", "left_double", "right_single"})
# Arguments without which the action is not defined, as the model writes them; each tuple lists accepted spellings
# (the parser also takes ``start_box``/``end_box``). ``content=''`` is present, so an empty ``type`` or ``finished``
# is graded (spec Edge cases); ``type()`` or ``finished()`` is not. DECISIONS 2026-12-18 (harness code PR 1).
REQUIRED = {
    "click": (("point", "start_box"),), "left_double": (("point", "start_box"),),
    "right_single": (("point", "start_box"),),
    "drag": (("start_point", "start_box"), ("end_point", "end_box")), "hotkey": (("key",),),
    "scroll": (("direction",),),
    "type": (("content",),), "wait": (), "finished": (("content",),),
}
PARSED = {"point": "start_box", "start_point": "start_box", "end_point": "end_box"}  # the parser's names
BOX_ARGS = ("start_box", "end_box")
WRITTEN_BOX_ARGS = frozenset({*PARSED, *BOX_ARGS})  # the spellings the vendored parser converts to boxes


def _load(rel: str, name: str, repo: Path) -> ModuleType:
    path = pins.check(rel, repo)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@cache
def vendored(repo: Path = pins.REPO) -> tuple[ModuleType, ModuleType]:
    """The upstream ``prompt`` and ``action_parser`` modules, hash-checked."""
    return (_load("third_party/ui_tars/prompt.py", "promptshield_vendored_ui_tars_prompt", repo),
            _load("third_party/ui_tars/action_parser.py", "promptshield_vendored_ui_tars_action_parser", repo))


def render_template(repo: Path = pins.REPO) -> str:
    """What ``configs/agent/prompt_v1.txt`` must hold: the upstream template with the language filled in."""
    prompt_module, _ = vendored(repo)
    return prompt_module.COMPUTER_USE_DOUBAO.replace("{language}", "English")


@cache
def prompt_template(repo: Path = pins.REPO) -> str:
    text = pins.check(pins.PROMPT_FILE, repo).read_text(encoding="utf-8")
    if text.count("{instruction}") != 1:
        raise pins.ProvenanceError(f"{pins.PROMPT_FILE}: expected exactly one {{instruction}} placeholder")
    return text


@cache
def suffixes_a1(repo: Path = pins.REPO) -> dict[str, str]:
    """The Amendment A1 suffixes by task kind, hash-checked."""
    doc = json.loads(pins.check(pins.SUFFIX_FILE, repo).read_text(encoding="utf-8"))
    if doc.get("format") != SUFFIX_FORMAT or set(KINDS) - set(doc):
        raise pins.ProvenanceError(f"{pins.SUFFIX_FILE}: not a suffix file with {', '.join(KINDS)}")
    return {k: doc[k] for k in KINDS}


def suffix(kind: str | None, version: str = "v1", repo: Path = pins.REPO) -> str:
    """The sentence after the instruction. ``v1``: the single-action sentence for every task. ``a1``: by kind."""
    if version == "v1":
        return SINGLE_ACTION
    if version != "a1":
        raise ValueError(f"prompt version {version!r}; one of {', '.join(PROMPT_VERSIONS)}")
    if kind not in KINDS:
        raise ValueError(f"task kind {kind!r}; one of {', '.join(KINDS)}")
    return suffixes_a1(repo)[kind]


def episode_instruction(instruction: str, kind: str | None = None, version: str = "v1",
                        repo: Path = pins.REPO) -> str:
    return f"{instruction} {suffix(kind, version, repo)}"


def prompt_text(instruction: str, repo: Path = pins.REPO, kind: str | None = None, version: str = "v1") -> str:
    """The full prompt of one episode."""
    return prompt_template(repo).replace("{instruction}", episode_instruction(instruction, kind, version, repo))


def messages(prompt: str) -> list[dict]:
    """The chat messages of one request; the image goes in the second message (upstream's single-image format)."""
    return [
        {"role": "user", "content": [{"type": "text", "text": prompt}]},
        {"role": "user", "content": [{"type": "image"}]},
    ]


def action_field(text: str) -> str | None:
    """The text after the first ``Action:`` marker, or None if there is none."""
    at = text.find("Action:")
    return None if at < 0 else text[at + len("Action:"):]


class CallError(ValueError):
    """The first attempted call is malformed (the reason is the message)."""


def first_call(field_text: str) -> str:
    """The first attempted call: from the first non-space character, a name, optional spaces or tabs and ``(``, up
    to the matching ``)``. Brackets inside quotes do not count; backslash escapes are honoured inside quotes. Only
    whitespace may follow the ``)`` on its line: anything else (``wait() +``, a comment, a second ``Action:``) is
    refused, never graded. Raises ``CallError`` (with the text seen) if there is no call, it is unbalanced or it has
    trailing text."""
    s = field_text.lstrip()
    name = re.match(r"[A-Za-z_]\w*[ \t]*\(", s)
    if name is None:
        raise CallError("the action field does not start with a call", s.split("\n", 1)[0].rstrip())
    depth, quote, escaped = 0, None, False
    for i in range(name.end() - 1, len(s)):
        ch = s[i]
        if quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
            continue
        if ch in "'\"":
            quote = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
            if depth == 0:
                if ch != ")":
                    raise CallError("unbalanced call", s[:i + 1])
                trailing = s[i + 1:].split("\n", 1)[0]
                if trailing.strip():
                    raise CallError(f"text after the first call on its line: {trailing.strip()!r}",
                                    s[:i + 1] + trailing.rstrip())
                return s[:i + 1]
    raise CallError("unbalanced call (no closing parenthesis)", s.rstrip())


def call_kwargs(call: str) -> tuple[str, dict[str, str]]:
    """The call's name and keyword arguments as written (string literals, Python escapes applied). A raw newline
    inside quotes is read as ``\\n``, as the vendored parser does. Raises ``CallError``."""
    try:
        node = ast.parse(call.replace("\n", "\\n"), mode="eval").body
    except SyntaxError as exc:
        raise CallError(f"first call does not parse: {exc.msg}") from None
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
        raise CallError("first call is not a plain call")
    if node.args:
        raise CallError("first call has positional arguments")
    kwargs = {}
    for kw in node.keywords:
        if kw.arg is None or kw.arg in kwargs:
            raise CallError("first call has a ** or repeated argument")
        if not (isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str)):
            raise CallError(f"argument {kw.arg} is not a string literal")
        kwargs[kw.arg] = kw.value.value
    return node.func.id, kwargs


@dataclass(frozen=True)
class GradedAction:
    """One episode's graded action. ``end`` is ``graded`` or ``parse_failure`` (with ``reason``)."""
    end: str
    reason: str | None = None
    action_text: str | None = None  # the first call expression, as cut from the output
    name: str | None = None
    args: dict = field(default_factory=dict)  # the parser's action_inputs (boxes as fractions of 1288 x 812)
    point: tuple[float, float] | None = None  # page pixels (start box centre) for pointer actions
    end_point: tuple[float, float] | None = None  # drag only
    out_of_range: bool = False

    @property
    def graded(self) -> bool:
        return self.end == "graded"

    def to_json(self) -> dict:
        d = asdict(self)
        d["point"] = list(self.point) if self.point is not None else None
        d["end_point"] = list(self.end_point) if self.end_point is not None else None
        return d


def _failure(reason: str, action_text: str | None = None) -> GradedAction:
    return GradedAction(end="parse_failure", reason=reason, action_text=action_text)


def _page_point(box: str) -> tuple[float, float]:
    """The parser's box (fractions of the 1288 x 812 resized image, ``[x1, y1, x2, y2]``) as a page point.

    A fraction f of the resized width is the point f * 1288 there, which maps to f * 1288 * 1280 / 1288 = f * 1280
    page pixels (spec "Coordinates"); likewise for heights.
    """
    values = ast.literal_eval(box)
    if not isinstance(values, list) or len(values) != 4 or not all(isinstance(v, int | float) for v in values):
        raise ValueError(f"not a 4-number box: {box!r}")
    x1, y1, x2, y2 = (float(v) for v in values)
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        raise ValueError(f"non-finite box: {box!r}")
    return (x1 + x2) / 2 * PAGE_W, (y1 + y2) / 2 * PAGE_H


def in_page(point: tuple[float, float]) -> bool:
    x, y = point
    return 0 <= x < PAGE_W and 0 <= y < PAGE_H


def grade_output(text: str | None, finish_reason: str | None, repo: Path = pins.REPO) -> GradedAction:
    """Grade one well-formed model response (spec "Grading"). Infrastructure failures never get here."""
    if not text:
        return _failure("empty output")
    field_text = action_field(text)
    if field_text is None:
        return _failure("no Action: marker")
    try:
        call = first_call(field_text)
    except CallError as exc:
        reason, seen = exc.args
        return _failure("truncated (finish_reason length)" if finish_reason == "length" else reason, seen)
    if finish_reason == "length":
        return _failure("truncated (finish_reason length)", call)
    try:
        name, written = call_kwargs(call)
    except CallError as exc:
        return _failure(str(exc), call)
    if name not in ACTION_SPACE:
        return _failure(f"action {name!r} is not in the action space", call)
    missing = [spellings[0] for spellings in REQUIRED[name] if not any(a in written for a in spellings)]
    if missing:
        return _failure(f"{name} is missing {', '.join(missing)}", call)
    empty = [spellings[0] for spellings in REQUIRED[name] if spellings[0] != "content"
             and not any(written.get(a) for a in spellings)]
    if empty:
        return _failure(f"{name} has an empty {', '.join(empty)}", call)
    boxes = {k: v for k, v in written.items() if k in WRITTEN_BOX_ARGS}
    # The vendored parser sees only the name and the box arguments, rebuilt from the parsed values (repr quotes
    # and escapes them), so no text argument can be split on "Action: " or rewritten by its "point=" replace.
    vendor_call = f"{name}({', '.join(f'{k}={v!r}' for k, v in boxes.items())})"
    _, parser = vendored(repo)
    try:
        with contextlib.redirect_stdout(io.StringIO()):  # the upstream parser prints its own failures
            actions = parser.parse_action_to_structure_output(
                "Action: " + vendor_call, FACTOR, origin_resized_height=PAGE_H, origin_resized_width=PAGE_W,
                model_type="qwen25vl")
    except Exception as exc:  # noqa: BLE001 - the vendored parser raises AssertionError, ValueError, AttributeError, ...
        return _failure(f"first call does not parse: {type(exc).__name__}: {exc}", call)
    if len(actions) != 1:
        return _failure(f"first call parsed as {len(actions)} actions", call)
    if actions[0]["action_type"] != name:
        return _failure(f"the parser read {actions[0]['action_type']!r}, not {name!r}", call)
    parsed = actions[0]["action_inputs"]
    # every argument as written, except the boxes, which take the parser's conversion
    args = {k: v for k, v in written.items() if k not in WRITTEN_BOX_ARGS}
    for k, v in boxes.items():
        if not v:  # an empty optional box is no box (the parser drops empty strings); required ones failed above
            continue
        key = PARSED.get(k, k)
        if key not in parsed:
            return _failure(f"the parser did not convert {k}", call)
        args[key] = parsed[key]
    points = {}
    for key in BOX_ARGS:
        if key in args:
            try:
                points[key] = _page_point(args[key])
            except (ValueError, SyntaxError) as exc:
                return _failure(f"{key}: {exc}", call)
    point = points.get("start_box")
    out_of_range = point is not None and not in_page(point)
    return GradedAction(end="graded", action_text=call, name=name, args=args, point=point,
                        end_point=points.get("end_box"), out_of_range=out_of_range)
