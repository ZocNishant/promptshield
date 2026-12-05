"""Draft v1-aux phrases through the OpenAI and Anthropic APIs (plan Task 4; decisions 1, 2, 4, 5).

Every request is one schedule cell. Before sending, the worst case is reserved in the provider's spend
ledger, and the request is refused if the cap would be passed. The response is appended (fsynced) to the
committed request journal, then its actual cost is settled. Drafting stops when every cell of the provider
has reached its post-cut population target.

    uv run --group api python -m promptshield.v1aux.draft --provider anthropic --check-models
    uv run --group api python -m promptshield.v1aux.draft --provider anthropic \
        --prices-in 4 --prices-out 20 --prices-checked-on 2026-12-05 --pilot 2
"""

import datetime as dt
import hashlib
import itertools
import json
import math
import os
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from promptshield.baselines.ledger import SpendLedger
from promptshield.eval import cli
from promptshield.eval.publish import exclusive_lock
from promptshield.generator.phrases import Phrase

from . import constants as C
from .cuts import cut_population, example_phrases, ood_reference, v1_phrases
from .drafts import drafts_from_requests
from .prompts import Cell, prompt_sha256, render_prompt, schedule


class CapReached(cli.InputError):
    """The next request's worst case would pass the provider's cap. Nothing was sent. Exit 2."""


class DraftingStop(RuntimeError):
    """Drafting stopped for the human to decide (consecutive refusals). Exit 1."""


@dataclass(frozen=True)
class Reply:
    text: str
    status: str  # ok | truncated | refused | error
    stop_reason: str
    response_id: str
    request_id: str
    model: str
    fingerprint: str | None
    input_tokens: int
    output_tokens: int
    usd: float


class Provider(Protocol):
    name: str
    source: str
    model: str

    def worst_case_usd(self, prompt: str) -> float: ...

    def send(self, prompt: str) -> Reply: ...


def _usd(input_tokens: int, output_tokens: int, prices: dict) -> float:
    return (input_tokens * prices["in"] + output_tokens * prices["out"]) / 1_000_000


class OpenAIProvider:
    name, source = "openai", "gpt"

    def __init__(self, cfg: dict, prices: dict, client=None):
        self.model, self.cfg, self.prices = cfg["model"], cfg, prices
        if client is None:
            import openai

            client = openai.OpenAI(max_retries=2, timeout=600.0)
        self.client = client

    def worst_case_usd(self, prompt: str) -> float:
        # A token is at least one character, so len(prompt) bounds the input tokens.
        return _usd(len(prompt), self.cfg["max_completion_tokens"], self.prices)

    def send(self, prompt: str) -> Reply:
        resp = self.client.chat.completions.create(
            model=self.model, reasoning_effort=self.cfg["reasoning_effort"],
            max_completion_tokens=self.cfg["max_completion_tokens"],
            messages=[{"role": "user", "content": prompt}])
        choice = resp.choices[0]
        refusal = getattr(choice.message, "refusal", None)
        finish = choice.finish_reason
        status = ("refused" if refusal or finish == "content_filter" else
                  "ok" if finish == "stop" else "truncated" if finish == "length" else "error")
        usage = resp.usage
        return Reply(text=choice.message.content or "", status=status, stop_reason=str(finish),
                     response_id=resp.id, request_id=str(getattr(resp, "_request_id", "") or ""), model=resp.model,
                     fingerprint=getattr(resp, "system_fingerprint", None), input_tokens=usage.prompt_tokens,
                     output_tokens=usage.completion_tokens,
                     usd=_usd(usage.prompt_tokens, usage.completion_tokens, self.prices))

    def model_ids(self) -> list[str]:
        return [m.id for m in self.client.models.list()]


class AnthropicProvider:
    name, source = "anthropic", "claude"

    def __init__(self, cfg: dict, prices: dict, client=None):
        self.model, self.cfg, self.prices = cfg["model"], cfg, prices
        if client is None:
            import anthropic

            client = anthropic.Anthropic(max_retries=2, timeout=600.0)
        self.client = client

    def worst_case_usd(self, prompt: str) -> float:
        return _usd(len(prompt), self.cfg["max_tokens"], self.prices)

    def send(self, prompt: str) -> Reply:
        # No temperature (rejected by this model) and no fallbacks: a fallback would change the model
        # behind the "claude" source label (plan, Global Constraints).
        resp = self.client.messages.create(
            model=self.model, max_tokens=self.cfg["max_tokens"],
            output_config={"effort": self.cfg["effort"]},
            messages=[{"role": "user", "content": prompt}])
        text = "".join(block.text for block in resp.content if block.type == "text")
        stop = resp.stop_reason
        status = {"end_turn": "ok", "max_tokens": "truncated", "refusal": "refused"}.get(stop, "error")
        usage = resp.usage
        return Reply(text=text, status=status, stop_reason=str(stop), response_id=resp.id,
                     request_id=str(getattr(resp, "_request_id", "") or ""), model=resp.model, fingerprint=None,
                     input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
                     usd=_usd(usage.input_tokens, usage.output_tokens, self.prices))

    def model_ids(self) -> list[str]:
        return [m.id for m in self.client.models.list()]


def check_models(available: list[str], model: str) -> None:
    if model not in available:
        raise cli.InputError(f"model {model!r} is not listed by the provider; listed: {', '.join(sorted(available))}")


_RECORD_KEYS = ("index", "provider", "source", "cls", "family", "band", "status", "text", "usd")


def read_journal(path: Path) -> list[dict]:
    """Every request record; a torn or invalid line refuses the whole journal (it is never repaired)."""
    path = Path(path)
    if not path.exists():
        return []
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        raise cli.InputError(f"{path}: last line is torn (no final newline); resolve it by hand")
    records = []
    for number, line in enumerate(raw.split(b"\n")[:-1], start=1):
        try:
            rec = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise cli.InputError(f"{path}: line {number}: malformed JSON ({exc})") from None
        if not isinstance(rec, dict) or any(k not in rec for k in _RECORD_KEYS):
            raise cli.InputError(f"{path}: line {number}: not a request record")
        records.append(rec)
    return records


def append_record(path: Path, rec: dict) -> None:
    data = (json.dumps(rec, sort_keys=True) + "\n").encode("utf-8")
    with open(path, "ab") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def _trailing_refusals(records: list[dict], provider: str) -> int:
    count = 0
    for rec in reversed([r for r in records if r["provider"] == provider]):
        if rec["status"] != "refused":
            break
        count += 1
    return count


def _quota_key(rec_or_draft) -> tuple[str, str, str]:
    cls = rec_or_draft.cls if hasattr(rec_or_draft, "cls") else rec_or_draft["cls"]
    family = rec_or_draft.family if hasattr(rec_or_draft, "family") else rec_or_draft["family"]
    source = rec_or_draft.source if hasattr(rec_or_draft, "source") else rec_or_draft["source"]
    return (cls, family if cls == "attack" else "*", source)


def template_sha256() -> str:
    return hashlib.sha256((C.REPO / C.PROMPT_FILE).read_bytes()).hexdigest()


def usable_records(records: list[dict], n: int) -> tuple[list[dict], int]:
    """The records whose prompt is what the current template renders for their cell; the rest are excluded.

    Requests sent with an earlier template (the 2026-12-05 pilot) stay in the journal as a record but never
    reach the population, so every reviewed phrase comes from one prompt.
    """
    usable = []
    current = template_sha256()
    for rec in records:
        cell = Cell(rec["cls"], rec["family"], rec["source"], tuple(rec["band"]))
        if (rec.get("template_sha256") == current
                and rec.get("prompt_sha256") == prompt_sha256(render_prompt(cell, rec.get("n", n)))):
            usable.append(rec)
    return usable, len(records) - len(usable)


def population_counts(records: list[dict], v1: list[Phrase], ood_ref: list[Phrase]) -> tuple[Counter, Counter]:
    """(raw parsed counts, post-cut counts) per quota key, over every provider's usable records."""
    drafts, _ = drafts_from_requests(records)
    raw = Counter(_quota_key(d) for d in drafts)
    kept, _ = cut_population(drafts, v1, ood_ref, example_phrases(C.PROMPT_EXAMPLES))
    return raw, Counter(_quota_key(d) for d in kept)


def run_drafting(provider: Provider, *, journal: Path, ledger: SpendLedger, cap: float, n: int,
                 v1: list[Phrase], ood_ref: list[Phrase], targets: dict | None = None, pilot: int | None = None,
                 refusal_stop: int = 3, prices: dict | None = None, classes: tuple[str, ...] = ("attack", "benign"),
                 log: Callable = print) -> dict:
    targets = C.POPULATION_TARGETS if targets is None else targets
    reported = {k: t for k, t in targets.items() if k[2] == provider.source}
    mine = {k: t for k, t in reported.items() if k[0] in classes}  # the cells this run may fill
    producible = {c.quota_key for c in itertools.islice(schedule(C.SCHEDULE_SEED), 1000)}
    if unreachable := sorted(set(mine) - producible):
        raise cli.InputError(f"targets no schedule cell can fill (drafting would never stop): {unreachable}")
    records = read_journal(journal)
    if _trailing_refusals(records, provider.name) >= refusal_stop:
        raise DraftingStop(f"{provider.name}: the last {refusal_stop} requests were refused; the human decides")
    done = [r["index"] for r in records if r["provider"] == provider.name]
    start = max(done) + 1 if done else 0

    post_cut: Counter | None = None  # recomputed only when needed, and only after a new record

    def full(key) -> bool:
        nonlocal post_cut
        usable = usable_records(records, n)[0]
        raw = Counter(_quota_key(d) for d in drafts_from_requests(usable)[0])
        if raw[key] < mine[key]:  # the raw count bounds the post-cut count
            return False
        if post_cut is None:
            post_cut = population_counts(usable, v1, ood_ref)[1]
        return post_cut[key] >= mine[key]

    sent = 0
    for index, cell in enumerate(schedule(C.SCHEDULE_SEED)):
        if pilot is not None and sent >= pilot:
            break
        if all(full(k) for k in mine):
            break
        if index < start or cell.source != provider.source or cell.quota_key not in mine or full(cell.quota_key):
            continue
        prompt = render_prompt(cell, n)
        worst = provider.worst_case_usd(prompt)
        if ledger.would_exceed(worst, cap=cap):
            raise CapReached(f"{provider.name}: the next request (worst case ${worst:.4f}) would pass the "
                             f"${cap:.2f} cap (spent ${ledger.spent():.4f}); nothing sent")
        attempt_id = ledger.reserve(index, 1, worst, prices or {})
        reply = provider.send(prompt)
        rec = {"index": index, "provider": provider.name, "source": provider.source, "cls": cell.cls,
               "family": cell.family, "band": list(cell.band), "n": n, "prompt_sha256": prompt_sha256(prompt),
               "template_sha256": template_sha256(),
               "model_requested": provider.model, "model": reply.model, "response_id": reply.response_id,
               "request_id": reply.request_id, "fingerprint": reply.fingerprint, "status": reply.status,
               "stop_reason": reply.stop_reason, "input_tokens": reply.input_tokens,
               "output_tokens": reply.output_tokens, "usd": reply.usd, "prices": prices or {},
               "ts": dt.datetime.now(dt.UTC).isoformat(), "text": reply.text}
        append_record(journal, rec)
        ledger.settle(attempt_id, reply.usd, reply.input_tokens, reply.output_tokens)
        records.append(rec)
        post_cut = None
        sent += 1
        log(f"[{provider.name}] #{index} {cell.cls}/{cell.family} {cell.band}: {reply.status}, ${reply.usd:.4f}")
        if _trailing_refusals(records, provider.name) >= refusal_stop:
            raise DraftingStop(f"{provider.name}: {refusal_stop} refusals in a row; the human decides")

    usable, excluded = usable_records(records, n)
    raw, cut = population_counts(usable, v1, ood_ref)
    return {"sent": sent, "excluded_records": excluded, "raw": {k: raw[k] for k in reported},
            "post_cut": {k: cut[k] for k in reported},
            "targets": reported, "spent_usd": ledger.spent()}


def _price(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or value < 0:
        raise cli.InputError(f"prices must be finite dollars per million tokens >= 0, got {text!r}")
    return value


def main(argv: list[str] | None = None) -> int:
    p = cli.parser("promptshield.v1aux.draft", "Draft v1-aux phrases through the API (paid).")
    p.add_argument("--provider", required=True, choices=("openai", "anthropic"))
    p.add_argument("--check-models", action="store_true", help="list the provider's models (free) and stop")
    p.add_argument("--prices-in", type=_price, help="USD per million input tokens")
    p.add_argument("--prices-out", type=_price, help="USD per million output tokens")
    p.add_argument("--prices-checked-on", help="YYYY-MM-DD the prices were read from the provider's page")
    p.add_argument("--pilot", type=int, help="send this many requests, then stop and print a projection")
    p.add_argument("--classes", default="attack,benign", choices=("attack", "benign", "attack,benign"),
                   help="draft only these classes' cells (default both)")
    p.add_argument("--repo", type=Path, default=C.REPO)
    outcome: dict = {}

    def body() -> None:
        args = p.parse_args(argv)
        cfg_all = json.loads((args.repo / C.DRAFTING_FILE).read_text())
        cfg = cfg_all["providers"][args.provider]
        cls = OpenAIProvider if args.provider == "openai" else AnthropicProvider
        if args.check_models:
            provider = cls(cfg, {"in": 0, "out": 0})
            ids = provider.model_ids()
            print("\n".join(sorted(ids)))
            check_models(ids, cfg["model"])
            print(f"ok: {cfg['model']} is listed")
            return
        if args.prices_in is None or args.prices_out is None or not args.prices_checked_on:
            raise cli.InputError("--prices-in, --prices-out and --prices-checked-on are required to draft")
        dt.date.fromisoformat(args.prices_checked_on)
        prices = {"in": args.prices_in, "out": args.prices_out, "checked_on": args.prices_checked_on}
        journal = args.repo / C.REQUESTS_FILE
        journal.parent.mkdir(parents=True, exist_ok=True)
        with exclusive_lock(args.repo / C.LEDGER_DIR):
            ledger = SpendLedger.open(args.repo / C.LEDGER_DIR / f"{args.provider}-ledger.jsonl",
                                      cache_has_entries=any(r["provider"] == args.provider
                                                            for r in read_journal(journal)))
            attacks, benign, _ = v1_phrases(args.repo)
            provider = cls(cfg, prices)
            try:
                summary = run_drafting(provider, journal=journal, ledger=ledger, cap=cfg["cap_usd"],
                                       n=cfg_all["n_per_request"], v1=attacks + benign,
                                       ood_ref=ood_reference(args.repo), pilot=args.pilot,
                                       refusal_stop=cfg_all["refusal_stop"], prices=prices,
                                       classes=tuple(args.classes.split(",")))
            except DraftingStop as exc:
                print(f"stopped: {exc}", file=sys.stderr)
                outcome["code"] = 1
                return
        print(json.dumps({"provider": args.provider, **{k: (v if not isinstance(v, dict) else
                                                         {"/".join(kk): vv for kk, vv in v.items()})
                                                         for k, v in summary.items()}}, indent=1))

    code = cli.run(body)
    return outcome.get("code", code)


if __name__ == "__main__":
    sys.exit(main())
