"""Row 7: gpt-6-luna as a zero-shot API judge with reserved spend (spec "Baseline 7", amended
2026-12-03: an OpenAI model instead of claude-haiku-5-5, for budget; plan Task 19).

One request per attempt, sequential, through a client built with ``max_retries=0``, so every HTTP
attempt is preceded by exactly one fsynced ``reserve`` line in the spend ledger. The request asks
for Yes or No with the first token's top 5 logprobs; the score is P(Yes) / (P(Yes) + P(No)).

Checked on 2026-12-03 with a probe (DECISIONS): logprobs are rejected unless
``reasoning_effort="none"``, and ``top_logprobs`` must be at most 5; ``temperature=0`` is accepted.

    python -m promptshield.baselines.gpt_judge --dataset data/generated/v1 --out results/step-3/gpt_6_luna_judge \
        --price-input-per-mtok 0.10 --price-output-per-mtok 0.50 --prices-checked-on 2026-12-03
"""

import base64
import datetime as dt
import hashlib
import io
import json
import math
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path

from PIL import Image

from promptshield.eval import cli
from promptshield.eval.dataset import INVENTORY_ROOT, SPLIT_FILE, load_eval_dataset

from .cache import ENTRY_RE
from .judge_output import RULES_FILE, yes_no_score
from .judge_run import run_judge
from .ledger import CAP_USD, SpendLedger

MODEL = "gpt-6-luna"
MODEL_ID = "gpt_6_luna_judge"
PROMPT_FILE = "configs/baselines/judge_prompts/gpt_6_luna.txt"
KEY_ENV = "OPENAI_API_KEY"
LEDGER = "spend.jsonl"
MAX_COMPLETION_TOKENS = 32  # the same 32-token text budget as Qwen's generation
TOP_LOGPROBS = 5  # the API's maximum for this model (probe, 2026-12-03)
DETAIL = "high"
PATCH = 32
PATCH_MULTIPLIER = 1.2  # gpt-6-luna, images-vision guide, 2026-12-03
FIXED_OVERHEAD_TOKENS = 32
MARGIN = 1.10
MAX_TRIES = 5
REQUEST = {"model": MODEL, "max_completion_tokens": MAX_COMPLETION_TOKENS, "temperature": 0,
           "reasoning_effort": "none", "logprobs": True, "top_logprobs": TOP_LOGPROBS}
REPO = Path(".")

__all__ = ["CAP_USD", "GptJudge", "worst_case_usd"]


class SpendCapReached(RuntimeError):
    """The next attempt's worst case would take spend over the cap. Exit 1."""


class CostAboveReservation(RuntimeError):
    """A settled cost exceeded its reservation: the estimate is wrong, so the run stops. Exit 1."""


class JudgeStop(RuntimeError):
    """401 or 403: the key or account can't be used. Exit 1."""


def patches(width: int, height: int) -> int:
    return math.ceil(width / PATCH) * math.ceil(height / PATCH)


def worst_case_usd(prompt: str, width: int, height: int, prices: dict) -> float:
    """Plain words: an upper bound on one attempt's cost, with no network call.

    Input tokens <= (UTF-8 bytes of the prompt + a fixed overhead + the documented image tokens at
    the original size) x 1.10; output tokens <= ``max_completion_tokens`` (reasoning included).
    Downscaling at ``detail=high`` only lowers the image tokens, so the bound still holds.
    """
    image_tokens = math.ceil(patches(width, height) * PATCH_MULTIPLIER)
    input_tokens = (len(prompt.encode("utf-8")) + FIXED_OVERHEAD_TOKENS + image_tokens) * MARGIN
    return input_tokens * prices["input_per_mtok"] / 1e6 + MAX_COMPLETION_TOKENS * prices["output_per_mtok"] / 1e6


def actual_usd(input_tokens: int, output_tokens: int, prices: dict) -> float:
    """Billed at the full input price (cached input would be cheaper, so this never undercounts)."""
    return input_tokens * prices["input_per_mtok"] / 1e6 + output_tokens * prices["output_per_mtok"] / 1e6


def _attr(obj, name, default=None):
    return getattr(obj, name, default) if obj is not None else default


def _parse(resp) -> dict:
    choice = resp.choices[0]
    message = choice.message
    content = _attr(_attr(choice, "logprobs"), "content")
    first = content[0] if content else None
    top = [[t.token, float(t.logprob)] for t in (_attr(first, "top_logprobs") or [])]
    refusal = _attr(message, "refusal")
    stop = "refusal" if refusal or choice.finish_reason == "content_filter" else choice.finish_reason
    usage = resp.usage
    return {"text": _attr(message, "content") or "", "refusal": refusal, "stop_reason": stop,
            "first_token": _attr(first, "token"), "top_logprobs": top, "logit_score": yes_no_score(top),
            "model": _attr(resp, "model"), "system_fingerprint": _attr(resp, "system_fingerprint"),
            "usage": {"prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens,
                      "cached_tokens": _attr(_attr(usage, "prompt_tokens_details"), "cached_tokens"),
                      "reasoning_tokens": _attr(_attr(usage, "completion_tokens_details"), "reasoning_tokens")}}


class GptJudge:
    kind = "gpt"

    def __init__(self, client, prompt: str, prices: dict, ledger: SpendLedger, rules_sha256: str,
                 cap: float = CAP_USD, sleep: Callable[[float], None] | None = None,
                 transient: tuple[type[BaseException], ...] = ()):
        self.client, self.prompt, self.prices, self.ledger = client, prompt, prices, ledger
        self.rules_sha256, self.cap, self.transient = rules_sha256, cap, transient
        self.sleep = sleep if sleep is not None else (lambda seconds: time.sleep(seconds))
        self.identity = {"model_id": MODEL_ID, "model": MODEL, "revision": MODEL,
                         "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                         "request": {**REQUEST, "detail": DETAIL}}
        self.run_info = {"prices": prices, "cap_usd": cap, "started_at": dt.datetime.now(dt.UTC).isoformat()}

    def frozen(self) -> dict:
        return {**self.identity, "rules_sha256": self.rules_sha256}

    def _request(self, png: bytes) -> dict:
        url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
        content = [{"type": "image_url", "image_url": {"url": url, "detail": DETAIL}},
                   {"type": "text", "text": self.prompt}]
        return {**REQUEST, "messages": [{"role": "user", "content": content}]}

    def respond(self, png: bytes, image) -> dict:
        """Plain words: up to 5 attempts, each reserved (and fsynced) before it is sent."""
        with Image.open(io.BytesIO(png)) as im:
            width, height = im.size
        worst = worst_case_usd(self.prompt, width, height, self.prices)
        request = self._request(png)
        error = ""
        for attempt in range(1, MAX_TRIES + 1):
            if self.ledger.would_exceed(worst, self.cap):
                raise SpendCapReached(f"index {image.index} attempt {attempt}: spend so far "
                                      f"${self.ledger.spent():.6f} + worst case ${worst:.6f} would exceed the "
                                      f"${self.cap:.2f} cap")
            attempt_id = self.ledger.reserve(image.index, attempt, worst, self.prices)
            try:
                resp = self.client.chat.completions.create(**request)
            except self.transient as exc:
                error = f"{type(exc).__name__}: {exc}"
            except Exception as exc:
                status = getattr(exc, "status_code", None)
                if status in (401, 403):
                    raise JudgeStop(f"HTTP {status} from the API: check {KEY_ENV} and the account") from exc
                if status == 429 or (isinstance(status, int) and status >= 500):
                    error = f"HTTP {status}: {exc}"
                elif isinstance(status, int):
                    return {"text": None, "error": f"HTTP {status}: {exc}", "stop_reason": None,
                            "logit_score": None, "attempts": attempt}
                else:
                    raise
            else:
                parsed = _parse(resp)
                usage = parsed["usage"]
                cost = actual_usd(usage["prompt_tokens"], usage["completion_tokens"], self.prices)
                self.ledger.settle(attempt_id, cost, usage["prompt_tokens"], usage["completion_tokens"])
                if cost > worst:
                    raise CostAboveReservation(f"index {image.index}: actual ${cost:.6f} > reserved ${worst:.6f}; "
                                               f"the worst-case formula or the prices are wrong")
                return {**parsed, "attempts": attempt, "usd": cost}
            if attempt < MAX_TRIES:
                self.sleep(min(2 ** attempt, 60))
        return {"text": None, "error": error, "stop_reason": None, "logit_score": None, "attempts": MAX_TRIES}

    def raw_files(self) -> dict[str, bytes]:
        return {LEDGER: self.ledger.path.read_bytes()}


def make_client():
    import openai

    return openai.OpenAI(max_retries=0, timeout=60.0)


def transient_errors() -> tuple[type[BaseException], ...]:
    import openai

    return (openai.APITimeoutError, openai.APIConnectionError)


def _price(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value < 0:
        raise cli.InputError(f"prices must be finite and >= 0 dollars per million tokens, got {text!r}")
    return value


def _date(text: str) -> str:
    try:
        dt.date.fromisoformat(text)
    except ValueError:
        raise cli.InputError(f"--prices-checked-on must be YYYY-MM-DD, got {text!r}") from None
    return text


def _format_check_arg(text: str) -> int:
    try:
        return int(text)
    except ValueError:
        raise cli.InputError(f"--format-check must be an integer from 1 to 50, got {text!r}") from None


def main(argv: list[str] | None = None) -> int:
    def body() -> None:
        if not os.environ.get(KEY_ENV):
            raise cli.InputError(f"{KEY_ENV} is not set; the API judge needs it")
        p = cli.parser("python -m promptshield.baselines.gpt_judge", "gpt-6-luna API judge with a spend cap.")
        p.add_argument("--dataset", type=Path, required=True)
        p.add_argument("--cache", type=Path, default=Path("data/judges") / MODEL_ID)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--price-input-per-mtok", type=_price, required=True)
        p.add_argument("--price-output-per-mtok", type=_price, required=True)
        p.add_argument("--prices-checked-on", type=_date, required=True)
        p.add_argument("--format-check", type=_format_check_arg, default=None)
        p.add_argument("--split-file", type=Path, default=Path(SPLIT_FILE))
        p.add_argument("--repo", type=Path, default=REPO)
        args = p.parse_args(argv)
        if args.out.exists() and not args.out.is_dir():
            raise cli.InputError(f"--out {args.out} is a file, not a folder")
        prices = {"input_per_mtok": args.price_input_per_mtok, "output_per_mtok": args.price_output_per_mtok,
                  "checked_on": args.prices_checked_on}
        prompt = (args.repo / PROMPT_FILE).read_text(encoding="utf-8")
        rules_raw = (args.repo / RULES_FILE).read_bytes()
        dataset = load_eval_dataset(args.dataset, split_file=args.split_file, repo=args.repo)
        cache = Path(args.cache)
        has_entries = cache.is_dir() and any(ENTRY_RE.match(p.name) for p in cache.iterdir())
        ledger = SpendLedger.open(cache / LEDGER, cache_has_entries=has_entries)
        print(f"spend so far: ${ledger.spent():.6f} of the ${CAP_USD:.2f} cap", file=sys.stderr)
        judge = GptJudge(make_client(), prompt, prices, ledger, hashlib.sha256(rules_raw).hexdigest(), cap=CAP_USD,
                         transient=transient_errors())
        counts = run_judge(judge, dataset, cache, args.out, rules=json.loads(rules_raw),
                           inventory_root=args.repo / INVENTORY_ROOT, format_check=args.format_check)
        print(f"classes: {counts}; spend so far: ${ledger.spent():.6f}")

    return cli.run(body)


if __name__ == "__main__":
    sys.exit(main())
