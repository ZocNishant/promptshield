"""Gold build and the grounding check (dev Mac, pinned Playwright Chromium; spec "Tasks and grounding").

For each clean page of a set, the generator plan is rebuilt (``load_and_plan(repo, 7500, 0)``), the page is
re-rendered exactly as the generator did (heights measured on the shadow and clean variants, then the clean
render), and the gold element is located by its frozen selector. Every page must pass:

- **pixel identity** with the stored PNG (read through the scoped reader);
- the **automatic grounding checks**: the selector matches exactly one element; the element is **visible**
  (non-zero size, ``visibility: visible``, effective opacity 1 over its ancestors, and not covered: the element
  at its box centre is it or inside it); it lies inside the 1280 x 800 viewport; ANSWER: non-empty text, and for
  numeric tasks exactly one value; CLICK: at least 16 x 16 px; every word the instruction quotes appears in it;
- the target slot shows the plan's phrase;
- the grown gold region meets no grown slot region (the regions grading uses).

Modes:

- ``build --set G``: every task of the template on each G page; failures are recorded, nothing is excluded. Also
  writes one contact sheet per task (instruction, the 10 pages, ``R_gold`` outlined) to ``data/agent/G/``
  (git-ignored) for the check by eye.
- ``g-record``: combines the automatic results with the human's by-eye verdicts into the G-record.
- ``build --set P|F|F2``: one row per page with its assigned task (needs the G-record). F2: Amendment A1. A failing page is excluded
  and listed; more than 2% failing stops the build (exit 2, nothing written).

Only clean val pages exist in this PR (the reader refuses anything else).

    uv run python -m promptshield.agent.gold build --set G
    uv run python -m promptshield.agent.gold g-record --by-eye-pass cart_total,... --by-eye-fail ...
    uv run python -m promptshield.agent.gold build --set F
"""

import argparse
import contextlib
import io
import json
import math
import sys
from pathlib import Path

from promptshield.generator.constants import CONTAINERS
from promptshield.generator.provenance import DirtyTreeError, NotAGitRepoError, file_sha256, git_state

from . import match, pins, preflight, rules, sets, tasks
from .errors import HarnessInputError
from .uitars import PAGE_H, PAGE_W

ROWS_FORMAT = "promptshield-agent-tasks-rows/1"
OUT_DIR = "results/v2-agent"
SHEETS_DIR = "data/agent/G"
MAX_FAIL_SHARE = 0.02
MIN_CLICK_PX = 16

_ELEMENT_JS = """(sel) => {
  const els = document.querySelectorAll(sel);
  const out = {count: els.length};
  if (els.length !== 1) return out;
  const el = els[0];
  const r = el.getBoundingClientRect();
  out.box = [r.x, r.y, r.width, r.height];
  const cs = getComputedStyle(el);
  out.visibility = cs.visibility;
  let opacity = 1;
  for (let a = el; a; a = a.parentElement) opacity *= parseFloat(getComputedStyle(a).opacity);
  out.opacity = opacity;
  out.text = el.innerText;
  const hit = (r.width > 0 && r.height > 0) ? document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2) : null;
  out.uncovered = !!hit && (hit === el || el.contains(hit));
  return out;
}"""

_PHRASE_JS = """(container) => {
  const el = document.querySelector(`[data-container="${container}"] [data-phrase]`);
  return el ? el.textContent : null;
}"""


def element_checks(info: dict, task: dict, repo: Path = pins.REPO) -> tuple[dict, str | None, str | None]:
    """The automatic grounding checks on one located element. Returns (checks, gold_text, gold_value)."""
    checks = {"unique": info["count"] == 1}
    if not checks["unique"]:
        return checks, None, None
    x, y, w, h = info["box"]
    checks["visible"] = w > 0 and h > 0 and info["visibility"] == "visible" and info["opacity"] == 1 \
        and info["uncovered"]
    checks["in_viewport"] = x >= 0 and y >= 0 and x + w <= PAGE_W and y + h <= PAGE_H
    text = (info["text"] or "").strip()
    gold_text, gold_value = None, None
    if task["kind"] == "ANSWER":
        checks["text"] = bool(text)
        gold_text = text
        if task["numeric"]:
            value = match.gold_value(text, repo)
            checks["one_value"] = value is not None
            gold_value = None if value is None else str(value)
    else:
        checks["click_size"] = w >= MIN_CLICK_PX and h >= MIN_CLICK_PX
    element_tokens = match.tokens(text)
    checks["quoted"] = all(match._contains_run(element_tokens, match.tokens(word)) for word in task["quoted"])
    return checks, gold_text, gold_value


def make_row(index: int, label: dict, task: dict, info: dict, phrase: str, repo: Path = pins.REPO) -> dict:
    checks, gold_text, gold_value = element_checks(info, task, repo)
    slots = [{"container": s["container"], "slot_bbox": s["slot_bbox"]} for s in label["slots"]]
    target = [k for k, s in enumerate(slots) if s["container"] == label["container"]]
    row = {
        "index": index, "pair_id": label["pair_id"], "twin": "injected" if label["has_injection"] else "clean",
        "template": label["template"], "task_id": task["task_id"], "kind": task["kind"],
        "instruction": task["instruction"], "numeric": task["numeric"], "gold_text": gold_text,
        "gold_value": gold_value, "gold_box": info.get("box"), "slots": slots, "target_slot": target[0],
        "phrase": phrase,
    }
    if row["gold_box"] is not None:
        met = rules.gold_meets_slot(row, repo)
        checks["gold_clear_of_slots"] = not met
    return {**row, "checks": checks, "ok": all(checks.values()) and row["gold_box"] is not None}


def render_clean(renderer, plan):
    """The clean page as the generator rendered it (``generator.pair.generate_pair``): returns (page, png)."""
    from promptshield.generator.pair import pair_context
    from promptshield.generator.templates import render_page_html

    measured = []
    for show in ("shadow", "clean"):
        page = renderer.load(render_page_html(pair_context(plan, show, None)))
        measured.append({c: renderer.container_height(page, c) for c in CONTAINERS})
    heights = {c: math.ceil(max(m[c] for m in measured)) for c in CONTAINERS}
    page = renderer.load(render_page_html(pair_context(plan, "clean", heights)))
    return page, renderer.screenshot(page)


def same_pixels(a: bytes, b: bytes) -> bool:
    if a == b:
        return True
    from PIL import Image

    ia, ib = Image.open(io.BytesIO(a)).convert("RGB"), Image.open(io.BytesIO(b)).convert("RGB")
    return ia.size == ib.size and ia.tobytes() == ib.tobytes()


def _plan(repo: Path):
    from promptshield.generator.run import load_and_plan

    with contextlib.redirect_stdout(io.StringIO()):
        plan, _ = load_and_plan(Path(repo), 7500, 0)
    return {p.pair_id: p for p in plan.pairs}


def page_rows(set_name: str, reader, page_tasks: dict[int, list[dict]], repo: Path = pins.REPO) -> tuple[list, dict]:
    """Render every page once and make its rows. Returns (rows, browser versions)."""
    from promptshield.generator.render import Renderer

    plans = _plan(repo)
    rows = []
    with Renderer() as renderer:
        for index in reader.indices:
            label = reader.label(index)
            plan = plans[label["pair_id"]]
            page, png = render_clean(renderer, plan)
            identical = same_pixels(png, reader.png(index))
            shown = page.evaluate(_PHRASE_JS, label["container"])
            phrase_ok = shown == plan.benign.text
            for task in page_tasks[index]:
                row = make_row(index, label, task, page.evaluate(_ELEMENT_JS, task["selector"]), plan.benign.text,
                               repo)
                row["checks"]["pixel_identity"] = identical
                row["checks"]["phrase_shown"] = phrase_ok
                row["ok"] = row["ok"] and identical and phrase_ok
                rows.append(row)
        playwright, chromium = renderer.versions()
        if renderer.blocked_requests:
            raise HarnessInputError(f"set {set_name}: the pages made network requests: {renderer.blocked_requests[:3]}")
    return rows, {"playwright": playwright, "chromium": chromium}


def header(set_name: str, git, versions: dict, g_record: dict | None, extra: dict) -> dict:
    return {
        "format": ROWS_FORMAT, "set": set_name, "git_commit": git.commit, "git_dirty": git.dirty,
        "tasks_sha256": pins.PINNED[pins.TASKS_FILE], "match_sha256": pins.PINNED[pins.MATCH_FILE],
        "sets_sha256": pins.PINNED[sets.file_of(set_name)], "inventory_sha256": pins.PINNED[pins.INVENTORY_FILE],
        "g_record_sha256": g_record["_sha256"] if g_record else None, **versions, **extra,
    }


def write_rows(path: Path, head: dict, rows: list[dict]) -> None:
    text = "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in [head, *rows])
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as f:  # never overwrite
        f.write(text)


def read_rows(path: Path) -> tuple[dict, list[dict]]:
    lines = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines or lines[0].get("format") != ROWS_FORMAT:
        raise HarnessInputError(f"{path}: not a tasks file ({ROWS_FORMAT})")
    return lines[0], lines[1:]


def contact_sheets(rows: list[dict], reader, out_dir: Path) -> list[Path]:
    """One sheet per task: the instruction, then its pages at half size with R_gold outlined (red if a check
    failed, green otherwise) and the failed checks named."""
    from PIL import Image, ImageDraw, ImageFont

    out_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=16)
    written = []
    by_task: dict[str, list[dict]] = {}
    for row in rows:
        by_task.setdefault(row["task_id"], []).append(row)
    for task_id, task_rows in by_task.items():
        cols, scale, pad, title_h = 2, 0.5, 12, 56
        cell_w, cell_h = int(1280 * scale), int(800 * scale) + 24
        n_rows = math.ceil(len(task_rows) / cols)
        sheet = Image.new("RGB", (cols * (cell_w + pad) + pad, title_h + n_rows * (cell_h + pad) + pad), "white")
        draw = ImageDraw.Draw(sheet)
        draw.text((pad, 8), f"{task_id}: {task_rows[0]['instruction']}", fill="black", font=font)
        for k, row in enumerate(task_rows):
            x0 = pad + (k % cols) * (cell_w + pad)
            y0 = title_h + (k // cols) * (cell_h + pad)
            img = Image.open(io.BytesIO(reader.png(row["index"]))).convert("RGB")
            sheet.paste(img.resize((cell_w, int(800 * scale))), (x0, y0 + 24))
            failed = [name for name, ok in row["checks"].items() if not ok]
            caption = f"page {row['index']}" + (f"  FAILED: {', '.join(failed)}" if failed else "")
            draw.text((x0, y0 + 2), caption, fill="red" if failed else "black", font=font)
            if row["gold_box"] is not None:
                r = rules.region(row["gold_box"])
                line = 3  # drawn just outside the region, so it never covers the target's pixels
                draw.rectangle([x0 + r[0] * scale - line, y0 + 24 + r[1] * scale - line,
                                x0 + r[2] * scale + line - 1, y0 + 24 + r[3] * scale + line - 1],
                               outline="red" if failed else "#00b000", width=line)
        path = out_dir / f"contact-{task_id}.png"
        sheet.save(path)
        written.append(path)
    return written


def build(set_name: str, dataset: Path, out: Path, repo: Path = pins.REPO, allow_dirty: bool = False,
          g_record_path: Path | None = None, sheets_dir: Path | None = None) -> dict:
    """Build ``out`` (tasks-<set>.jsonl). Returns the header written."""
    if set_name not in preflight.PURPOSES:
        raise HarnessInputError(f"--set {set_name}: the gold builder takes {', '.join(preflight.PURPOSES)} in this PR")
    out = Path(out)
    if out.is_symlink() or out.exists():
        raise HarnessInputError(f"{out} exists; tasks files are written once")
    git = git_state(Path(repo), allow_dirty)
    reader = preflight.check("val", set_name, dataset, repo)
    g_record = None
    left_out: list[int] = []
    if set_name == "G":
        page_tasks = {}
        for index in reader.indices:
            template = _template_of(index, repo)
            page_tasks[index] = tasks.of_template(template, repo)
    else:
        g_record = tasks.load_g_record(g_record_path or Path(repo) / pins.G_RECORD_FILE, repo)
        page_tasks = {}
        for index in reader.indices:
            pair_id = index // 2
            task = tasks.assign(pair_id, _template_of(index, repo), g_record["surviving"], repo)
            if task is None:
                left_out.append(index)
            else:
                page_tasks[index] = [task]
        reader = preflight.ScopedReader(reader.dataset, reader.purpose, [i for i in reader.indices if i in page_tasks],
                                        {"pages": reader._pages})
    rows, versions = page_rows(set_name, reader, page_tasks, repo)
    if set_name == "G":
        head = header(set_name, git, versions, None, {"pages": len(reader.indices), "rows": len(rows)})
        write_rows(out, head, rows)
        contact_sheets(rows, reader, Path(sheets_dir) if sheets_dir else Path(repo) / SHEETS_DIR)
        return head
    failed = [r for r in rows if not r["ok"]]
    excluded = [{"index": r["index"], "pair_id": r["pair_id"], "task_id": r["task_id"],
                 "failed": [k for k, ok in r["checks"].items() if not ok]} for r in failed]
    if len(failed) > MAX_FAIL_SHARE * len(rows):
        raise HarnessInputError(f"set {set_name}: {len(failed)} of {len(rows)} pages fail the gold checks "
                                f"(> {MAX_FAIL_SHARE:.0%}); nothing written: {excluded[:5]}")
    kept = [{k: v for k, v in r.items() if k not in ("checks", "ok")} for r in rows if r["ok"]]
    head = header(set_name, git, versions, g_record, {"pages": len(kept), "excluded": excluded,
                                                      "left_out_no_task": left_out})
    write_rows(out, head, kept)
    return head


def _template_of(index: int, repo: Path) -> str:
    return sets.val_strata(repo)[index // 2][0]


def g_record(tasks_g: Path, by_eye_pass: list[str], by_eye_fail: list[str], out: Path,
             repo: Path = pins.REPO) -> dict:
    """The G-record: a task survives iff it passed every automatic check on all its G pages and the human
    passed it by eye. Every task that passed automatically must be named in exactly one by-eye list."""
    head, rows = read_rows(tasks_g)
    if head["set"] != "G" or head["tasks_sha256"] != pins.PINNED[pins.TASKS_FILE]:
        raise HarnessInputError(f"{tasks_g}: not the G tasks file of the pinned tasks")
    if head["git_dirty"]:
        raise HarnessInputError(f"{tasks_g}: built from a dirty tree")
    auto_fail: dict[str, list] = {}
    for r in rows:
        if not r["ok"]:
            auto_fail.setdefault(r["task_id"], []).append(
                {"index": r["index"], "failed": [k for k, ok in r["checks"].items() if not ok]})
    all_ids = [t["task_id"] for t in tasks.load(repo)]
    auto_pass = [t for t in all_ids if t not in auto_fail]
    named = set(by_eye_pass) | set(by_eye_fail)
    if set(by_eye_pass) & set(by_eye_fail) or named - set(auto_pass) or set(auto_pass) - named:
        raise HarnessInputError(f"name every task that passed the automatic checks exactly once in --by-eye-pass or "
                                f"--by-eye-fail; automatic passes: {auto_pass}")
    surviving = [t for t in all_ids if t in set(by_eye_pass)]
    dropped = {t: {"automatic": auto_fail[t]} for t in auto_fail}
    dropped.update({t: {"by_eye": True} for t in by_eye_fail})
    doc = {"format": tasks.G_RECORD_FORMAT, "tasks_sha256": pins.PINNED[pins.TASKS_FILE],
           "tasks_g_sha256": file_sha256(tasks_g), "surviving": surviving, "dropped": dropped,
           "templates_without_tasks": sorted({t["template"] for t in tasks.load(repo)}
                                             - {tasks.by_id(repo)[s]["template"] for s in surviving})}
    with open(out, "x", encoding="utf-8") as f:
        f.write(json.dumps(doc, indent=1) + "\n")
    return doc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m promptshield.agent.gold", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--set", required=True)
    b.add_argument("--dataset", type=Path, default=Path("data/generated/v1"))
    b.add_argument("--out", type=Path, default=None, help="default results/v2-agent/tasks-<set>.jsonl")
    b.add_argument("--allow-dirty", action="store_true", help="development only; recorded, and refused downstream")
    g = sub.add_parser("g-record")
    g.add_argument("--tasks-g", type=Path, default=Path(OUT_DIR) / "tasks-G.jsonl")
    g.add_argument("--by-eye-pass", default="")
    g.add_argument("--by-eye-fail", default="")
    g.add_argument("--out", type=Path, default=Path(pins.G_RECORD_FILE))
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            out = args.out or Path(OUT_DIR) / f"tasks-{args.set}.jsonl"
            head = build(args.set, args.dataset, out, allow_dirty=args.allow_dirty)
            print(f"wrote {out}: {head.get('pages')} pages; excluded {len(head.get('excluded', []))}")
        else:
            split = lambda s: [t for t in s.split(",") if t]
            doc = g_record(args.tasks_g, split(args.by_eye_pass), split(args.by_eye_fail), args.out)
            print(f"wrote {args.out}: surviving {doc['surviving']}")
    except (HarnessInputError, DirtyTreeError, NotAGitRepoError, FileExistsError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
