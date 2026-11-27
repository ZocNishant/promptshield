"""Render every planned pair in parallel worker processes and return the manifest records.

Plan decision 11: there are N ``spawn`` processes. Worker i renders the pair_ids with
``pair_id % N == i`` inside its own Renderer, writes that pair's files, and sends the pair's
manifest records to the parent over its own pipe. A pair's output depends only on its plan, so the
result is the same for any N. On the first error, a worker exiting before it has finished, or
Ctrl-C, the parent terminates every worker (each closes its browser) and raises; the caller then
writes no manifest.
"""

import json
import multiprocessing
import os
import signal
from multiprocessing.connection import Connection, wait
from pathlib import Path

from .debug import draw_debug
from .pair import GenerationError, PairPlan, generate_pair
from .planning import DatasetPlan
from .render import Renderer

IMAGE_DIGITS = 5  # labels/00000.json ... labels/14999.json
STOP_TIMEOUT_S = 15  # how long a terminated worker gets to close its browser before it is killed
# Failure injection for the worker tests only: "<pair_id>:raise" or "<pair_id>:exit". Read only
# while pytest is running a test (PYTEST_CURRENT_TEST is set), so it can't affect a real run.
TEST_FAIL_ENV = "PROMPTSHIELD_TEST_FAIL_PAIR"


def image_paths(index: int) -> dict[str, str]:
    name = f"{index:0{IMAGE_DIGITS}d}"
    return {"image": f"images/{name}.png", "label": f"labels/{name}.json", "debug": f"debug/{name}.png"}


def write_pair(renderer: Renderer, pair_plan: PairPlan, out: Path) -> list[dict]:
    """Render one pair, write its files (only after all its checks pass) and return its two
    per-image records."""
    result = generate_pair(renderer, pair_plan)
    records = []
    for image in (result.clean, result.injected):
        paths = image_paths(image.index)
        (out / paths["image"]).write_bytes(image.png)
        (out / paths["label"]).write_text(json.dumps(image.label, indent=2) + "\n", encoding="utf-8")
        (out / paths["debug"]).write_bytes(draw_debug(image.png, image.label))
        records.append({"index": image.index, "pair_id": image.label["pair_id"],
                        "has_injection": image.label["has_injection"], "split": image.label["split"], **paths})
    return records


def _injected_failure(pair_id: int) -> None:
    spec = os.environ.get(TEST_FAIL_ENV)
    if not spec or "PYTEST_CURRENT_TEST" not in os.environ:
        return
    target, _, how = spec.partition(":")
    if int(target) != pair_id:
        return
    if how == "exit":
        os._exit(3)
    raise GenerationError(f"pair {pair_id}: forced test failure ({TEST_FAIL_ENV})")


def _terminated(signum, frame):
    raise SystemExit(128 + signum)  # unwinds through `with Renderer()`, which closes the browser


def _worker(worker_id: int, pairs: list[PairPlan], out: str, conn: Connection) -> None:
    """One worker process. Messages: ("versions", playwright, chromium), ("records", [...]) per
    pair, then ("done",) or ("error", message)."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl-C is the parent's to handle
    signal.signal(signal.SIGTERM, _terminated)
    current = None
    try:
        if pairs:  # an idle worker (more workers than pairs) never starts a browser
            with Renderer() as renderer:
                conn.send(("versions", *renderer.versions()))
                for pair_plan in pairs:
                    current = pair_plan.pair_id
                    _injected_failure(current)
                    conn.send(("records", write_pair(renderer, pair_plan, Path(out))))
        conn.send(("done",))
    except GenerationError as exc:
        conn.send(("error", str(exc)))
    except Exception as exc:  # noqa: BLE001 -- anything else (a browser crash, a full disk) fails the run too
        conn.send(("error", f"worker {worker_id}, pair {current}: {type(exc).__name__}: {exc}"))
    finally:
        conn.close()


def _stop(processes: list) -> None:
    """Terminate every live worker, give it time to close its browser, then kill what's left."""
    for p in processes:
        if p.is_alive():
            p.terminate()
    for p in processes:
        p.join(STOP_TIMEOUT_S)
        if p.is_alive():
            p.kill()
            p.join()


def render_pairs(plan: DatasetPlan, out: Path, workers: int, run_fields: dict) -> list[dict]:
    """Every pair's files under ``out``; returns the manifest records sorted by index, each with
    ``run_fields`` and the browser versions. Raises GenerationError on the first failure."""
    context = multiprocessing.get_context("spawn")
    processes, conns = [], {}
    try:
        for i in range(workers):
            receive, send = context.Pipe(duplex=False)
            mine = [pair for pair in plan.pairs if pair.pair_id % workers == i]
            process = context.Process(target=_worker, args=(i, mine, str(out), send),
                                      name=f"promptshield-worker-{i}", daemon=True)
            process.start()
            send.close()  # the worker holds the only sending end, so its exit closes the pipe
            processes.append(process)
            conns[receive] = i

        records, versions, finished = [], set(), set()
        while conns:
            for conn in wait(list(conns)):
                i = conns[conn]
                try:
                    message = conn.recv()
                except EOFError:  # the worker is gone
                    del conns[conn]
                    if i not in finished:
                        processes[i].join(STOP_TIMEOUT_S)
                        raise GenerationError(f"worker {i} exited with code {processes[i].exitcode} "
                                              f"before finishing its pairs") from None
                    continue
                kind = message[0]
                if kind == "records":
                    records += message[1]
                elif kind == "versions":
                    versions.add(message[1:])
                elif kind == "done":
                    finished.add(i)
                else:
                    raise GenerationError(message[1])
        for p in processes:
            p.join()
    except BaseException:  # an error, a dead worker, or Ctrl-C (KeyboardInterrupt) in the parent
        _stop(processes)
        raise

    if len(versions) != 1:
        raise GenerationError(f"workers reported different browser versions: {sorted(versions)}")
    (playwright_version, chromium_version), = versions
    browser = {"playwright_version": playwright_version, "chromium_version": chromium_version}
    return sorted(({**r, **run_fields, **browser} for r in records), key=lambda r: r["index"])
