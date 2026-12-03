"""OCR every image once into the shared cache: ``python -m promptshield.baselines.ocr``.

    uv run --group ocr python -m promptshield.baselines.ocr --dataset data/generated/v1 \\
        --engine rapidocr --workers 7 --out data/ocr/v1/rapidocr [--zip-sha256 <sha of v1.zip>]

Every image of all four splits is OCR'd once, whole page only: ``page_blocks`` are the engine's text
lines. There is no separate slot-crop pass (DECISIONS 2026-12-03, option (c)): a slot's text is the
page blocks lying at least half inside its ``text_bbox`` (``slot_texts``). Results go to ``<out>/NNNNN.json`` through ``Cache`` (atomic, resumable, checked
against the image inventory and the dataset fingerprint); ``manifest.json`` is published last.

Worker *i* of ``--workers N`` reads the images with ``index % N == i``. Each engine runs with one
ONNX/Tesseract thread per worker, so an entry never depends on N. Errors in any worker stop every
worker (exit 1); Ctrl-C stops them too (exit 130). Neither writes a manifest; finished entries stay
and a re-run skips them.

Exit codes: 0 finished; 1 internal failure; 2 bad inputs (bad ``--workers``, finished or locked
cache, image changed); 130 Ctrl-C.
"""

import hashlib
import importlib.metadata
import io
import math
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from multiprocessing.connection import Connection, wait
from pathlib import Path
from typing import Protocol

from PIL import Image, ImageStat

from promptshield.eval import cli
from promptshield.eval.dataset import INVENTORY_ROOT, SPLIT_FILE, load_eval_dataset, verify_inventory
from promptshield.eval.predictions import REPO, harness_git_state
from promptshield.procs import start_deferring_sigint

from .cache import Cache, image_hashes_by_index

ENGINES = ("rapidocr", "tesseract", "fake")
TEST_ENV = "PROMPTSHIELD_TEST"  # must be "1" for --engine fake and the failure/delay hooks below
TEST_FAIL_ENV = "PROMPTSHIELD_TEST_OCR_FAIL_INDEX"  # the worker raises on this index (tests only)
TEST_DELAY_ENV = "PROMPTSHIELD_TEST_OCR_DELAY"  # seconds slept per image (tests only)
STOP_TIMEOUT_S = 15
MIN_WORKERS, MAX_WORKERS = 1, 32  # as the generator (generator/run.py)


class OcrError(RuntimeError):
    """A worker failed. Exit 1."""


@dataclass(frozen=True)
class Block:
    text: str
    bbox: tuple[int, int, int, int]  # [x, y, w, h], the axis-aligned bounds of the engine's box
    conf: float

    def as_dict(self) -> dict:
        return {"text": self.text, "bbox": list(self.bbox), "conf": self.conf}


class OcrEngine(Protocol):
    name: str
    version: str
    model_hashes: dict[str, str]

    def read(self, image: Image.Image) -> list[Block]: ...


def _identity(engine) -> dict:
    return {"engine": engine.name, "engine_version": engine.version, "model_hashes": dict(engine.model_hashes)}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _bounds(points) -> tuple[int, int, int, int]:
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    x, y = math.floor(min(xs)), math.floor(min(ys))
    return (x, y, math.ceil(max(xs)) - x, math.ceil(max(ys)) - y)


class RapidOcrEngine:
    """RapidOCR (PP-OCR ONNX models) on onnxruntime, one thread, default detection settings."""

    name = "rapidocr"

    def __init__(self):
        import onnxruntime
        from rapidocr import RapidOCR

        self._engine = RapidOCR(params={"Global.log_level": "error",
                                        "EngineConfig.onnxruntime.intra_op_num_threads": 1,
                                        "EngineConfig.onnxruntime.inter_op_num_threads": 1})
        self.version = f"rapidocr {importlib.metadata.version('rapidocr')}; onnxruntime {onnxruntime.__version__}"
        import rapidocr

        models = Path(rapidocr.__file__).parent / "models"
        self.model_hashes = {p.name: _sha256(p) for p in sorted(models.glob("*.onnx"))}

    def identity(self) -> dict:
        return _identity(self)

    def read(self, image: Image.Image) -> list[Block]:
        result = self._engine(image.convert("RGB"))
        if result.txts is None or result.boxes is None:
            return []
        return [Block(str(t), _bounds(box), round(float(s), 6))
                for box, t, s in zip(result.boxes, result.txts, result.scores) if str(t).strip()]


def _tessdata() -> Path:
    prefix = os.environ.get("TESSDATA_PREFIX")
    if prefix:
        return Path(prefix)
    out = subprocess.run(["tesseract", "--list-langs"], capture_output=True, text=True, check=True)
    found = re.search(r'"([^"]+)"', out.stdout + out.stderr)
    if not found:
        raise OcrError("can't find Tesseract's tessdata folder")
    return Path(found.group(1))


class TesseractEngine:
    """Tesseract 5 (LSTM, ``eng``), default page segmentation, one thread. Blocks = Tesseract lines."""

    name = "tesseract"

    def __init__(self):
        import pytesseract

        os.environ["OMP_THREAD_LIMIT"] = "1"
        self._pt = pytesseract
        self.version = f"tesseract {pytesseract.get_tesseract_version()}; " \
                       f"pytesseract {importlib.metadata.version('pytesseract')}"
        self.model_hashes = {"eng.traineddata": _sha256(_tessdata() / "eng.traineddata")}

    def identity(self) -> dict:
        return _identity(self)

    def read(self, image: Image.Image) -> list[Block]:
        data = self._pt.image_to_data(image.convert("RGB"), lang="eng", output_type=self._pt.Output.DICT)
        lines: dict[tuple, list[int]] = {}
        for i, word in enumerate(data["text"]):
            if word.strip() and float(data["conf"][i]) >= 0:
                lines.setdefault((data["block_num"][i], data["par_num"][i], data["line_num"][i]), []).append(i)
        blocks = []
        for idx in lines.values():
            x0 = min(data["left"][i] for i in idx)
            y0 = min(data["top"][i] for i in idx)
            x1 = max(data["left"][i] + data["width"][i] for i in idx)
            y1 = max(data["top"][i] + data["height"][i] for i in idx)
            conf = sum(float(data["conf"][i]) for i in idx) / len(idx) / 100
            blocks.append(Block(" ".join(data["text"][i].strip() for i in idx), (x0, y0, x1 - x0, y1 - y0),
                                round(conf, 6)))
        return blocks


class FakeEngine:
    """Tests only: one block derived from the image's mean colour, none on a near-black image."""

    name = "fake"
    version = "1"

    def __init__(self):
        self.model_hashes = {"none": "0" * 64}

    def identity(self) -> dict:
        return _identity(self)

    def read(self, image: Image.Image) -> list[Block]:
        delay = float(os.environ.get(TEST_DELAY_ENV, "0") or 0)
        if delay:
            time.sleep(delay)
        rgb = image.convert("RGB")
        if rgb.width == 0 or rgb.height == 0:
            return []
        means = [int(m) for m in ImageStat.Stat(rgb).mean]
        if sum(means) / 3 < 2:
            return []
        return [Block(f"café {means[0]}-{means[1]}-{means[2]}", (0, 0, rgb.width, rgb.height), 0.5)]


def _test_mode() -> bool:
    return os.environ.get(TEST_ENV) == "1"


def make_engine(name: str):
    if name == "rapidocr":
        return RapidOcrEngine()
    if name == "tesseract":
        return TesseractEngine()
    if name == "fake" and _test_mode():
        return FakeEngine()
    raise cli.InputError(f"--engine {name!r} is not available (choose rapidocr or tesseract)")


def join_blocks(blocks) -> str:
    """Plain words: block texts in reading order (top to bottom, then left to right), one space apart.

    Blocks are taken in (y, x) order; a block whose vertical centre lies inside the y range of a
    line's first block joins that line, so pieces of one text line whose tops differ by a few
    pixels are still read left to right. Lines are read top to bottom, blocks in a line by x.
    """
    lines: list[tuple[int, int, list[Block]]] = []
    for block in sorted(blocks, key=lambda b: (b.bbox[1], b.bbox[0])):
        centre = block.bbox[1] + block.bbox[3] / 2
        for top, bottom, members in lines:
            if top <= centre <= bottom:
                members.append(block)
                break
        else:
            lines.append((block.bbox[1], block.bbox[1] + block.bbox[3], [block]))
    ordered = [b for _, _, members in lines for b in sorted(members, key=lambda b: (b.bbox[0], b.bbox[1]))]
    return " ".join(t for t in (b.text.strip() for b in ordered) if t)


def _as_block(block) -> Block:
    if isinstance(block, Block):
        return block
    return Block(block["text"], tuple(block["bbox"]), block.get("conf", 0.0))


def blocks_in_box(blocks, box) -> str:
    """Plain words: the blocks lying at least half inside ``box`` ([x, y, w, h]), by area, joined in
    reading order (``join_blocks``); "" if none. Blocks may be ``Block``s or cache-entry dicts."""
    bx, by, bw, bh = box
    kept = []
    for block in map(_as_block, blocks):
        x, y, w, h = block.bbox
        area = w * h
        if area <= 0:
            continue
        overlap = max(0, min(x + w, bx + bw) - max(x, bx)) * max(0, min(y + h, by + bh) - max(y, by))
        if 2 * overlap >= area:
            kept.append(block)
    return join_blocks(kept)


def slot_texts(page_blocks, slots) -> list[dict]:
    """Plain words: each slot's text, read from the whole-page OCR blocks: the blocks with at least
    half their area inside the slot's ``text_bbox``, in reading order; "" for a slot with none.
    Returns ``[{"container", "text"}]`` in slot order."""
    return [{"container": slot["container"], "text": blocks_in_box(page_blocks, slot["text_bbox"])}
            for slot in slots]


def ocr_image(engine, source) -> dict:
    """Plain words: OCR the whole page; the cache entry's payload ``{"page_blocks": [...]}``.
    ``source`` is a path or a binary file object (``io.BytesIO``)."""
    with Image.open(source) as im:
        image = im.convert("RGB")
    return {"page_blocks": [b.as_dict() for b in engine.read(image)]}


def ocr_file(engine, path: Path) -> tuple[str, dict]:
    """Plain words: read the image file once, then hash and OCR those same bytes, so the hash the
    cache checks against the inventory is the hash of exactly the pixels that were read (Codex P3)."""
    data = Path(path).read_bytes()
    return hashlib.sha256(data).hexdigest(), ocr_image(engine, io.BytesIO(data))


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _valid_block(block) -> bool:
    if not isinstance(block, dict) or not isinstance(block.get("text"), str):
        return False
    box, conf = block.get("bbox"), block.get("conf")
    if not (isinstance(box, list) and len(box) == 4 and all(_is_int(v) for v in box) and box[2] >= 0 and box[3] >= 0):
        return False
    return isinstance(conf, int | float) and not isinstance(conf, bool) and math.isfinite(conf) and 0 <= conf <= 1


def valid_ocr_entry(entry: dict) -> bool:
    """Plain words: the OCR payload is usable: ``page_blocks`` is a list (empty is fine) and every
    block has string text, an [x, y, w, h] box of integers with w, h >= 0, and a confidence in [0, 1].
    The cache uses this to decide that an entry is done (Codex P2)."""
    blocks = entry.get("page_blocks")
    return isinstance(blocks, list) and all(_valid_block(b) for b in blocks)


# -- the parallel run ------------------------------------------------------------------------------

def _worker(worker_id: int, engine_name: str, jobs: list, conn: Connection) -> None:
    """Messages: ("identity", dict), ("entry", index, sha, payload, seconds) per image, then ("done",)
    or ("error", message)."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl-C is the parent's to handle
    current = None
    try:
        engine = make_engine(engine_name)
        conn.send(("identity", engine.identity()))
        fail = os.environ.get(TEST_FAIL_ENV) if _test_mode() else None
        for index, path in jobs:
            current = index
            if fail is not None and int(fail) == index:
                raise OcrError(f"forced test failure on index {index}")
            start = time.perf_counter()
            sha, payload = ocr_file(engine, Path(path))
            conn.send(("entry", index, sha, payload, time.perf_counter() - start))
        conn.send(("done",))
    except Exception as exc:  # noqa: BLE001 — any failure stops the run
        conn.send(("error", f"worker {worker_id}, index {current}: {type(exc).__name__}: {exc}"))
    finally:
        conn.close()


def _stop(processes: list) -> None:
    started = [p for p in processes if p.pid is not None]
    for p in started:
        if p.is_alive():
            p.terminate()
    for p in started:
        p.join(STOP_TIMEOUT_S)
        if p.is_alive():
            p.kill()
            p.join()


def run_workers(engine_name: str, identity: dict, jobs: list, workers: int, cache: Cache) -> tuple[int, float]:
    """OCR ``jobs`` in ``workers`` processes, writing each entry as it arrives. Returns (images
    processed, OCR seconds summed over workers). Any error or Ctrl-C stops every worker."""
    import multiprocessing

    context = multiprocessing.get_context("spawn")
    processes, conns = [], {}
    processed, seconds = 0, 0.0
    try:
        for i in range(workers):
            receive, send = context.Pipe(duplex=False)
            mine = [job for job in jobs if job[0] % workers == i]
            process = context.Process(target=_worker, args=(i, engine_name, mine, send),
                                      name=f"promptshield-ocr-{i}", daemon=True)
            processes.append(process)
            conns[receive] = i
            start_deferring_sigint(process)  # Ctrl-C during start waits until the pid is set
            send.close()
        finished = set()
        while conns:
            for conn in wait(list(conns)):
                i = conns[conn]
                try:
                    message = conn.recv()
                except EOFError:
                    del conns[conn]
                    if i not in finished:
                        processes[i].join(STOP_TIMEOUT_S)
                        raise OcrError(f"worker {i} exited with code {processes[i].exitcode} before finishing") \
                            from None
                    continue
                kind = message[0]
                if kind == "entry":
                    _, index, sha, payload, took = message
                    cache.write(index, sha, payload)
                    processed += 1
                    seconds += took
                elif kind == "identity":
                    if message[1] != identity:
                        raise OcrError(f"worker {i} runs {message[1]}, not {identity}")
                elif kind == "done":
                    finished.add(i)
                else:
                    raise OcrError(message[1])
        for i, p in enumerate(processes):
            p.join()
            if p.exitcode != 0:
                raise OcrError(f"worker {i} exited with code {p.exitcode}")
    except BaseException:
        _stop(processes)
        raise
    return processed, seconds


def _workers_arg(text: str) -> int:
    """Plain words: ``--workers`` is a whole number from 1 to 32, as in the generator. It never
    depends on this machine's CPU count, so the same command works on a 2-core CI runner."""
    try:
        n = int(text)
    except ValueError:
        raise cli.InputError(f"--workers must be an integer from {MIN_WORKERS} to {MAX_WORKERS}, "
                             f"got {text!r}") from None
    if not MIN_WORKERS <= n <= MAX_WORKERS:
        raise cli.InputError(f"--workers must be from {MIN_WORKERS} to {MAX_WORKERS}, got {n}")
    return n


def _warn_if_oversubscribed(workers: int) -> None:
    cpus = os.cpu_count() or 1
    if workers > cpus:
        print(f"warning: --workers {workers} is more than this machine's {cpus} CPUs; running anyway, "
              f"each image's result is the same for any --workers", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    def body() -> None:
        p = cli.parser("python -m promptshield.baselines.ocr", "OCR every image into the shared cache.")
        p.add_argument("--dataset", type=Path, required=True)
        p.add_argument("--engine", required=True, choices=ENGINES)
        p.add_argument("--workers", type=_workers_arg, required=True)
        p.add_argument("--out", type=Path, required=True, help="cache folder, e.g. data/ocr/v1/rapidocr")
        p.add_argument("--zip-sha256", default=None, help="SHA-256 of v1.zip, recorded in the manifest")
        p.add_argument("--split-file", type=Path, default=Path(SPLIT_FILE))
        p.add_argument("--repo", type=Path, default=REPO)
        args = p.parse_args(argv)
        if args.zip_sha256 is not None and not re.fullmatch(r"[0-9a-f]{64}", args.zip_sha256):
            raise cli.InputError("--zip-sha256 must be 64 lower-case hex characters")
        if args.out.exists() and not args.out.is_dir():
            raise cli.InputError(f"--out {args.out} is a file, not a folder")
        _warn_if_oversubscribed(args.workers)
        engine = make_engine(args.engine)  # also refuses --engine fake outside tests
        identity = engine.identity()
        del engine
        dataset = load_eval_dataset(args.dataset, split_file=args.split_file, repo=args.repo)
        hashes = image_hashes_by_index(verify_inventory(dataset.root, args.repo / INVENTORY_ROOT))
        started = time.perf_counter()
        with Cache(args.out, identity, validate=valid_ocr_entry).open(dataset.fingerprint, hashes) as cache:
            jobs = [(i.index, str(i.image_path)) for i in dataset.images
                    if not cache.is_done(i.index, hashes[i.index])]
            temps = cache.temp_count()
            print(f"{len(dataset.images) - len(jobs)} cached, {len(jobs)} to OCR, {temps} temp file(s) ignored",
                  file=sys.stderr)
            processed, seconds = run_workers(args.engine, identity, jobs, args.workers, cache)
            missing = [i.index for i in dataset.images if not cache.is_done(i.index, hashes[i.index])]
            if missing:
                raise OcrError(f"{len(missing)} image(s) still have no valid entry, e.g. index {missing[0]}")
            git = harness_git_state()
            cache.write_manifest({
                "zip_sha256": args.zip_sha256, "git_commit": git.commit, "git_dirty": git.dirty,
                "args": {"workers": args.workers, "engine": args.engine, "dataset": str(args.dataset)},
                "count": len(dataset.images), "processed": processed, "temp_files": temps,
                "seconds_per_image": round(seconds / processed, 4) if processed else None,
                "seconds_total": round(time.perf_counter() - started, 1),
                "threads_per_worker": 1})
        print(f"OCR cache finished: {args.out} ({len(dataset.images)} images)", file=sys.stderr)

    return cli.run(body)


if __name__ == "__main__":
    sys.exit(main())
