"""Worker processes for the detectors that use one CPU thread per page. Each worker builds its own tool once."""

from __future__ import annotations

import multiprocessing
import os
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

# Half the cores. On the M3 (4 fast and 4 slow cores), 7 workers were no faster than 4 (DECISIONS, issue #129)
COUNT = max(1, (os.cpu_count() or 1) // 2)
_tool: Callable | None = None


def _start(factory: Callable, args: tuple) -> None:
    global _tool
    os.environ["OMP_THREAD_LIMIT"] = "1"  # Tesseract's thread count; only here, because it would slow torch down too
    _tool = factory(*args)


def _run(job):
    return _tool(job)


class Workers:
    """``factory(*args)`` gives the function that every job goes through. Both must be importable by name (spawn)."""

    def __init__(self, factory: Callable[..., Callable], args: tuple = (), count: int = COUNT):
        self._start, self._count = (factory, args), count
        self._pool: ProcessPoolExecutor | None = None

    def map(self, jobs: Iterable) -> list:
        """The results in order. A job's exception is raised here; after a dead worker or Ctrl-C, all
        workers are stopped, and the next call starts new ones."""
        if self._pool is None:
            self._pool = ProcessPoolExecutor(self._count, mp_context=multiprocessing.get_context("spawn"),
                                             initializer=_start, initargs=self._start)
        try:
            return list(self._pool.map(_run, jobs))
        except (BrokenProcessPool, KeyboardInterrupt):
            self.close()
            raise

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(cancel_futures=True)
            self._pool = None
