"""Starting worker processes so that Ctrl-C can never orphan one (issue #21; Codex P2 on PR #27).

On POSIX, ``Process.start()`` creates the child before it sets ``process.pid``. A Ctrl-C that lands
in between raises KeyboardInterrupt inside ``start()``; the cleanup code then sees ``pid is None``,
skips that process and leaves it running. ``start_deferring_sigint`` holds any SIGINT that arrives
during ``start()`` and raises KeyboardInterrupt only once ``start()`` has returned, when the pid is
set and the cleanup code can terminate the child. Used by the generator and the OCR worker pools.
"""

import signal
import threading


def start_deferring_sigint(process) -> None:
    """Plain words: start ``process``; a Ctrl-C during the start is acted on just after it.

    Outside the main thread (where Python can't install signal handlers) this is a plain start().
    An error from start() itself propagates as usual, and the previous SIGINT handler is always
    restored.
    """
    if threading.current_thread() is not threading.main_thread():
        process.start()
        return
    received: list[int] = []
    previous = signal.signal(signal.SIGINT, lambda signum, frame: received.append(signum))
    try:
        process.start()
    finally:
        signal.signal(signal.SIGINT, previous)
    if received:
        raise KeyboardInterrupt
