"""Starting worker processes with Ctrl-C deferred (promptshield.procs; issue #21, Codex P2 on PR #27)."""

import signal

import pytest

from promptshield.procs import start_deferring_sigint


class SignalledProcess:
    """start() receives a real SIGINT after the child exists but before its pid is visible."""

    def __init__(self):
        self.pid = None

    def start(self):
        signal.raise_signal(signal.SIGINT)
        self.pid = 42


def test_sigint_during_start_is_raised_after_pid_is_set():
    process = SignalledProcess()
    with pytest.raises(KeyboardInterrupt):
        start_deferring_sigint(process)
    assert process.pid == 42


def test_previous_handler_restored():
    before = signal.getsignal(signal.SIGINT)

    class Quiet:
        pid = None

        def start(self):
            self.pid = 1
    start_deferring_sigint(Quiet())
    assert signal.getsignal(signal.SIGINT) is before


def test_error_in_start_propagates_and_restores_handler():
    before = signal.getsignal(signal.SIGINT)

    class Broken:
        pid = None

        def start(self):
            raise OSError("fork failed")
    with pytest.raises(OSError):
        start_deferring_sigint(Broken())
    assert signal.getsignal(signal.SIGINT) is before
