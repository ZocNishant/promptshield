"""Spike tests run as on the Mac: no boot id. Hand-written session folders record ``"boot_id": None``;
on Linux (CI, Colab) ``/proc`` has a real one, so without this every same-VM check would refuse
(the CI failure on 3c6b5a8). Tests of another VM patch ``session.boot_id`` themselves."""

import pytest

from promptshield.spike import session


@pytest.fixture(autouse=True)
def _no_boot_id(monkeypatch):
    monkeypatch.setattr(session, "boot_id", lambda path=None: None)
