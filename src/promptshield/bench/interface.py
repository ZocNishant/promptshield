from dataclasses import dataclass


@dataclass(frozen=True)
class Item:
    id: str
    screenshot: object
    html: str | None = None
    task: str | None = None


@dataclass(frozen=True)
class Detection:
    score: float
    boxes: tuple | None = None


def check_detection(detection, size):
    raise NotImplementedError


def batch_mismatches(detector, items):
    raise NotImplementedError
