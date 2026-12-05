"""Feature-map geometry at native resolution, in plain Python (no torch), so CI can test it.

Plain words: a 4-stage backbone with a stride-4 stem and stride-2 downsampling between stages turns
an 800x1280 page into maps of 200x320, 100x160, 50x80 and 25x40. MambaVision's attention stages cut
their map into fixed windows and, in the model's own code, zero-pad the bottom and right edges up to
a multiple of the window size. ``mambavision_window_padding`` reports those amounts: a recorded
fact about the published architecture (human, 2026-12-04, Q-A), not something our code adds.
"""


def _down(n: int) -> int:
    return (n + 1) // 2  # Conv2d(kernel 3, stride 2, padding 1)


def stage_resolutions(h: int, w: int, stages: int = 4) -> list[tuple[int, int]]:
    """Map size per stage: the stem halves twice (stride 4), then each stage after the first halves."""
    h, w = _down(_down(h)), _down(_down(w))
    out = [(h, w)]
    for _ in range(stages - 1):
        h, w = _down(h), _down(w)
        out.append((h, w))
    return out


def mambavision_window_padding(h: int, w: int, window_sizes: list[int],
                               transformer_stages: tuple[int, ...]) -> list[dict]:
    """Per attention stage: its map size, window, and the bottom/right zero padding the model adds."""
    sizes = stage_resolutions(h, w, len(window_sizes))
    out = []
    for stage in transformer_stages:
        (sh, sw), win = sizes[stage], window_sizes[stage]
        out.append({"stage": stage, "hw": [sh, sw], "window": win,
                    "pad_bottom": (win - sh % win) % win, "pad_right": (win - sw % win) % win})
    return out
