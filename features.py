from pathlib import Path
from typing import NamedTuple

import numpy as np

DATASET = Path(__file__).resolve().parent / "data/nasa_6min.npz"
CELLS = ("B0005", "B0006", "B0007", "B0018")
DURATION = 360
FIT_START_FRACTION, FIT_END_FRACTION = 0.2, 0.8
MIN_WINDOW_SAMPLES = 6
MIN_FIT_SAMPLES = 3
MIN_FIT_SPAN_FRACTION = 0.2
GRID_POINTS = 21
MILLI_PER_UNIT = 1000
PERCENT = 100
START_VOLTAGE_RANGE = (3.85, 3.90)
MIN_CHARGE_CURRENT = 1.0

MASK_REPEATS = 10
MASK_SEED = 283
REMOVED_PERCENT = 30
STRICT_GAP_PERCENT = 25
RELAXED_GAP_PERCENT = 35


class Scenario(NamedTuple):
    kind: str
    removed_pct: int
    gap_limit: int

    @property
    def repeats(self):
        return 1 if self.kind == "clean" else MASK_REPEATS


SCENARIOS = (
    Scenario("clean", 0, STRICT_GAP_PERCENT),
    Scenario("random", REMOVED_PERCENT, STRICT_GAP_PERCENT),
    Scenario("block", REMOVED_PERCENT, STRICT_GAP_PERCENT),
    Scenario("block", REMOVED_PERCENT, RELAXED_GAP_PERCENT),
)


def load_windows(path=DATASET):
    with np.load(path, allow_pickle=False) as data:
        samples = data["samples"]
        offsets = data["offsets"]
        windows = [
            samples[start:stop] for start, stop in zip(offsets, offsets[1:])
        ]
        return windows, data["cells"], data["soh"]


def mask(samples, kind, rate, rng):
    if kind == "clean":
        return samples

    removable = len(samples) - 1
    if removable == 0:
        return samples
    removed = max(1, int(np.floor(removable * rate / PERCENT + 0.5)))
    keep = np.ones(len(samples), dtype=bool)
    if kind == "random":
        missing = rng.choice(
            np.arange(1, len(samples)), removed, replace=False
        )
        keep[missing] = False
    elif kind == "block":
        start = rng.integers(1, len(samples) - removed + 1)
        keep[start:start + removed] = False
    else:
        raise ValueError(f"Unknown missing-data scenario: {kind}")
    return samples[keep]


def apply_scenario(window, index, repeat, scenario):
    kind, removed_pct, _ = scenario
    seed = np.random.SeedSequence(
        [MASK_SEED, index, repeat, DURATION, removed_pct, int(kind == "block")]
    )
    return mask(window, kind, removed_pct, np.random.default_rng(seed))


def largest_gap(window):
    if (
        window.ndim != 2
        or window.shape[1] not in (3, 4)
        or len(window) < MIN_WINDOW_SAMPLES
        or not np.isfinite(window[:, :3]).all()
    ):
        return None

    time = window[:, 0]
    intervals = np.diff(time)
    start, end = FIT_START_FRACTION * DURATION, FIT_END_FRACTION * DURATION
    if (
        time[0] != 0
        or not end <= time[-1] <= DURATION
        or np.any(intervals <= 0)
    ):
        return None

    central_times = time[(time >= start) & (time <= end)]
    if (
        len(central_times) < MIN_FIT_SAMPLES
        or np.ptp(central_times) < MIN_FIT_SPAN_FRACTION * DURATION
    ):
        return None

    overlaps_center = (time[:-1] < end) & (time[1:] > start)
    return float(np.max(intervals[overlaps_center]))


def feature(window, gap_limit):
    window = np.asarray(window, dtype=float)
    gap = largest_gap(window)
    if gap is None or gap > gap_limit * DURATION / PERCENT:
        return None

    time = window[:, 0]
    grid = np.linspace(
        FIT_START_FRACTION * DURATION, FIT_END_FRACTION * DURATION, GRID_POINTS
    )
    signals = np.column_stack(
        [np.interp(grid, time, values) for values in window[:, 1:3].T]
    )
    centered_time = grid - grid.mean()
    return MILLI_PER_UNIT * (centered_time @ signals) / (
        centered_time @ centered_time
    )
