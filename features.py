from pathlib import Path

import numpy as np

DATASET = Path(__file__).resolve().parent / "data/nasa_6min.npz"
CELLS = ("B0005", "B0006", "B0007", "B0018")
DURATION = 360
MASK_REPEATS = 10
SCENARIOS = (
    ("clean", 0, 25),
    ("random", 30, 25),
    ("block", 30, 25),
    ("block", 30, 35),
)


def load_windows():
    with np.load(DATASET, allow_pickle=False) as data:
        samples = data["samples"]
        offsets = data["offsets"]
        windows = [
            samples[start:stop] for start, stop in zip(offsets, offsets[1:])
        ]
        return windows, data["cells"], data["soh"]


def mask(samples, kind, rate, rng):
    if kind == "clean":
        return samples

    after_trigger = len(samples) - 1
    removed = max(1, int(np.floor(after_trigger * rate / 100 + 0.5)))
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
    # Both block limits must use the same missing samples.
    seed = np.random.SeedSequence(
        [283, index, repeat, DURATION, removed_pct, int(kind == "block")]
    )
    return mask(window, kind, removed_pct, np.random.default_rng(seed))


def largest_gap(window):
    if (
        window.ndim != 2
        or window.shape[1] not in (3, 4)
        or len(window) < 6
        or not np.isfinite(window).all()
    ):
        return None

    time = window[:, 0]
    intervals = np.diff(time)
    start, end = 0.2 * DURATION, 0.8 * DURATION
    if (
        time[0] != 0
        or time[-1] > DURATION
        or time[-1] < end
        or np.any(intervals <= 0)
    ):
        return None

    central_times = time[(time >= start) & (time <= end)]
    if len(central_times) < 3 or np.ptp(central_times) < 0.2 * DURATION:
        return None

    overlaps_center = (time[:-1] < end) & (time[1:] > start)
    return float(np.max(intervals[overlaps_center]))


def feature(window, gap_limit, include_current=False):
    window = np.asarray(window, dtype=float)
    gap = largest_gap(window)
    if gap is None or gap > gap_limit * DURATION / 100:
        return None

    time = window[:, 0]
    grid = np.linspace(0.2 * DURATION, 0.8 * DURATION, 21)
    signals = np.column_stack(
        [np.interp(grid, time, channel) for channel in window[:, 1:].T]
    )
    centered_grid = grid - grid.mean()
    slopes = 1000 * (centered_grid @ signals[:, :2]) / (
        centered_grid @ centered_grid
    )
    if include_current and signals.shape[1] == 3:
        return np.r_[slopes, signals[:, 2].mean()]
    return slopes
