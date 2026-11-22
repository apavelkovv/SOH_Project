"""Pair NASA charge windows with discharge capacity labels."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from features import CELLS, DURATION

REQUIRED_DURATIONS = (180, DURATION, 720)
CUTOFF = 2.75


@dataclass
class Cycle:
    cell: str
    charge: int
    discharge: int
    soh: float
    samples: np.ndarray


def trace(data):
    a = np.column_stack(
        [
            np.asarray(data[k], dtype=float).reshape(-1)
            for k in (
                "Time",
                "Voltage_measured",
                "Current_measured",
                "Temperature_measured",
            )
        ]
    )
    if len(a) < 2 or not np.isfinite(a).all() or np.any(np.diff(a[:, 0]) <= 0):
        return None
    return a


def capacity_ah(a):
    if a is None:
        return None
    t, v, i, _ = a.T
    loaded = np.flatnonzero(i < -1.0)
    if not len(loaded):
        return None
    first = loaded[0]
    stop_candidates = loaded[(v[loaded] <= CUTOFF) & (loaded > first)]
    if not len(stop_candidates) or v[first] <= CUTOFF:
        return None
    end = stop_candidates[0]
    stop = end + 1
    if np.any(i[first:stop] >= -1.0) or v[end - 1] <= CUTOFF:
        return None
    fraction = (v[end - 1] - CUTOFF) / (v[end - 1] - v[end])
    end_t = t[end - 1] + fraction * (t[end] - t[end - 1])
    end_i = i[end - 1] + fraction * (i[end] - i[end - 1])
    q = (
        np.trapezoid(-np.r_[i[first:end], end_i], np.r_[t[first:end], end_t])
        / 3600
    )
    return float(q) if q > 0 else None


def charger_window(a, duration):
    if a is None:
        return None
    trigger = np.flatnonzero((a[:, 1] >= 3.85) & (a[:, 2] > 1))
    if not len(trigger) or a[trigger[0], 1] > 3.90:
        return None
    start = trigger[0]
    sliced = a[start:].copy()
    sliced[:, 0] -= sliced[0, 0]
    sliced = sliced[sliced[:, 0] <= duration]
    if (
        len(sliced) < 6
        or sliced[-1, 0] < duration - 25
        or not np.all(sliced[:, 2] > 1)
    ):
        return None
    return sliced


def valid_charge_window(window, duration):
    if (
        window.ndim != 2
        or window.shape[1] != 4
        or len(window) < 6
        or not np.isfinite(window).all()
    ):
        return False
    time = window[:, 0]
    start, end = 0.2 * duration, 0.8 * duration
    intervals = np.diff(time)
    if (
        time[0] != 0
        or time[-1] > duration
        or time[-1] < end
        or np.any(intervals <= 0)
        or np.any(window[:, 2] <= 1)
    ):
        return False
    overlaps_center = (time[:-1] < end) & (time[1:] > start)
    return bool(np.all(intervals[overlaps_center] <= 0.25 * duration))


def load_cycles(directory: Path, cells=CELLS):
    for cell in cells:
        record = loadmat(
            directory / f"{cell}.mat", simplify_cells=True
        )[cell]
        pending_charge = None
        capacities = []
        pairs = []
        for index, cycle in enumerate(record["cycle"], 1):
            if cycle["type"] == "charge":
                pending_charge = (index, trace(cycle["data"]))
            elif cycle["type"] == "discharge":
                if cycle["ambient_temperature"] != 24:
                    raise ValueError(
                        f"Unexpected ambient temperature for {cell}"
                    )
                capacity = capacity_ah(trace(cycle["data"]))
                if capacity is not None:
                    capacities.append(capacity)
                    if pending_charge is not None:
                        charge_index, charge = pending_charge
                        pairs.append((charge_index, index, capacity, charge))
                pending_charge = None

        if len(capacities) < 5:
            raise ValueError(f"Insufficient capacity records for {cell}")
        initial_capacity = float(np.median(capacities[:5]))
        for charge_index, discharge_index, capacity, charge in pairs:
            window = charger_window(charge, max(REQUIRED_DURATIONS))
            if window is None:
                continue

            for duration in REQUIRED_DURATIONS:
                prefix = window[window[:, 0] <= duration]
                if len(prefix) < 6 or prefix[-1, 0] < duration - 25:
                    break
                if not valid_charge_window(prefix, duration):
                    break
            else:
                soh = 100 * capacity / initial_capacity
                yield Cycle(cell, charge_index, discharge_index, soh, window)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source",
        type=Path,
        help="folder with B0005, B0006, B0007, B0018 MAT files",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/nasa_6min.npz")
    )
    args = parser.parse_args()
    cycles = list(load_cycles(args.source))
    windows = [
        cycle.samples[cycle.samples[:, 0] <= DURATION][:, [0, 1, 3, 2]]
        for cycle in cycles
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        samples=np.concatenate(windows),
        offsets=np.r_[0, np.cumsum([len(w) for w in windows])],
        cells=np.array([r.cell for r in cycles]),
        soh=np.array([r.soh for r in cycles]),
        charge_cycle=np.array([r.charge for r in cycles]),
        discharge_cycle=np.array([r.discharge for r in cycles]),
    )
    print(f"{len(cycles)} windows -> {args.output}")


if __name__ == "__main__":
    main()
