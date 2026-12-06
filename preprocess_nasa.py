"""Pair NASA charge windows with discharge capacity labels."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from features import (
    CELLS, DATASET, DURATION, MIN_CHARGE_CURRENT, MIN_WINDOW_SAMPLES,
    PERCENT, START_VOLTAGE_RANGE, STRICT_GAP_PERCENT, largest_gap,
)

DISCHARGE_CUTOFF_V = 2.75
DISCHARGE_LOAD_A = -1.0
AMBIENT_TEMPERATURE_C = 24
REFERENCE_DISCHARGES = 5
END_TOLERANCE_S = 25
SECONDS_PER_HOUR = 3600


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
    loaded = np.flatnonzero(i < DISCHARGE_LOAD_A)
    if not len(loaded):
        return None
    first = loaded[0]
    stop_candidates = loaded[
        (v[loaded] <= DISCHARGE_CUTOFF_V) & (loaded > first)
    ]
    if not len(stop_candidates) or v[first] <= DISCHARGE_CUTOFF_V:
        return None
    end = stop_candidates[0]
    stop = end + 1
    if (
        np.any(i[first:stop] >= DISCHARGE_LOAD_A)
        or v[end - 1] <= DISCHARGE_CUTOFF_V
    ):
        return None
    fraction = (v[end - 1] - DISCHARGE_CUTOFF_V) / (v[end - 1] - v[end])
    end_t = t[end - 1] + fraction * (t[end] - t[end - 1])
    end_i = i[end - 1] + fraction * (i[end] - i[end - 1])
    q = (
        np.trapezoid(-np.r_[i[first:end], end_i], np.r_[t[first:end], end_t])
        / SECONDS_PER_HOUR
    )
    return float(q) if q > 0 else None


def charger_window(trace):
    if trace is None:
        return None
    time, voltage, current, _ = trace.T
    low_voltage, high_voltage = START_VOLTAGE_RANGE
    starts = np.flatnonzero(
        (voltage >= low_voltage) & (current > MIN_CHARGE_CURRENT)
    )
    if not len(starts) or voltage[starts[0]] > high_voltage:
        return None

    start = starts[0]
    elapsed = time[start:] - time[start]
    window = trace[start:][elapsed <= DURATION].copy()
    window[:, 0] -= time[start]
    if (
        len(window) < MIN_WINDOW_SAMPLES
        or window[-1, 0] < DURATION - END_TOLERANCE_S
        or np.any(window[:, 2] <= MIN_CHARGE_CURRENT)
    ):
        return None
    window = window[:, [0, 1, 3, 2]]
    gap = largest_gap(window)
    if gap is None or gap > STRICT_GAP_PERCENT * DURATION / PERCENT:
        return None
    return window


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
                if cycle["ambient_temperature"] != AMBIENT_TEMPERATURE_C:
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

        if len(capacities) < REFERENCE_DISCHARGES:
            raise ValueError(f"Insufficient capacity records for {cell}")
        initial_capacity = float(np.median(capacities[:REFERENCE_DISCHARGES]))
        for charge_index, discharge_index, capacity, charge in pairs:
            window = charger_window(charge)
            if window is not None:
                soh = PERCENT * capacity / initial_capacity
                yield Cycle(cell, charge_index, discharge_index, soh, window)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source",
        type=Path,
        help="folder with B0005, B0006, B0007, B0018 MAT files",
    )
    parser.add_argument(
        "--output", type=Path, default=DATASET
    )
    args = parser.parse_args()
    cycles = list(load_cycles(args.source))
    if not cycles:
        parser.error("No six-minute windows passed the eligibility checks")
    windows = [cycle.samples for cycle in cycles]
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
