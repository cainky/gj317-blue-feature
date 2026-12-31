"""Recompute the DRS 3.6.0 mapping metrics from local pipeline products.

Needs the archived E2DS frames and the S2D frames produced by the ESO 3.6.0
recipes (see reports/gj317_drs36_mapping_validation.md). Compares against the
committed CSV and exits non-zero on any mismatch; it does not overwrite it.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.ndimage import median_filter

DATA = Path("data/raw/harps_raw/extracted")
COMMITTED = Path("reports/gj317_drs36_mapping_validation.csv")
FEATURE = slice(1278, 1298)


def image(name: str) -> np.ndarray:
    with fits.open(DATA / name, memmap=False) as hdul:
        return next(np.asarray(h.data, dtype=float) for h in hdul if h.data is not None and h.data.ndim == 2)


def flatten(row: np.ndarray) -> np.ndarray:
    return row / median_filter(row, size=101, mode="nearest")


def corr(a: np.ndarray, b: np.ndarray) -> float:
    good = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[good], b[good])[0, 1])


def over_sideband(row: np.ndarray) -> tuple[float, float]:
    side = np.median(np.r_[row[1260:1275], row[1300:1315]])
    return float(row[1287] / side), float(np.max(row[1280:1295]) / side)


def compute() -> list[float]:
    """Values in the same order as the rows of the committed CSV."""
    control_old = image("HARPS.2018-04-10T03_47_37.538_e2ds_A.fits")
    control_new = image("HD106290_DRS36_S2D_A.fits")
    values: list[float] = []
    for order in (30, 44):
        old = flatten(control_old[order])
        values += [
            corr(old, flatten(control_new[order - 1])),
            corr(old, flatten(control_new[order])),
            float(np.median(control_old[order])),
            float(np.median(control_new[order - 1])),
        ]

    event_old = image("HARPS.2018-04-10T03_25_08.275_e2ds_A.fits")[30]
    variants = [
        image(f"GJ317_DRS36_S2D_{suffix}.fits")[29]
        for suffix in ("A", "A_LACOSMIC", "SKYSUB_A", "SKYSUB_A_LACOSMIC")
    ]
    for row in (event_old, *variants):
        values += over_sideband(row)
    reference = flatten(event_old)[FEATURE] - 1.0
    values += [corr(reference, flatten(row)[FEATURE] - 1.0) for row in variants]
    return values


def main() -> None:
    with COMMITTED.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    values = compute()
    if len(values) != len(rows):
        raise SystemExit(f"computed {len(values)} values for {len(rows)} committed rows")
    failures = 0
    for row, value in zip(rows, values):
        ok = abs(value - float(row["value"])) <= 1e-6 * max(1.0, abs(value))
        failures += not ok
        print(f"{'MATCH' if ok else 'DIFF '} {row['metric']}: {value:.6f} committed {float(row['value']):.6f}")
    raise SystemExit(f"{failures} mismatches" if failures else 0)


if __name__ == "__main__":
    main()
