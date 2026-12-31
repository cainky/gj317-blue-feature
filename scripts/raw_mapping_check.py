"""Two facts the note relies on: where raw columns map, and how much charge extraction drops.

Run after fetch_paper_inputs.py and raw_hit_check.py, which download the inputs.
"""

from __future__ import annotations

import tarfile
from pathlib import Path

import numpy as np
from astropy.io import fits
from raw_hit_check import raw_frame, raw_id
from scipy.ndimage import median_filter

TARS = Path("data/raw/harps_raw")
CASES = (
    ("GJ 317", "2018-04-10T03:25:08.275", "ADP_2018-04-11T01_01_47_532.tar"),
    ("HD 106290", "2018-04-10T03:47:37.538", "ADP_2018-04-11T01_01_47_528.tar"),
)
ORDER = 30
RED_ORDER = 55
FEATURE_PIXEL = 1287


def extracted_orders(tar_name: str) -> np.ndarray:
    with tarfile.open(TARS / tar_name) as archive:
        member = next(m for m in archive.getmembers() if m.name.endswith("_e2ds_A.fits"))
        with fits.open(archive.extractfile(member), memmap=False) as hdul:
            return np.asarray(hdul[0].data, dtype=float).copy()


def flat(values: np.ndarray) -> np.ndarray:
    out = values - median_filter(values, size=101, mode="nearest")
    limit = 5 * 1.4826 * np.median(np.abs(out))
    return np.clip(out, -limit, limit)


def best_mapping(raw: np.ndarray, order: np.ndarray, rows: range = range(1260, 1300, 2)) -> tuple[float, int, int]:
    """(correlation, direction, shift) of the raw column sum that best matches the order."""
    target = flat(order[200:3900])
    best = (-1.0, 0, 0)
    for y in rows:
        column = raw[:, y - 3:y + 4].sum(axis=1)
        for direction in (1, -1):
            series = flat(column[::direction])
            for shift in range(-199, 197):
                r = float(np.corrcoef(series[200 + shift:3900 + shift], target)[0, 1])
                best = max(best, (r, direction, shift))
    return best


def main() -> None:
    for name, date, tar_name in CASES:
        raw = raw_frame(raw_id(date))
        order = extracted_orders(tar_name)[ORDER]
        r, direction, shift = best_mapping(raw, order)
        print(f"{name}: best mapping direction {direction:+d}, shift {shift} (r={r:.2f}); "
              f"-1 and 0 mean raw column = 4095 - extracted pixel")
        if name == "GJ 317":
            rows = slice(1271, 1280)
            level = np.median(np.c_[raw[:, 1262:1268], raw[:, 1283:1289]], axis=1)
            boxcar = (raw[:, rows] - level[:, None]).sum(axis=1)[::-1]
            sides = np.r_[1262:1278, 1298:1314]
            scale = np.median(order[sides]) / np.median(boxcar[sides])
            window = slice(FEATURE_PIXEL - 4, FEATURE_PIXEL + 5)
            floor = 9 * np.median(order[sides])
            ratio = (boxcar[window].sum() * scale - floor) / (order[window].sum() - floor)
            print(f"raw column sum holds {ratio:.0f} times the excess that survives extraction")

    # second CCD: one order of the bright star
    name, date, tar_name = CASES[1]
    r, direction, shift = best_mapping(raw_frame(raw_id(date), 2), extracted_orders(tar_name)[RED_ORDER],
                                       range(660, 700, 2))
    print(f"{name}, red CCD order row {RED_ORDER}: direction {direction:+d}, shift {shift} (r={r:.2f})")


if __name__ == "__main__":
    main()
