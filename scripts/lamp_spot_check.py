"""Does the 4043 A spot follow the ThAr lamp? Compare frames with the lamp on and off.

Takes HARPS science exposures from the nights around the two frames that show the
spot, with the second fiber either lit by the lamp (STAR,WAVE) or dark, and
measures the same detector position in each.
"""

from __future__ import annotations

import csv
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from raw_hit_check import BRIGHT_DATE, TAP_URL, raw_frame, raw_id

SPOT_X, SPOT_Y = 3023, 427
NIGHTS = (("2012-10-22", "2012-10-24"), ("2013-06-01", "2013-06-03"))
PER_KIND = 4


def exposures(start: str, end: str) -> list[tuple[str, str, float]]:
    query = (
        "select dp_id, dp_type, exposure from dbo.raw where instrument='HARPS' and dp_cat='SCIENCE' "
        f"and exp_start between '{start}T00:00:00' and '{end}T00:00:00' and exposure>=600 order by exp_start"
    )
    url = TAP_URL + urllib.parse.urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": query}
    )
    with urllib.request.urlopen(url, timeout=120) as response:
        rows = list(csv.DictReader(response.read().decode("utf-8").splitlines()))
    return [(row["dp_id"], row["dp_type"], float(row["exposure"])) for row in rows]


def measure(raw: np.ndarray) -> tuple[float, float]:
    """(spot brightness in noise units, lamp-fiber peak above the spot in ADU)."""
    box = raw[SPOT_X - 20:SPOT_X + 21, SPOT_Y - 3:SPOT_Y + 4]
    level = np.median(np.r_[box[:12], box[-12:]], axis=0)
    residual = box - level
    noise = 1.4826 * np.median(np.abs(np.r_[residual[:12], residual[-12:]]))
    spot = np.mean(residual[18:23, 1:6]) / (noise / np.sqrt(25))
    lamp = raw[SPOT_X - 6:SPOT_X + 7, SPOT_Y + 10:SPOT_Y + 26].max() - np.median(raw)
    return float(spot), float(lamp)


def other_frames(already: set[str]) -> None:
    """The same position in every other science exposure the paper uses, whatever its fiber state."""
    with Path("reports/gj317_raw_hit_check.csv").open(encoding="utf-8") as handle:
        dates = {row["date_obs_utc"] for row in csv.DictReader(handle)} | {BRIGHT_DATE}
    sources = ("2012-10-22T23:39:09", "2013-06-01T03:04:25")  # where the spot was first seen
    rows = []
    for date in sorted(d for d in dates if not d.startswith(sources)):
        obs_id = raw_id(date)
        if obs_id in already:
            continue
        spot, lamp = measure(raw_frame(obs_id))
        rows.append({"obs_id": obs_id, "spot_snr": round(spot, 1), "lamp_fiber_peak_adu": round(lamp)})
        print(f"{obs_id}  other exposure  spot={spot:6.1f}  lamp fiber={lamp:7.0f}")

    with Path("reports/gj317_lamp_spot_check_other.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    rows = []
    for start, end in NIGHTS:
        found = exposures(start, end)
        for wanted in ("STAR,WAVE", "STAR,DARK", "STAR,SKY"):
            for obs_id, kind, seconds in [f for f in found if f[1].startswith(wanted)][:PER_KIND]:
                spot, lamp = measure(raw_frame(obs_id))
                lamp_on = kind.startswith("STAR,WAVE")
                rows.append({"obs_id": obs_id, "dpr_type": kind, "exposure_s": seconds,
                             "lamp_on": lamp_on, "spot_snr": round(spot, 1), "lamp_fiber_peak_adu": round(lamp)})
                print(f"{obs_id}  {kind:14s} {seconds:5.0f}s  spot={spot:6.1f}  lamp fiber={lamp:7.0f}")

    for state in (True, False):
        values = [r["spot_snr"] for r in rows if r["lamp_on"] is state]
        if values:
            print(f"lamp {'on' if state else 'off'}: {sum(v > 5 for v in values)} of {len(values)} frames show the spot "
                  f"(median {np.median(values):.1f})")

    with Path("reports/gj317_lamp_spot_check.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    other_frames({row["obs_id"] for row in rows})


if __name__ == "__main__":
    main()
