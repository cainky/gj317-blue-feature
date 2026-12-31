"""Is a spectral spike light from the fiber, or a charged-particle hit on the CCD?

Each spike is located on the raw frame (array row 4095 - E2DS pixel, counted from
zero, i.e. FITS Y = 4096 - pixel) and measured by how much of its 5x5-pixel excess sits in the single
brightest pixel. Light through the instrument is spread by the optics, so ThAr
lamp lines measured the same way are the real-light control.
"""

from __future__ import annotations

import csv
import io
import tarfile
import urllib.parse
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from astropy.io import fits
from recurrence_check import load_spectrum
from scipy.ndimage import maximum_filter, median_filter

from gj317_explorer.eso import DATAPORTAL_URL, download_public_spectrum
from gj317_explorer.fiber_audit import harps_order_wavelength_grid
from gj317_explorer.frames import topocentric_wavelength_from_barycentric
from gj317_explorer.manifest import gj317_harps_paths

RAW_DIR = Path("data/raw/raw_frames")
TAP_URL = "https://archive.eso.org/tap_obs/sync?"
BRIGHT_TAR = "ADP.2018-04-11T01:01:47.528"
BRIGHT_DATE = "2018-04-10T03:47:37.538"
MIN_SIGNIFICANCE = 20  # below this a 5x5 shape is mostly noise
BLUE_ORDERS = 45  # E2DS rows 0-44 fall on the first CCD
THAR = "HARPS.2018-04-09T21:06:02.042"
EVENT = ("ADP.2018-04-11T01:01:47.531", 4662.78, "April 2018 event")
CASES = (
    EVENT,
    ("", 3930.35, "look-alike 2013-05-11"),
    ("", 4227.72, "look-alike 2014-01-09"),
    ("", 4275.27, "look-alike 2024-03-09"),
    ("", 4156.86, "look-alike 2024-04-28"),
    ("", 4662.02, "narrow spike 2017-12-03"),
    ("", 4661.61, "narrow spike 2018-03-24"),
    ("", 4662.79, "weak 2014-01-04 bump"),
    # Fields & Goodman's other two final candidates
    ("ADP.2018-02-12T01:02:31.348", 3931.24, "CD-31 2415 candidate"),
    ("ADP.2014-09-26T16:52:17.823", 4042.74, "HIP 87607 candidate"),
    # Controls: their Table 6 reports these recurring in other stars the same night
    ("ADP.2014-10-06T10:04:35.730", 4042.84, "control HIP 59341"),
    ("ADP.2014-10-02T10:02:27.423", 3841.74, "control GJ 4291"),
    # their other blue-CCD Tier 3 signals
    ("ADP.2014-09-16T11:06:51.280", 3931.31, "HD 96673 signal"),
    ("ADP.2014-09-26T16:52:17.823", 3784.09, "HIP 87607 3784 signal"),
    # their two red-CCD signals, both reported in other stars the same night
    ("ADP.2014-10-06T10:04:15.220", 5454.02, "control HIP 87607 5454"),
    ("ADP.2014-10-06T10:06:38.740", 5732.93, "control HD 127423"),
)
DATES = {4662.79: "2014-01-04T06:50:16", 4227.72: "2014-01-09T05:19:52", 4275.27: "2024-03-09T03:09:10", 4156.86: "2024-04-28T01:58:16",
         4662.02: "2017-12-03T05:51:17", 4661.61: "2018-03-24T03:41:46", 3930.35: "2013-05-11T00:07:34"}


def raw_id(date_obs: str) -> str:
    """Archive ID of the raw exposure; it can differ from DATE-OBS by a millisecond."""
    start = datetime.fromisoformat(date_obs)
    query = (
        "select dp_id from dbo.raw where instrument='HARPS' and dp_cat='SCIENCE' and exp_start between "
        f"'{(start - timedelta(seconds=2)).isoformat(timespec='milliseconds')}' and '{(start + timedelta(seconds=2)).isoformat(timespec='milliseconds')}'"
    )
    url = TAP_URL + urllib.parse.urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": query}
    )
    with urllib.request.urlopen(url, timeout=120) as response:
        found = response.read().decode("utf-8").split()[1:]
    if len(found) != 1:
        raise ValueError(f"expected one raw exposure at {date_obs}, found {found}")
    return found[0].strip('"')


USED: set[Path] = set()


def raw_frame(obs_id: str, ccd: int = 1) -> np.ndarray:
    """One CCD (1 blue, 2 red) of a public ESO raw exposure, downloaded once."""
    stem = obs_id.replace(":", "_").replace(".", "_", 1)
    path = RAW_DIR / f"{stem}.fits"
    if not path.exists():
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"{DATAPORTAL_URL}{obs_id}", timeout=300) as response:
            content = response.read()
        if content[:2] == b"\x1f\x9d":  # Unix compress, as the portal serves raw frames
            from uncompresspy import LZWFile

            content = LZWFile(io.BytesIO(content)).read()
        if not content.startswith(b"SIMPLE  ="):
            raise ValueError(f"ESO response for {obs_id} was not a FITS file")
        path.write_bytes(content)
    USED.add(path)
    with fits.open(path, memmap=False) as hdul:
        return np.asarray(hdul[ccd].data, dtype=float)


def sharpness(raw: np.ndarray, x: int, y: int) -> tuple[float, float, float]:
    """(brightest pixel / total excess, brightest excess, excess / noise) in the 5x5 box at its peak."""
    near = raw[x - 2:x + 3, y - 3:y + 4]
    i, j = np.unravel_index(np.argmax(near), near.shape)
    x, y = x - 2 + i, y - 3 + j
    # Background row by row (starlight changes strongly across the order), taken well
    # outside a resolved spot, which spans about +/-5 columns.
    sides = np.c_[raw[x - 20:x - 9, y - 2:y + 3].T, raw[x + 10:x + 21, y - 2:y + 3].T]
    level = np.median(sides, axis=1)
    noise = 1.4826 * np.median(np.abs(sides - level[:, None]))
    box = raw[x - 2:x + 3, y - 2:y + 3] - level[None, :]
    return float(box.max() / np.clip(box, 0, None).sum()), float(box.max()), float(box.max() / noise)


def bright_star() -> tuple[dict[int, np.ndarray], np.ndarray]:
    """Raw frame and extracted Fiber A orders of HD 106290, used to map where each order falls."""
    path = Path("data/raw/harps_raw/ADP_2018-04-11T01_01_47_528.tar")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"{DATAPORTAL_URL}{BRIGHT_TAR}", timeout=300) as response:
            path.write_bytes(response.read())
    with tarfile.open(path) as archive:
        member = next(m for m in archive.getmembers() if m.name.endswith("_e2ds_A.fits"))
        with fits.open(archive.extractfile(member), memmap=False) as hdul:
            extracted = np.asarray(hdul[0].data, dtype=float).copy()
    obs_id = raw_id(BRIGHT_DATE)
    return {ccd: raw_frame(obs_id, ccd) for ccd in (1, 2)}, extracted


def trace_row(raw: np.ndarray, pixel: int, expected: np.ndarray) -> tuple[int, float]:
    """Detector row of an order near one dispersion pixel (orders are curved)."""
    window = slice(max(pixel - 300, 0), min(pixel + 300, 4096))

    def flat(values: np.ndarray) -> np.ndarray:
        out = values - median_filter(values, size=101, mode="nearest")
        limit = 5 * 1.4826 * np.median(np.abs(out))
        return np.clip(out, -limit, limit)

    target = flat(expected[window])
    scores = np.array([np.corrcoef(flat(raw[::-1, y - 2:y + 3].sum(axis=1)[window]), target)[0, 1]
                       for y in range(20, raw.shape[1] - 20)])
    best = int(np.nanargmax(scores))
    return best + 20, float(scores[best])


def lamp_lines(raw: np.ndarray, count: int = 200) -> list[float]:
    """Sharpness of unsaturated, isolated ThAr lines: real light."""
    excess = raw - np.median(raw)
    peaks = np.argwhere((excess == maximum_filter(excess, size=9)) & (excess > 2000) & (excess < 40000))
    inside = [p for p in peaks if 20 < p[0] < raw.shape[0] - 20 and 20 < p[1] < raw.shape[1] - 20]
    chosen = np.random.default_rng(0).choice(len(inside), min(count, len(inside)), replace=False)
    return [sharpness(raw, int(inside[k][0]), int(inside[k][1]))[0] for k in chosen]


def injection_test(lamp: np.ndarray, science: np.ndarray, x0: int, y0: int) -> None:
    """Add real lamp-line shapes, scaled down to the features' brightness, to a science frame."""
    excess = lamp - np.median(lamp)
    peaks = np.argwhere((excess == maximum_filter(excess, size=9)) & (excess > 5000) & (excess < 30000))
    inside = [p for p in peaks if 20 < p[0] < lamp.shape[0] - 20 and 20 < p[1] < lamp.shape[1] - 20]
    rng = np.random.default_rng(1)
    for brightness in (600, 1500, 9000):
        shares = []
        while len(shares) < 500:
            i, j = inside[rng.integers(len(inside))]
            shape = lamp[i - 4:i + 5, j - 4:j + 5] - np.median(lamp)
            x = x0 + int(rng.integers(-300, 300))
            patch = science[x - 30:x + 31, y0 - 10:y0 + 11].copy()
            under = patch[24:37, 4:17]
            if under.max() - np.median(patch) > 150:  # something real is already there
                continue
            patch[26:35, 6:15] += brightness * shape / shape.max()
            shares.append(sharpness(patch, 30, 10)[0])
        print(f"injected lamp-line shapes at {brightness} ADU: 99th percentile share "
              f"{np.percentile(shares, 99):.2f}, max {max(shares):.2f} (n={len(shares)})")


def main() -> None:
    spectra = [load_spectrum(path) for path in gj317_harps_paths()]
    by_id = {s["dpid"]: s for s in spectra}
    by_date = {s["date"][:19]: s for s in spectra}

    limits = {}
    for ccd in (1, 2):
        control = np.array(lamp_lines(raw_frame(THAR, ccd)))
        # the few higher values are hits on the lamp frame
        limits[ccd] = np.percentile(control, 99)
        print(f"ThAr lamp lines (real light), CCD {ccd}, n={control.size}: median {np.median(control):.2f}, "
              f"99th percentile {limits[ccd]:.2f}, max {control.max():.2f}")

    star_raw, star_orders = bright_star()
    rows = []
    for dpid, wavelength, label in CASES:
        if dpid and dpid not in by_id:  # another star's spectrum
            by_id[dpid] = load_spectrum(download_public_spectrum(dpid, Path("data/raw/other_candidates")))
        spectrum = by_id[dpid] if dpid else by_date[DATES[wavelength]]
        with fits.open(spectrum["path"], memmap=False) as hdul:
            header = hdul[0].header.copy()
        grid = harps_order_wavelength_grid((int(header["ESO DRS CAL TH ORDER NBR"]), 4096), header)
        topocentric = topocentric_wavelength_from_barycentric(wavelength, spectrum["berv_kms"])
        obs_id = raw_id(spectrum["date"])
        frames = {ccd: raw_frame(obs_id, ccd) for ccd in (1, 2)}
        # neighbouring orders overlap, so look in each one that covers the wavelength
        found = []
        for order in range(grid.shape[0]):
            if not grid[order].min() <= topocentric <= grid[order].max():
                continue
            pixel = int(np.argmin(np.abs(grid[order] - topocentric)))
            ccd = 1 if order < BLUE_ORDERS else 2
            y, match = trace_row(star_raw[ccd], pixel, star_orders[order])
            if match < 0.4:  # the deepest-blue orders are faint even in the bright star
                raise ValueError(f"{label}: order {order} trace not found (best r={match:.2f})")
            value, peak, significance = sharpness(frames[ccd], 4095 - pixel, y)
            found.append((peak, value, order, pixel, y, match, significance))
        if not found:
            raise ValueError(f"{label}: no order covers {topocentric:.2f} A")
        peak, value, order, pixel, y, match, significance = max(found)
        ccd = 1 if order < BLUE_ORDERS else 2
        raw, limit = frames[ccd], limits[ccd]
        if significance < MIN_SIGNIFICANCE:
            verdict = "too faint to classify"
        else:
            verdict = "cosmic ray" if value > limit else "consistent with light"
        x = 4095 - pixel
        print(f"{label:26s} orders checked {[(f[2], round(f[0])) for f in found]}")
        rows.append({
            "label": label, "date_obs_utc": spectrum["date"], "raw_archive_id": obs_id, "wavelength_barycentric_A": wavelength,
            "observatory_wavelength_A": round(topocentric, 3),
            "ccd": ccd, "order_row": order, "e2ds_pixel": pixel, "raw_x": x, "trace_y": y,
            # brightest pixel just above the trace, where the second fiber lands (context only)
            "second_fiber_peak_adu": round(float(raw[x - 5:x + 6, y + 10:y + 26].max() - np.median(raw))), "trace_match_r": round(match, 3),
            "brightest_pixel_excess_adu": round(peak), "brightest_pixel_fraction": round(value, 3),
            "peak_over_noise": round(significance, 1), "verdict": verdict,
        })
        print(f"{label:26s} order={order} x={x} y={y} r={match:.2f} peak={peak:7.0f} ADU  fraction={value:.2f}  "
              f"-> {verdict}  obs={topocentric:.3f} A second fiber={rows[-1]['second_fiber_peak_adu']}")

    # a permanent hot pixel would show in other exposures too
    for label in (EVENT[2], "CD-31 2415 candidate"):
        row = next(r for r in rows if r["label"] == label)
        frame = raw_frame(raw_id(row["date_obs_utc"]))
        ys, xs = row["trace_y"], row["raw_x"]
        near = frame[xs - 2:xs + 3, ys - 3:ys + 4]
        i, j = np.unravel_index(np.argmax(near), near.shape)
        hot_x, hot_y = xs - 2 + i, ys - 3 + j
        others = []
        for path in sorted(USED):
            with fits.open(path, memmap=False) as hdul:
                if hdul[0].header["DATE-OBS"][:19] != row["date_obs_utc"][:19]:
                    others.append(float(hdul[1].data[hot_x, hot_y]))
        print(f"{label}: pixel ({hot_x}, {hot_y}) reads {frame[hot_x, hot_y]:.0f} ADU; "
              f"{min(others):.0f}-{max(others):.0f} ADU in {len(others)} other frames")

    event = next(r for r in rows if r["label"] == EVENT[2])
    injection_test(raw_frame(THAR), raw_frame(raw_id(event["date_obs_utc"])), event["raw_x"], event["trace_y"])

    with Path("reports/gj317_raw_hit_check.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
