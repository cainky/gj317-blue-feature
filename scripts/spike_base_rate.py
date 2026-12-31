"""How common are spikes as strong and as wide as the 2018 April 10 feature?

Applies one rule at every wavelength of all 158 GJ 317 HARPS spectra: peak over
local continuum and peak over local scatter at least as large as the event's,
with a half-maximum width in the screened 0.03-0.08 A range. Spikes narrower
than that are counted separately. Night-sky [O I] 5577 lines in the same spectra serve as the known-real-light
control for width and line shape. Exploratory, chosen after seeing the event;
not a false-alarm probability.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from recurrence_check import load_spectrum
from scipy.ndimage import median_filter

from gj317_explorer.manifest import gj317_harps_paths

EVENT_DPID = "ADP.2018-04-11T01:01:47.531"
EVENT_BARY_A = 4662.78
BAND_A = (3800.0, 6900.0)
WINDOW_PX = 181  # +/-0.9 A at 0.01 A per pixel
# Observatory-frame night-sky lines, and stellar chromospheric lines in the star's frame.
SKY_A = (5577.34, 5889.95, 5895.92, 6300.30, 6363.78, 6863.96)
STELLAR_REST_A = (3933.66, 3968.47, 3970.07, 4101.74, 4340.47, 4861.33, 5875.62, 5889.95, 5895.92, 6562.80)
STELLAR_RV_KMS = 87.8
C_KMS = 299792.458


def known_line(wave_a: float, berv_kms: float) -> bool:
    topocentric = wave_a / (1 + berv_kms / C_KMS)
    if any(abs(topocentric - line) < 0.4 for line in SKY_A):
        return True
    return any(abs(wave_a - line * (1 + STELLAR_RV_KMS / C_KMS)) < 1.5 for line in STELLAR_REST_A)


def measure(wave: np.ndarray, flux: np.ndarray) -> list[dict[str, float]]:
    """Every local maximum standing at least 5x local scatter above the continuum."""
    continuum = median_filter(flux, size=WINDOW_PX, mode="nearest")
    scatter = 1.4826 * median_filter(np.abs(flux - continuum), size=WINDOW_PX, mode="nearest")
    excess = flux - continuum
    peaks = np.flatnonzero((excess > 5 * scatter) & (scatter > 0) & (continuum > 0))
    found = []
    for i in peaks:
        lo, hi = max(i - 5, 0), min(i + 6, flux.size)
        if i != lo + int(np.argmax(flux[lo:hi])):
            continue
        half = continuum[i] + excess[i] / 2
        left, right = i, i
        while left > 0 and flux[left] > half:
            left -= 1
        while right < flux.size - 1 and flux[right] > half:
            right += 1
        found.append({
            "wavelength_A": float(wave[i]),
            "peak_over_continuum": float(flux[i] / continuum[i]),
            "peak_over_scatter": float(excess[i] / scatter[i]),
            "fwhm_A": float(wave[right] - wave[left]),
        })
    return found


def profile(spectrum: dict, wavelength_a: float) -> np.ndarray:
    """13 pixels around a peak, local baseline removed and scaled to unit peak."""
    i = int(np.argmin(np.abs(spectrum["wave"] - wavelength_a)))
    flux = spectrum["flux"]
    base = np.median(np.r_[flux[i - 40:i - 8], flux[i + 9:i + 41]])
    cut = flux[i - 6:i + 7] - base
    return cut / cut.max()


def sky_control(spectra: list[dict], reference: np.ndarray) -> list[tuple[float, float]]:
    """(FWHM, correlation with the event profile) for each bright [O I] 5577 line."""
    found = []
    for spectrum in sorted(spectra, key=lambda s: s["dpid"]):
        keep = (spectrum["wave"] > 5570) & (spectrum["wave"] < 5585)
        for spike in measure(spectrum["wave"][keep], spectrum["flux"][keep]):
            topocentric = spike["wavelength_A"] / (1 + spectrum["berv_kms"] / C_KMS)
            if abs(topocentric - 5577.34) < 0.1 and spike["peak_over_scatter"] >= 8:
                r = np.corrcoef(reference, profile(spectrum, spike["wavelength_A"]))[0, 1]
                found.append((spike["fwhm_A"], float(r)))
    return found


def main() -> None:
    spectra = [load_spectrum(path) for path in gj317_harps_paths()]
    rows = []
    for spectrum in sorted(spectra, key=lambda s: s["dpid"]):
        keep = (spectrum["wave"] >= BAND_A[0]) & (spectrum["wave"] <= BAND_A[1])
        for spike in measure(spectrum["wave"][keep], np.nan_to_num(spectrum["flux"][keep])):
            if not known_line(spike["wavelength_A"], spectrum["berv_kms"]):
                rows.append({"dpid": spectrum["dpid"], "date_obs_utc": spectrum["date"], **spike})

    event = [r for r in rows if r["dpid"] == EVENT_DPID and abs(r["wavelength_A"] - EVENT_BARY_A) < 0.05]
    if len(event) != 1:
        raise SystemExit(f"control failed: the known event was found {len(event)} times")
    ref = event[0]
    strong = [
        r for r in rows
        if r["peak_over_continuum"] >= ref["peak_over_continuum"]
        and r["peak_over_scatter"] >= ref["peak_over_scatter"]
    ]
    by_id = {spectrum["dpid"]: spectrum for spectrum in spectra}
    reference = profile(by_id[EVENT_DPID], ref["wavelength_A"])
    for row in strong:
        shape = profile(by_id[row["dpid"]], row["wavelength_A"])
        row["shape_r_to_event"] = float(np.corrcoef(reference, shape)[0, 1])
        width = round(row["fwhm_A"], 3)
        row["width_class"] = "narrower" if width < 0.03 else "screen_width" if width <= 0.08 else "wider"

    output = Path("reports/gj317_spike_base_rate.csv")
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(strong[0]))
        writer.writeheader()
        writer.writerows(strong)

    print(f"event: {ref['peak_over_continuum']:.2f}x continuum, {ref['peak_over_scatter']:.1f}x scatter, "
          f"FWHM {ref['fwhm_A']:.3f} A")
    for label, low, high in (("3800-6900 A", *BAND_A), ("4400-4900 A", 4400.0, 4900.0)):
        band = [r for r in strong if low <= r["wavelength_A"] <= high]
        for kind in ("narrower", "screen_width", "wider"):
            chosen = [r for r in band if r["width_class"] == kind]
            print(f"{label} {kind}: {len(chosen)} spikes in {len({r['dpid'] for r in chosen})} of {len(spectra)} spectra")

    sky = sky_control(spectra, reference)
    widths, matches = np.array([w for w, _ in sky]), np.array([r for _, r in sky])
    scaled = widths * ref["wavelength_A"] / 5577.0
    print(f"sky 5577 control, n={len(sky)}: median FWHM scaled to the event {np.median(scaled):.3f} A; "
          f"shape r median {np.median(matches):.3f}, 10th percentile {np.percentile(matches, 10):.3f}")
    others = [r for r in strong if r is not ref]
    narrow = [r["shape_r_to_event"] for r in others if round(r["fwhm_A"], 3) <= 0.03]
    print(f"narrow spikes (FWHM <= 0.03 A): {len(narrow)} of {len(others)}, median shape r {np.median(narrow):.3f}")
    for floor in (np.median(matches), np.percentile(matches, 10)):
        light = [r for r in others
                 if 0.045 <= r["fwhm_A"] <= 0.075 and r["shape_r_to_event"] >= floor]
        print(f"other spikes with event-like width and shape r >= {floor:.3f}: "
              f"{len(light)} in {len({r['dpid'] for r in light})} spectra")

    # The same question under the survey's own 4-8 pixel run rule (full_band_scan.py).
    with Path("reports/gj317_full_band_candidates.csv").open(encoding="utf-8") as handle:
        runs = list(csv.DictReader(handle))
    mine = next(r for r in runs
                if r["dpid"] == EVENT_DPID and abs(float(r["wavelength_A"]) - EVENT_BARY_A) < 0.05)
    other_runs = [
        r for r in runs
        if r is not mine and not known_line(float(r["wavelength_A"]), float(r["berv_kms"]))
    ]
    stronger = [r for r in other_runs
                if float(r["peak_local_sigma_approx"]) >= float(mine["peak_local_sigma_approx"])]
    print(f"survey run rule: {len(stronger)} of {len(other_runs)} other non-sky, non-listed-stellar runs "
          f"are at least as significant as the event")


if __name__ == "__main__":
    main()
