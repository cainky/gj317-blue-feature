"""Compare the published 4662.77 Å HARPS feature across local ESO spectra."""

from __future__ import annotations

import csv
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.time import Time

from gj317_explorer.manifest import read_gj317_harps_ids, select_manifest_products
from gj317_explorer.screening import candidate_rule_passes

TARGET_A = 4662.77
STEP_A = 0.01
GRID = np.arange(4661.5, 4664.0001, STEP_A)
PERIODS_D = (15.0, 21.0, 33.13, 34.78, 44.2, 49.69, 57.5, 63.0, 65.0, 695.69)


def load_spectrum(path: Path) -> dict:
    with fits.open(path, memmap=False) as hdul:
        row = hdul["SPECTRUM"].data[0]
        header = hdul[0].header
        wave = np.asarray(row["WAVE"], dtype=float)
        flux = np.asarray(row["FLUX"], dtype=float)
        date = str(header["DATE-OBS"])
        berv = float(header.get("HIERARCH ESO DRS BERV", np.nan))
    stamp = path.stem
    match = re.fullmatch(r"ADP_(\d{4}-\d\d-\d\dT)(\d\d)_(\d\d)_(\d\d)_(\d{3})", stamp)
    dpid = f"ADP.{match.group(1)}{match.group(2)}:{match.group(3)}:{match.group(4)}.{match.group(5)}" if match else stamp
    return {"path": path, "dpid": dpid, "wave": wave, "flux": flux, "date": date,
            "jd": float(Time(date, format="isot", scale="utc").jd), "berv_kms": berv}


def robust_sigma(values: np.ndarray) -> float:
    center = np.nanmedian(values)
    return float(1.4826 * np.nanmedian(np.abs(values - center)))


def main() -> None:
    paths = sorted(Path("data/raw").rglob("ADP_*.fits"))
    if len(paths) < 2:
        raise SystemExit("Need at least two local ESO 1D spectra in data/raw")
    products = [load_spectrum(path) for path in paths]
    expected = read_gj317_harps_ids(Path("data/archive/gj317_harps_products.csv"))
    spectra = select_manifest_products(products, expected)
    fluxes = np.array([np.interp(GRID, s["wave"], s["flux"], left=np.nan, right=np.nan) for s in spectra])
    local_noise_mask = (np.abs(GRID - TARGET_A) >= 0.20) & (np.abs(GRID - TARGET_A) <= 0.9)
    # Exposures differ widely in flux, so compare them in units of their own continuum.
    scaled = fluxes / np.nanmedian(fluxes[:, local_noise_mask], axis=1, keepdims=True)
    template = np.nanmedian(scaled, axis=0)
    rows = []
    residuals = scaled - template
    core_mask = np.abs(GRID - TARGET_A) <= 0.10
    fit_mask = np.abs(GRID - TARGET_A) <= 0.12
    for i, spectrum in enumerate(spectra):
        noise = robust_sigma(residuals[i, local_noise_mask])
        core = np.flatnonzero(core_mask)
        peak_index = core[np.nanargmax(residuals[i, core])]
        amplitude = float(residuals[i, peak_index])
        snr = amplitude / noise if noise > 0 else float("nan")
        # Width is measured at half-height above the local residual median.
        fit_ids = np.flatnonzero(fit_mask)
        y = residuals[i, fit_ids]
        base = float(np.nanmedian(y[np.abs(GRID[fit_ids] - TARGET_A) > 0.07]))
        peak = float(residuals[i, peak_index] - base)
        half = base + peak / 2
        left = fit_ids[GRID[fit_ids] <= GRID[peak_index]]
        right = fit_ids[GRID[fit_ids] >= GRID[peak_index]]
        left_cross = left[np.flatnonzero(residuals[i, left] <= half)[-1]] if np.any(residuals[i, left] <= half) else left[0]
        right_cross = right[np.flatnonzero(residuals[i, right] <= half)[0]] if np.any(residuals[i, right] <= half) else right[-1]
        fwhm = float(GRID[right_cross] - GRID[left_cross])
        raw_flux = fluxes[i]
        continuum = float(np.nanmedian(raw_flux[local_noise_mask]))
        raw_peak_index = core[np.nanargmax(raw_flux[core])]
        raw_peak_ratio = float(raw_flux[raw_peak_index] / continuum)
        raw_half = continuum + (raw_flux[raw_peak_index] - continuum) / 2
        raw_left = core[GRID[core] <= GRID[raw_peak_index]]
        raw_right = core[GRID[core] >= GRID[raw_peak_index]]
        raw_left_cross = raw_left[np.flatnonzero(raw_flux[raw_left] <= raw_half)[-1]] if np.any(raw_flux[raw_left] <= raw_half) else raw_left[0]
        raw_right_cross = raw_right[np.flatnonzero(raw_flux[raw_right] <= raw_half)[0]] if np.any(raw_flux[raw_right] <= raw_half) else raw_right[-1]
        raw_fwhm = float(GRID[raw_right_cross] - GRID[raw_left_cross])
        wavelength_match = bool(abs(GRID[raw_peak_index] - TARGET_A) <= 0.04)
        candidate_rule = candidate_rule_passes(float(GRID[raw_peak_index]), raw_peak_ratio, raw_fwhm)
        rows.append({"dpid": spectrum["dpid"], "date_obs_utc": spectrum["date"],
                     "jd_utc_approx": spectrum["jd"], "berv_kms": spectrum["berv_kms"],
                     "peak_wavelength_A": float(GRID[peak_index]), "residual_continuum_units": amplitude,
                     "local_MAD_sigma": noise, "residual_SNR": snr, "FWHM_A_rough": fwhm,
                     "PSF_width_0p04A_match": bool(0.02 <= fwhm <= 0.08),
                     "threshold_4sigma": bool(snr >= 4),
                     "raw_peak_wavelength_A": float(GRID[raw_peak_index]),
                     "raw_peak_over_continuum": raw_peak_ratio, "raw_FWHM_A_rough": raw_fwhm,
                     "candidate_wavelength_match_0p04A": wavelength_match,
                     "candidate_rule_pass": candidate_rule,
                     "phase_33p13d": float(((spectrum["jd"] - spectra[0]["jd"]) / 33.13) % 1),
                     "phase_34p78d": float(((spectrum["jd"] - spectra[0]["jd"]) / 34.78) % 1),
                     "phase_49p69d": float(((spectrum["jd"] - spectra[0]["jd"]) / 49.69) % 1),
                     "phase_695p69d": float(((spectrum["jd"] - 2458089.4) / 695.69) % 1)})
    rows.sort(key=lambda r: r["residual_SNR"], reverse=True)
    out = Path("reports")
    out.mkdir(exist_ok=True)
    with (out / "gj317_4662A_recurrence.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    fig, (ax, timeline) = plt.subplots(2, 1, figsize=(10, 7), constrained_layout=True,
                                      gridspec_kw={"height_ratios": [2.2, 1]})
    row_by_dpid = {r["dpid"]: r for r in rows}
    ordered_rows = [row_by_dpid[s["dpid"]] for s in spectra]
    snr_matrix = np.array([residuals[i] / (row["local_MAD_sigma"] or np.nan)
                           for i, row in enumerate(ordered_rows)])
    ax.pcolormesh(GRID, [s["jd"] for s in spectra], np.clip(snr_matrix, -5, 10),
                  shading="auto", cmap="coolwarm", vmin=-5, vmax=10)
    ax.axvline(TARGET_A, color="#222", ls="--", lw=0.9)
    ax.set(xlim=(4662.55, 4663.0), ylabel="Observation JD (UTC scale)",
           title=f"GJ 317 HARPS residual heatmap around 4662.77 Å ({len(spectra)} public 1D products)")
    timeline.scatter([s["jd"] for s in spectra],
                     [r["raw_peak_over_continuum"] for r in ordered_rows],
                     color="#315c9b", s=13, alpha=0.75, label="All HARPS products")
    passing_rows = [r for r in ordered_rows if r["candidate_rule_pass"]]
    timeline.scatter([r["jd_utc_approx"] for r in passing_rows],
                     [r["raw_peak_over_continuum"] for r in passing_rows],
                     color="#b0443b", s=34, zorder=3, label="Strict-screen pass")
    timeline.axhline(5, color="#b0443b", ls="--", lw=0.9, label="5x amplitude cut")
    timeline.set(xlabel="Observation JD (UTC scale)", ylabel="Peak / local continuum", ylim=(0, 6))
    timeline.legend(frameon=False, ncol=2, loc="lower right")
    fig.savefig(out / "gj317_4662A_recurrence.png", dpi=180)
    passing = [r for r in rows if r["candidate_rule_pass"]]
    print(f"Compared {len(rows)} unique public HARPS 1D products.")
    print(f"Candidate-rule count: {len(passing)}/{len(rows)} = {len(passing)/len(rows):.4%} per product (not a physical source rate).")
    for row in sorted(rows, key=lambda r: r["residual_SNR"], reverse=True)[:12]:
        print(f"{row['date_obs_utc'][:10]} residualSNR={row['residual_SNR']:.2f}; raw={row['raw_peak_over_continuum']:.2f}x at {row['raw_peak_wavelength_A']:.2f} A, rawFWHM~{row['raw_FWHM_A_rough']:.2f} A; pass={row['candidate_rule_pass']}")


if __name__ == "__main__":
    main()
