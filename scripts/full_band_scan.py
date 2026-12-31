"""Run a Fields & Goodman-style narrow-line screen on local HARPS products."""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.time import Time

from gj317_explorer.full_band import local_spike_runs
from gj317_explorer.manifest import read_gj317_harps_ids, select_manifest_products

C_KMS = 299_792.458
WINDOW = 101
SIGMA = 3.5
MIN_PIXELS = 4
MAX_PIXELS = 8


def load_spectrum(path: Path) -> dict:
    with fits.open(path, memmap=False) as hdul:
        row = hdul["SPECTRUM"].data[0]
        head = hdul[0].header
        wave = np.asarray(row["WAVE"], dtype=float)
        flux = np.asarray(row["FLUX"], dtype=float)
        date = str(head["DATE-OBS"])
        berv = float(head.get("HIERARCH ESO DRS BERV", np.nan))
    match = re.fullmatch(r"ADP_(\d{4}-\d\d-\d\dT)(\d\d)_(\d\d)_(\d\d)_(\d{3})", path.stem)
    dpid = (f"ADP.{match.group(1)}{match.group(2)}:{match.group(3)}:"
            f"{match.group(4)}.{match.group(5)}") if match else path.stem
    return {"path": path, "dpid": dpid, "wave": wave, "flux": flux,
            "date": date, "jd": float(Time(date, format="isot", scale="utc").jd),
            "berv_kms": berv}


def comb_rows(events: list[dict], tolerance_ghz: float = 0.5) -> list[dict]:
    """Find >=3 event centers with equal frequency spacing, within tolerance."""
    grouped: dict[str, list[dict]] = defaultdict(list)
    for event in events:
        grouped[event["dpid"]].append(event)
    found: list[dict] = []
    for dpid, rows in grouped.items():
        rows = sorted(rows, key=lambda row: row["frequency_THz"])
        freq = np.array([row["frequency_THz"] * 1000 for row in rows])  # GHz
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                spacing = freq[j] - freq[i]
                if spacing <= 0:
                    continue
                third = np.flatnonzero((np.arange(len(rows)) > j) &
                                       (np.abs((freq - freq[j]) - spacing) <= tolerance_ghz))
                for k in third:
                    found.append({"dpid": dpid, "date_obs_utc": rows[i]["date_obs_utc"],
                                  "line1_A": rows[i]["wavelength_A"],
                                  "line2_A": rows[j]["wavelength_A"],
                                  "line3_A": rows[k]["wavelength_A"],
                                  "spacing_GHz": spacing,
                                  "spacing_error_GHz": float(abs((freq[k] - freq[j]) - spacing))})
    return found


def main() -> None:
    paths = sorted(Path("data/raw").rglob("ADP_*.fits"))
    if not paths:
        raise SystemExit("No local ESO products found in data/raw; run scripts/fetch_paper_inputs.py")
    products = [load_spectrum(path) for path in paths]
    expected = read_gj317_harps_ids(Path("data/archive/gj317_harps_products.csv"))
    spectra = select_manifest_products(products, expected)
    events: list[dict] = []
    for spectrum in spectra:
        mask = ((spectrum["wave"] >= 3800) & (spectrum["wave"] <= 6900) &
                np.isfinite(spectrum["flux"]))
        indices = np.flatnonzero(mask)
        wave, flux = spectrum["wave"][mask], spectrum["flux"][mask]
        for start, stop, peak in local_spike_runs(
                flux, sigma=SIGMA, window=WINDOW,
                min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS):
            center_index = start + int(np.argmax(flux[start:stop]))
            wavelength = float(wave[center_index])
            local_std = float(np.std(flux[max(0, center_index-WINDOW//2):
                                          min(len(flux), center_index+WINDOW//2+1)]))
            events.append({"dpid": spectrum["dpid"], "date_obs_utc": spectrum["date"],
                           "jd_utc_approx": spectrum["jd"], "berv_kms": spectrum["berv_kms"],
                           "wavelength_A": wavelength, "frequency_THz": C_KMS * 10.0 / wavelength,
                           "peak_local_sigma_approx": peak / local_std if local_std else float("nan"),
                           "run_pixels": stop-start, "run_width_A": float(wave[stop-1]-wave[start]),
                           "index_in_3800_6900": int(indices[start])})
    events.sort(key=lambda event: (event["jd_utc_approx"], event["wavelength_A"]))
    out = Path("reports"); out.mkdir(exist_ok=True)
    fields = list(events[0]) if events else ["dpid", "date_obs_utc", "jd_utc_approx", "berv_kms",
                                              "wavelength_A", "frequency_THz", "peak_local_sigma_approx",
                                              "run_pixels", "run_width_A", "index_in_3800_6900"]
    with (out / "gj317_full_band_candidates.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(events)
    combs = comb_rows(events)
    with (out / "gj317_full_band_combs.csv").open("w", newline="", encoding="utf-8") as handle:
        names = ["dpid", "date_obs_utc", "line1_A", "line2_A", "line3_A", "spacing_GHz", "spacing_error_GHz"]
        writer = csv.DictWriter(handle, fieldnames=names); writer.writeheader(); writer.writerows(combs)
    fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
    if events:
        years = [Time(e["jd_utc_approx"], format="jd", scale="utc").jyear for e in events]
        ax.scatter([e["wavelength_A"] for e in events], years,
                   s=7, alpha=.45, color="#315c9b")
        known = [e for e in events if abs(e["wavelength_A"]-4662.77) <= .08]
        known_years = [Time(e["jd_utc_approx"], format="jd", scale="utc").jyear for e in known]
        ax.scatter([e["wavelength_A"] for e in known], known_years,
                   s=30, color="#b0443b", label="within 0.08 Å of reported feature")
        if known: ax.legend(frameon=False)
    ax.set(xlim=(3800,6900), xlabel="Wavelength (Å; ESO 1D WAVE grid)",
           ylabel="Observation year (UTC)", title="HARPS local narrow emission screen; candidate-level, not significance")
    fig.savefig(out / "gj317_full_band_candidates.png", dpi=180)
    print(f"Scanned {len(spectra)} unique HARPS 1D products; {len(events)} local-threshold runs; {len(combs)} equal-spacing triples.")
    print("Screen: local median + 3.5 local standard deviations, 4-8 consecutive 0.01-A pixels (Fields & Goodman-style).")
    print("These are candidates only: no raw 2D, same-night reference, telluric, or calibrated false-alarm vetting was performed.")
    for event in sorted(events, key=lambda row: row["peak_local_sigma_approx"], reverse=True)[:20]:
        print(f"{event['date_obs_utc'][:10]} {event['wavelength_A']:.2f} A; run={event['run_pixels']} px; localSNR~{event['peak_local_sigma_approx']:.1f}; {event['dpid']}")


if __name__ == "__main__":
    main()
