"""Figures for the paper: extracted spectra, raw pixels, the lamp-line control and the lamp spot."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from raw_hit_check import CASES, DATES, THAR, lamp_lines, raw_frame, raw_id, sharpness
from recurrence_check import load_spectrum
from scipy.ndimage import maximum_filter

from gj317_explorer.eso import download_public_spectrum
from gj317_explorer.manifest import gj317_harps_paths

# Computer Modern, to match the paper's text
matplotlib.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                            "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
                            "font.size": 9,
                            "pdf.fonttype": 42})  # TrueType; the default Type 3 draws badly in some viewers

# The nine Tier 3 signals of Fields & Goodman, final candidates first
SIGNALS = (
    ("April 2018 event", "GJ 317", 4662.77),
    ("CD-31 2415 candidate", "CD-31 2415", 3931.24),
    ("HIP 87607 candidate", "HIP 87607", 4042.74),
    ("control HIP 59341", "HIP 59341", 4042.84),
    ("control GJ 4291", "GJ 4291", 3841.74),
    ("HD 96673 signal", "HD 96673", 3931.31),
    ("HIP 87607 3784 signal", "HIP 87607", 3784.09),
    ("control HIP 87607 5454", "HIP 87607", 5454.02),
    ("control HD 127423", "HD 127423", 5732.93),
)


def cut(raw: np.ndarray, x: int, y: int) -> np.ndarray:
    """13x13 pixels centred on the brightest pixel near (x, y), background removed, peak = 1."""
    near = raw[x - 2:x + 3, y - 3:y + 4]
    i, j = np.unravel_index(np.argmax(near), near.shape)
    x, y = x - 2 + i, y - 3 + j
    base = np.median(np.r_[raw[x - 14:x - 7, y - 6:y + 7].ravel(), raw[x + 8:x + 15, y - 6:y + 7].ravel()])
    box = raw[x - 6:x + 7, y - 6:y + 7] - base
    return box / box.max()


def typical_lamp_line(raw: np.ndarray) -> tuple[int, int]:
    """A lamp line with the median sharpness, so the comparison is not cherry-picked."""
    excess = raw - np.median(raw)
    peaks = np.argwhere((excess == maximum_filter(excess, size=9)) & (excess > 5000) & (excess < 30000))
    inside = [p for p in peaks if 20 < p[0] < raw.shape[0] - 20 and 20 < p[1] < raw.shape[1] - 20]
    values = np.array([sharpness(raw, int(p[0]), int(p[1]))[0] for p in inside])
    chosen = inside[int(np.argmin(np.abs(values - np.median(values))))]
    return int(chosen[0]), int(chosen[1])


def spectrum_of(label: str) -> dict:
    dpid, wavelength = next((case[0], case[1]) for case in CASES if case[2] == label)
    local = {s["dpid"]: s for s in map(load_spectrum, gj317_harps_paths())}
    if dpid in local:
        return local[dpid]
    if dpid:
        return load_spectrum(download_public_spectrum(dpid, Path("data/raw/other_candidates")))
    return next(s for s in local.values() if s["date"].startswith(DATES[wavelength]))


def plot_spectra() -> None:
    fig, axes = plt.subplots(3, 3, figsize=(7.1, 5.4), constrained_layout=True)
    for ax, (label, star, wavelength) in zip(axes.flat, SIGNALS):
        spectrum = spectrum_of(label)
        keep = np.abs(spectrum["wave"] - wavelength) <= 0.6
        ax.step(spectrum["wave"][keep] - wavelength, spectrum["flux"][keep], where="mid", color="black", lw=0.8)
        ax.axvline(0, color="tab:red", ls=":", lw=0.8)
        ax.set_title(f"{star}, {wavelength:.2f} $\\mathrm{{\\AA}}$", fontsize=9)
    fig.supxlabel("wavelength offset from the reported position ($\\mathrm{\\AA}$)", fontsize=9)
    fig.supylabel("flux (ADU)", fontsize=9)
    fig.savefig("paper/figure_spectra.pdf")


def plot_cutouts(rows: dict[str, dict[str, str]]) -> None:
    lamp = raw_frame(THAR)
    panels = [("Lamp line", "(median example)", lamp, typical_lamp_line(lamp))]
    for label, star, wavelength in SIGNALS:
        row = rows[label]
        raw = raw_frame(raw_id(row["date_obs_utc"]), int(row["ccd"]))
        panels.append((star, f"{wavelength:.2f} $\\mathrm{{\\AA}}$", raw, (int(row["raw_x"]), int(row["trace_y"]))))
    fig, axes = plt.subplots(2, 5, figsize=(7.1, 3.6), constrained_layout=True)
    for ax, (star, second, raw, (x, y)) in zip(axes.flat, panels):
        image = ax.imshow(np.clip(cut(raw, x, y).T, 0.01, 1), origin="lower", cmap="viridis",
                          norm=LogNorm(0.01, 1))
        ax.set_title(f"{star}\n{second}\n$C={sharpness(raw, x, y)[0]:.2f}$", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(image, ax=axes, label="fraction of peak", shrink=0.8)
    fig.savefig("paper/figure_raw_hits.pdf")
    fig.savefig("reports/gj317_raw_hits.png", dpi=200)


def plot_control(rows: dict[str, dict[str, str]]) -> None:
    fig, ax = plt.subplots(figsize=(3.4, 2.5), constrained_layout=True)
    bins = np.arange(0, 0.701, 0.01)
    ax.hist([lamp_lines(raw_frame(THAR, ccd)) for ccd in (1, 2)], bins=bins, stacked=True,
            color=["tab:blue", "tab:red"], label=["ThAr lines, blue CCD", "ThAr lines, red CCD"])
    ax.set_yscale("log")
    groups = (("nine FG25 candidates", "k", [label for label, _, _ in SIGNALS], 0.55),
              ("other GJ 317 lines", "tab:gray",
               [label for label in rows if label.startswith(("look-alike", "narrow spike", "weak"))], 0.3))
    for name, colour, labels, height in groups:
        values = [float(rows[label]["brightest_pixel_fraction"]) for label in labels]
        faint = [float(rows[label]["peak_over_noise"]) < 20 for label in labels]
        for is_faint, fill in ((False, colour), (True, "white")):
            chosen = [v for v, f in zip(values, faint) if f is is_faint]
            ax.plot(chosen, [height * 100] * len(chosen), "o", mec=colour, mfc=fill, ms=4.5,
                    ls="none", label=name if not is_faint else None)
    ax.set_xlabel("concentration $C$")
    ax.set_ylabel("number of lamp lines")
    ax.set_xlim(0, 0.7)
    ax.set_ylim(0.6, 300)
    ax.legend(fontsize=7, frameon=False)
    fig.savefig("paper/figure_concentration.pdf")


def plot_lamp_spot(rows: dict[str, dict[str, str]]) -> None:
    """The HIP 87607 spot and the same position in another star's frame, under the lamp fiber."""
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.3), constrained_layout=True)
    for ax, (label, title) in zip(axes, (("HIP 87607 candidate", "HIP 87607, 2012 October 22"),
                                         ("control HIP 59341", "HIP 59341, 2013 June 1"))):
        row = rows[label]
        raw = raw_frame(raw_id(row["date_obs_utc"]))
        x, y = int(row["raw_x"]), int(row["trace_y"])
        box = raw[x - 25:x + 26, y - 7:y + 24] - np.median(raw)
        ax.imshow(np.clip(box.T, 5, 3000), origin="lower", cmap="viridis", norm=LogNorm(5, 3000))
        ax.set_title(title, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        boxed = {"boxstyle": "round,pad=0.2", "fc": "black", "ec": "none"}
        for text, tip, at in (("candidate", (25, 8), (39, 2)), ("lamp fiber", (25, 23), (26, 15))):
            ax.annotate(text, tip, at, color="white", fontsize=8, bbox=boxed,
                        arrowprops={"arrowstyle": "->", "color": "white"})
    fig.savefig("paper/figure_lamp_spot.pdf")


def main() -> None:
    with Path("reports/gj317_raw_hit_check.csv").open(encoding="utf-8") as handle:
        rows = {row["label"]: row for row in csv.DictReader(handle)}
    plot_spectra()
    plot_cutouts(rows)
    plot_control(rows)
    plot_lamp_spot(rows)


if __name__ == "__main__":
    main()
