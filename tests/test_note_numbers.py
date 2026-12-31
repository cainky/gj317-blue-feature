"""Each result quoted in the note, rebuilt from the committed result files."""

from __future__ import annotations

import csv
from pathlib import Path

NOTE = Path("paper/gj317_blue_feature_note.tex")


def rows(name: str) -> list[dict[str, str]]:
    with Path("reports", name).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def quoted_claims() -> list[str]:
    hit = {r["label"]: r for r in rows("gj317_raw_hit_check.csv")}
    percent = {k: round(100 * float(r["brightest_pixel_fraction"])) for k, r in hit.items()}
    event, cd = hit["April 2018 event"], hit["CD-31 2415 candidate"]
    spot, other = hit["HIP 87607 candidate"], hit["control HIP 59341"]

    six = [percent[k] for k in percent if k.startswith(("look-alike", "narrow spike"))]
    controls = [percent[k] for k in percent if k.startswith("control")]
    lamp = rows("gj317_lamp_spot_check.csv")
    on = [float(r["spot_snr"]) > 5 for r in lamp if r["lamp_on"] == "True"]
    off = [float(r["spot_snr"]) > 5 for r in lamp if r["lamp_on"] == "False"]
    assert len(six) == 6 and len(controls) == 4 and all(on) and not any(off)

    signals = ("April 2018 event", "CD-31 2415 candidate", "HIP 87607 candidate", "control HIP 59341",
               "control GJ 4291", "HD 96673 signal", "HIP 87607 3784 signal", "control HIP 87607 5454",
               "control HD 127423")
    table = [
        f"& {int(r['trace_y']) + 1} & {int(r['raw_x']) + 1} & {r['brightest_pixel_excess_adu']} & "
        f"{float(r['peak_over_noise']):.0f} & {float(r['brightest_pixel_fraction']):.2f} &"
        for r in (hit[k] for k in signals)
    ]
    spikes = [
        f"{r['brightest_pixel_excess_adu']} & {float(r['peak_over_noise']):.0f} & "
        f"{float(r['brightest_pixel_fraction']):.2f} "
        for k, r in hit.items() if k.startswith(("look-alike", "narrow spike", "weak"))
    ]
    exposures = [f"& {r['obs_id'][6:25]} & {'lamp' if r['lamp_on'] == 'True' else 'dark'} &" for r in lamp]
    strengths = [round(float(r["spot_snr"])) for r in lamp if r["lamp_on"] == "True"]

    return table + spikes + exposures + [
        rf"$C={percent['April 2018 event'] / 100:.2f}$ and {percent['CD-31 2415 candidate'] / 100:.2f}",
        f"{event['brightest_pixel_excess_adu']}~ADU above background",
        f"{cd['brightest_pixel_excess_adu']}~ADU above background",
        f"only {spot['brightest_pixel_excess_adu']}~ADU",
        f"$X={int(spot['trace_y']) + 1}$",
        f"$Y={int(other['raw_x']) + 1}$--{int(spot['raw_x']) + 1}",
        f"{spot['observatory_wavelength_A']} and {float(other['observatory_wavelength_A']):.3f}",
        f"all {len(on)} with the ThAr lamp lit",
        f"none of {len(off)} with that fiber dark",
        rf"at ${min(strengths)}$--${max(strengths)}\\,\\sigma$".replace("\\\\", "\\"),
        f"$C={min(controls) / 100:.2f}$--{max(controls) / 100:.2f}",
        f"with $C={percent['HD 96673 signal'] / 100:.2f}$ and {percent['HIP 87607 3784 signal'] / 100:.2f}",
        f"({min(six) / 100:.2f}--{max(six) / 100:.2f} in one pixel)",
        f"give {float(event['observatory_wavelength_A']) - 0.005:.2f}",
    ]


def test_note_counts_the_other_lamp_exposures() -> None:
    other = rows("gj317_lamp_spot_check_other.csv")
    bright = [float(r["spot_snr"]) for r in other if int(r["lamp_fiber_peak_adu"]) > 1000]
    off = [float(r["spot_snr"]) for r in other if int(r["lamp_fiber_peak_adu"]) < 100 and r["obs_id"] >= "HARPS.2006"]
    weak = [float(r["spot_snr"]) for r in other if 100 <= int(r["lamp_fiber_peak_adu"]) < 700]

    assert all(v > 5 for v in bright) and all(v < 5 for v in off + weak)
    note = NOTE.read_text(encoding="utf-8")
    assert f"the {len(other)} other science exposures" in note and len(bright) == 2


def test_note_counts_lines_as_strong_as_the_candidate() -> None:
    wide = [r for r in rows("gj317_spike_base_rate.csv") if r["width_class"] == "screen_width"]
    note = NOTE.read_text(encoding="utf-8")

    assert f"in {len({r['dpid'] for r in wide})} of the 158 spectra ({len(wide)} lines in total" in note


def test_note_quotes_the_committed_results() -> None:
    note = NOTE.read_text(encoding="utf-8")

    assert [claim for claim in quoted_claims() if claim not in note] == []
