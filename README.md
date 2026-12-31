# Raw-pixel check of three HARPS optical SETI candidates

Fields & Goodman ([arXiv:2508.08628](https://arxiv.org/abs/2508.08628)) searched HARPS spectra of 2821 stars for narrow laser-like emission and kept three final candidates. This repository looks at the raw detector pixels behind them.

| Candidate | Cause | Evidence |
|---|---|---|
| GJ 317, 4662.77 Å | Cosmic-ray hit | One pixel holds 61% of the excess in a 5×5 box |
| CD-31 2415, 3931.24 Å | Cosmic-ray hit | 63% in one pixel |
| HIP 87607, 4042.74 Å | ThAr calibration-lamp bleed-through | Same detector spot in 8 of 8 lamp-on exposures of other stars, 0 of 4 lamp-off |

For comparison, ThAr lamp lines seen through the same spectrograph have a median of 8% in one pixel and a 99th percentile of 9–10%.

![Raw pixels of a lamp line and the nine survey candidates](reports/gj317_raw_hits.png)

The paper is in [paper/](paper/gj317_blue_feature_note.pdf), archived at [doi.org/10.5281/zenodo.25781678](https://doi.org/10.5281/zenodo.25781678).

## Why an extracted spectrum can mislead

Optimal extraction with cosmic-ray rejection removes the brightest pixels of a hit and keeps the wings. In the GJ 317 exposure that leaves a soft bump about as wide as a real emission line, while the raw frame holds 26 times more excess. A width test on the extracted spectrum does not reject it.

## Reproduce

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/). The scripts download about 1.4 GB of public ESO data into `data/raw/`.

```sh
uv sync
uv run python scripts/fetch_paper_inputs.py
uv run python scripts/raw_hit_check.py
uv run python scripts/raw_mapping_check.py
uv run python scripts/lamp_spot_check.py
uv run python scripts/plot_raw_hits.py
uv run python scripts/verify_event_berv.py
uv run python scripts/audit_published_berv_table.py
uv run python scripts/recurrence_check.py
uv run python scripts/full_band_scan.py
uv run python scripts/spike_base_rate.py
uv run pytest
```

| Script | What it answers |
|---|---|
| `raw_hit_check.py` | Is each signal a particle hit or light? |
| `raw_mapping_check.py` | Which raw column holds an extracted pixel (FITS `Y = 4096 - pixel`), and how much charge extraction drops |
| `lamp_spot_check.py` | Does the HIP 87607 spot follow the calibration lamp? |
| `verify_event_berv.py`, `audit_published_berv_table.py` | Observatory-frame wavelengths |
| `recurrence_check.py` | Does the GJ 317 feature repeat in 158 spectra? |
| `full_band_scan.py`, `spike_base_rate.py` | How common are similar spikes? These picked the look-alikes tested. |

`drs36_mapping_metrics.py` also needs outputs of the ESO HARPS 3.6.0 pipeline; see [the extraction report](reports/gj317_drs36_mapping_validation.md).

## Coordinates

The CSV files give zero-based array indices: `raw_x` runs along the dispersion (FITS `Y - 1`) and `trace_y` across it (FITS `X - 1`). The paper quotes one-based FITS pixels.

## Limits

The one-pixel test was devised after inspecting the GJ 317 pixels. Features peaking below 20 times the background scatter are left unclassified. The optical path by which lamp light reaches the HIP 87607 spot is not established.

## Data and license

Data come from the [ESO Science Archive Facility](https://archive.eso.org). Code is under the [GNU Affero General Public License v3.0 or later](LICENSE), which does not cover third-party data or the manuscript in `paper/`.
