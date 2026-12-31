# HARPS extraction mapping validation

## Question

Does the raw-to-order mapping used for the April 2018 blue feature reproduce an ordinary stellar spectrum, and does a fresh reduction of the GJ 317 raw frame retain the feature?

## Reduction

I ran ESO's public HARPS pipeline recipes 3.6.0 with EsoRex 3.13.11 in a temporary WSL prefix. The archived ESO products report DRS 3.8, so this is a separate reduction check rather than an exact rerun of the historical software.

- Control: HD 106290, raw exposure 2018-04-10 03:47:37.538 UTC.
- Event: GJ 317, raw exposure 2018-04-10 03:25:08.275 UTC.
- `espdr_orderdef` used the 2018-04-09 20:55:04.557 and 20:56:06.470 TUN frames.
- `espdr_mflat` used ten dual-fiber TUN frames: five from 13:53:52.763–13:57:37.013 UTC and five from 20:57:11.744–21:00:55.012 UTC.
- `espdr_sci_red` used Horne extraction. The static instrument/wavelength configuration was HARPS15 (2015); hot- and bad-pixel masks were the 2023-11-15 files. The recipe used overscan bias correction, without a same-night master-bias residual or master-dark product. It emitted a warning that dark read-noise was set to zero.
- A second event reduction enabled the recipe's LA Cosmic detector-cleaning switch with its defaults.

The archived E2DS arrays have 72 order rows; the public 3.6.0 S2D arrays have 71. For comparison, each row was divided by its 101-pixel running median (nearest-value edge padding; `scripts/drs36_mapping_metrics.py` recomputes the CSV). Correlations below use the same dispersion-pixel indices without a shift.

## Results

| Comparison | Correct row mapping | Deliberately wrong same-number row |
|---|---:|---:|
| HD 106290, archived E2DS row 30 vs. DRS 3.6.0 S2D row 29 | 0.984 | 0.019 |
| HD 106290, archived E2DS row 44 vs. DRS 3.6.0 S2D row 43 | 0.993 | 0.030 |

This verifies both the one-row order offset and the dispersion-pixel direction on a bright same-night star. The wrong-row control shows that the high correlations do not follow from the broad continuum alone.

For GJ 317, archived E2DS row 30 and DRS 3.6.0 S2D row 29 correlate at 0.996 across pixels 1278–1297 around the feature. The peak-to-sideband ratio at pixel 1287 is 4.08 in archived E2DS and 4.49 in the fresh Horne extraction; the maximum over pixels 1280–1294 is 4.52. With sky subtraction it remains 4.22. Enabling LA Cosmic changes the central ratio to 4.24 and leaves a 4.44 maximum; it does not erase the feature.

The DRS 3.6.0 wavelength product assigns pixel 1287 to 4664.081 Å, about 1.00 Å redder than the historical E2DS solution. Because the fresh reduction used the public 2015 static wavelength matrix rather than the 2018 DRS 3.8 calibration products, this comparison validates pixel/order mapping and feature morphology, not the absolute wavelength.

## Interpretation and limits

The re-reduction shows that the extracted feature is reproducible from the same raw pixels. It does not show that the feature is light: the raw frame has a single very bright pixel there, which optimal extraction largely rejects (`scripts/raw_hit_check.py`, `scripts/raw_mapping_check.py`). The 3.6.0 recipes with static calibrations are not an exact rerun of DRS 3.8.

The plotted comparison is [gj317_drs36_mapping_validation.png](gj317_drs36_mapping_validation.png); all numerical values are in [gj317_drs36_mapping_validation.csv](gj317_drs36_mapping_validation.csv). Raw science and TUN product IDs and calibration timestamps are listed in `data/archive/gj317_drs36_mapping_inputs.csv`; the archived E2DS control and event progenitor IDs are also recorded in the existing archive manifests. Large raw FITS products are not bundled.
