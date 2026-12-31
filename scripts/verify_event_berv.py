"""Compare paper, ESO-header, and independently computed BERV values."""

from __future__ import annotations

import csv
import tarfile
from pathlib import Path

from astropy.io import fits

from gj317_explorer.frames import (
    EVENT_BARYCENTRIC_A,
    PAPER_BERV_KMS,
    PAPER_TOPOCENTRIC_A,
    astropy_mid_exposure_berv_kms,
    barycentric_wavelength_from_topocentric,
    topocentric_wavelength_from_barycentric,
)

TAR_PATH = Path("data/raw/harps_raw/ADP_2018-04-11T01_01_47_532.tar")
EVENT_E2DS_PEAK_BARY_A = 4662.775560240185


def read_target_header(tar_path: Path) -> dict:
    with tarfile.open(tar_path, "r") as archive:
        matches = [member for member in archive.getmembers() if member.name.endswith("_e2ds_A.fits")]
        if len(matches) != 1:
            raise ValueError(f"expected one target E2DS product, found {len(matches)}")
        stream = archive.extractfile(matches[0])
        if stream is None:
            raise ValueError("could not read target E2DS header")
        with fits.open(stream, memmap=False) as hdul:
            return dict(hdul[0].header)


def main() -> None:
    header = read_target_header(TAR_PATH)
    archive_berv = float(header["ESO DRS BERV"])
    independent_berv = astropy_mid_exposure_berv_kms(header)
    rows = [
        {
            "source": "Fields & Goodman Table 5",
            "berv_kms": PAPER_BERV_KMS,
            "topocentric_lambda_from_4662p77_A": topocentric_wavelength_from_barycentric(
                EVENT_BARYCENTRIC_A, PAPER_BERV_KMS
            ),
            "topocentric_lambda_from_e2ds_peak_A": topocentric_wavelength_from_barycentric(
                EVENT_E2DS_PEAK_BARY_A, PAPER_BERV_KMS
            ),
            "reported_topocentric_lambda_A": PAPER_TOPOCENTRIC_A,
            "barycentric_lambda_from_reported_topocentric_A": barycentric_wavelength_from_topocentric(
                PAPER_TOPOCENTRIC_A, PAPER_BERV_KMS
            ),
        },
        {
            "source": "ESO E2DS header",
            "berv_kms": archive_berv,
            "topocentric_lambda_from_4662p77_A": topocentric_wavelength_from_barycentric(
                EVENT_BARYCENTRIC_A, archive_berv
            ),
            "topocentric_lambda_from_e2ds_peak_A": topocentric_wavelength_from_barycentric(
                EVENT_E2DS_PEAK_BARY_A, archive_berv
            ),
            "reported_topocentric_lambda_A": "",
            "barycentric_lambda_from_reported_topocentric_A": "",
        },
        {
            "source": "Astropy midpoint calculation",
            "berv_kms": independent_berv,
            "topocentric_lambda_from_4662p77_A": topocentric_wavelength_from_barycentric(
                EVENT_BARYCENTRIC_A, independent_berv
            ),
            "reported_topocentric_lambda_A": "",
            "barycentric_lambda_from_reported_topocentric_A": "",
        },
    ]
    output = Path("reports/gj317_2018_berv_check.csv")
    output.parent.mkdir(exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"ESO header BERV: {archive_berv:.6f} km/s")
    print(f"Astropy midpoint BERV: {independent_berv:.6f} km/s")
    print(f"Difference: {archive_berv - independent_berv:+.6f} km/s")
    print(f"Paper value differs from ESO header by {PAPER_BERV_KMS - archive_berv:+.6f} km/s")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
