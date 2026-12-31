"""Check native HARPS E2DS order wavelengths against the barycentric S1D."""

from __future__ import annotations

import csv
import tarfile
from pathlib import Path

import numpy as np
from astropy.io import fits

from gj317_explorer.fiber_audit import (
    harps_physical_order_number,
    harps_order_wavelength_grid,
    linear_wavelength_grid,
)
from gj317_explorer.frames import (
    EVENT_BARYCENTRIC_A,
    barycentric_wavelength_from_topocentric,
    topocentric_wavelength_from_barycentric,
)

TAR_PATH = Path("data/raw/harps_raw/ADP_2018-04-11T01_01_47_532.tar")
SKY_LINES_TOPO_A = {"OI_5577": 5577.34, "OI_6300": 6300.304}


def read_product(archive: tarfile.TarFile, suffix: str) -> tuple[np.ndarray, dict]:
    matches = [member for member in archive.getmembers() if member.name.endswith(suffix)]
    if len(matches) != 1:
        raise ValueError(f"expected one TAR member ending {suffix}; found {len(matches)}")
    stream = archive.extractfile(matches[0])
    if stream is None:
        raise ValueError(f"could not read {matches[0].name}")
    with fits.open(stream, memmap=False) as hdul:
        return np.asarray(hdul[0].data, dtype=float).copy(), dict(hdul[0].header)


def _containing_orders(wavelength: np.ndarray, center_a: float) -> list[int]:
    return [
        order
        for order, row in enumerate(wavelength)
        if float(np.min(row)) <= center_a <= float(np.max(row))
    ]


def _peak_in_order(wavelength: np.ndarray, flux: np.ndarray, order: int, center_a: float) -> tuple[int, float, float]:
    mask = np.abs(wavelength[order] - center_a) <= 0.20
    if not np.any(mask):
        raise ValueError(f"order {order} does not cover the requested line window")
    indices = np.flatnonzero(mask)
    pixel = int(indices[np.argmax(flux[order, mask])])
    return pixel, float(wavelength[order, pixel]), float(flux[order, pixel])


def main() -> None:
    rows: list[dict] = []
    with tarfile.open(TAR_PATH, "r") as archive:
        for fiber in ("A", "B"):
            e2ds, header = read_product(archive, f"_e2ds_{fiber}.fits")
            s1d, s1d_header = read_product(archive, f"_s1d_{fiber}.fits")
            e2ds_wave = harps_order_wavelength_grid(e2ds.shape, header)
            s1d_wave = linear_wavelength_grid(s1d.size, s1d_header)
            berv = float(header["ESO DRS BERV"])
            if abs(float(s1d_header["ESO DRS BERV"]) - berv) > 1e-8:
                raise ValueError(f"Fiber {fiber} S1D/E2DS BERV headers disagree")

            if fiber == "A":
                lines = {"candidate_4662p77_bary": topocentric_wavelength_from_barycentric(EVENT_BARYCENTRIC_A, berv)}
            else:
                lines = SKY_LINES_TOPO_A

            for label, center_topo in lines.items():
                orders = _containing_orders(e2ds_wave, center_topo)
                if not orders:
                    raise ValueError(f"no Fiber {fiber} E2DS order covers {center_topo:.5f} A")
                for order in orders:
                    pixel, native_peak, peak_flux = _peak_in_order(e2ds_wave, e2ds, order, center_topo)
                    bary_peak = barycentric_wavelength_from_topocentric(native_peak, berv)
                    s1d_center = barycentric_wavelength_from_topocentric(center_topo, berv)
                    s1d_mask = np.abs(s1d_wave - s1d_center) <= 0.25
                    s1d_indices = np.flatnonzero(s1d_mask)
                    s1d_peak = int(s1d_indices[np.argmax(s1d[s1d_mask])])
                    rows.append({
                        "fiber": fiber,
                        "line": label,
                        "expected_topocentric_A": center_topo,
                        "covering_order_rows_zero_based": ",".join(map(str, orders)),
                        "covering_DRS_order_numbers": ",".join(
                            str(harps_physical_order_number(order, header)) for order in orders
                        ),
                        "order_row": order,
                        "DRS_order_number": harps_physical_order_number(order, header),
                        "pixel_zero_based": pixel,
                        "native_E2DS_peak_A": native_peak,
                        "transformed_E2DS_peak_barycentric_A": bary_peak,
                        "E2DS_peak_flux": peak_flux,
                        "S1D_peak_barycentric_A": float(s1d_wave[s1d_peak]),
                        "barycentric_peak_difference_A": bary_peak - float(s1d_wave[s1d_peak]),
                        "BERV_km_s": berv,
                    })

            if fiber == "A":
                for order in (29, 30, 31):
                    rows.append({
                        "fiber": fiber,
                        "line": f"adjacent_order_{order}_coverage",
                        "expected_topocentric_A": topocentric_wavelength_from_barycentric(EVENT_BARYCENTRIC_A, berv),
                        "covering_order_rows_zero_based": "",
                        "covering_DRS_order_numbers": "",
                        "order_row": order,
                        "DRS_order_number": harps_physical_order_number(order, header),
                        "pixel_zero_based": "",
                        "native_E2DS_peak_A": "",
                        "transformed_E2DS_peak_barycentric_A": "",
                        "E2DS_peak_flux": "",
                        "S1D_peak_barycentric_A": "",
                        "barycentric_peak_difference_A": "",
                        "BERV_km_s": berv,
                        "order_min_A": float(e2ds_wave[order].min()),
                        "order_max_A": float(e2ds_wave[order].max()),
                    })

    output = Path("reports/gj317_2018_e2ds_frame_check.csv")
    output.parent.mkdir(exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        if row["line"] in {"candidate_4662p77_bary", "OI_5577", "OI_6300"}:
            print(
                f"{row['fiber']} {row['line']}: E2DS {row['native_E2DS_peak_A']:.5f} A -> "
                f"bary {row['transformed_E2DS_peak_barycentric_A']:.5f} A; "
                f"S1D peak {row['S1D_peak_barycentric_A']:.5f} A; order {row['DRS_order_number']} pixel {row['pixel_zero_based']}"
            )
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
