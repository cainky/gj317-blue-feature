"""Small measurements for the extracted HARPS A/B fiber spectra."""

from __future__ import annotations

import numpy as np


def linear_wavelength_grid(length: int, header: dict) -> np.ndarray:
    """Build the wavelength vector from a linear FITS WCS header."""
    if length <= 0:
        raise ValueError("spectrum must contain at least one pixel")
    crval = float(header["CRVAL1"])
    crpix = float(header.get("CRPIX1", 1.0))
    cdelt = float(header["CDELT1"])
    if not np.isfinite([crval, crpix, cdelt]).all() or cdelt == 0:
        raise ValueError("invalid linear wavelength WCS")
    return crval + (np.arange(length, dtype=float) + 1.0 - crpix) * cdelt


def harps_order_wavelength_grid(flux_shape: tuple[int, int], header: dict) -> np.ndarray:
    """Evaluate the HARPS DRS cubic wavelength solution for every E2DS pixel."""
    order_count, pixel_count = flux_shape
    degree = int(header["ESO DRS CAL TH DEG LL"])
    if order_count <= 0 or pixel_count <= 0 or degree < 0:
        raise ValueError("invalid E2DS shape or wavelength-solution degree")
    coefficient_count = order_count * (degree + 1)
    try:
        coefficients = np.array(
            [float(header[f"ESO DRS CAL TH COEFF LL{i}"]) for i in range(coefficient_count)],
            dtype=float,
        ).reshape(order_count, degree + 1)
    except KeyError as error:
        raise ValueError("E2DS header has an incomplete HARPS wavelength solution") from error
    pixels = np.arange(pixel_count, dtype=float)
    wavelength = np.zeros((order_count, pixel_count), dtype=float)
    for power in range(degree + 1):
        wavelength += coefficients[:, power, None] * pixels[None, :] ** power
    return wavelength


def harps_order_trace_center(order_index: int, pixels: np.ndarray, header: dict) -> np.ndarray:
    """Evaluate the HARPS DRS cross-dispersion center polynomial for one order."""
    degree = int(header["ESO DRS CAL LOC DEG CTR"])
    order_count = int(header["ESO DRS CAL LOC NBO"])
    if degree < 0 or not 0 <= order_index < order_count:
        raise ValueError("invalid order index or trace-polynomial degree")
    start = order_index * (degree + 1)
    try:
        coefficients = np.array(
            [float(header[f"ESO DRS CAL LOC CTR{start + power}"]) for power in range(degree + 1)],
            dtype=float,
        )
    except KeyError as error:
        raise ValueError("E2DS header has an incomplete HARPS order-trace solution") from error
    return np.polynomial.polynomial.polyval(np.asarray(pixels, dtype=float), coefficients)


def harps_physical_order_number(order_index: int, header: dict) -> int:
    """Map an E2DS array row to physical order m, accounting for the CCD gap.

    ``CAL TH ORDER START`` is the number of the first (bluest) order. E2DS
    rows run from blue to red, so the order number decreases with row index;
    rows after the blue CCD skip the unobserved orders in the inter-chip gap.
    """
    order_count = int(header["ESO DRS CAL TH ORDER NBR"])
    first_blue = int(header["ESO DRS CAL TH ORDER START"])
    blue_count = int(header["ESO DRS CAL TH ORDER NBLUE"])
    gap_count = int(header["ESO DRS CAL TH ORDER NGAP"])
    if not 0 <= order_index < order_count:
        raise ValueError("order_index is outside the E2DS order rows")
    skipped = gap_count if order_index >= blue_count else 0
    return first_blue - order_index - skipped


def harps_raw_order_center_for_e2ds_pixel(order_index: int, e2ds_pixel: int, header: dict) -> float:
    """Evaluate the embedded raw cross-dispersion trace at one E2DS wavelength pixel."""
    return float(harps_order_trace_center(order_index, np.array([e2ds_pixel]), header)[0])


def local_line_contrast(
    wavelength: np.ndarray,
    flux: np.ndarray,
    center_a: float,
    *,
    peak_half_width_a: float = 0.25,
    side_inner_a: float = 0.30,
    side_outer_a: float = 0.80,
) -> dict[str, float]:
    """Return peak wavelength and a robust local contrast (not a line SNR)."""
    wave = np.asarray(wavelength, dtype=float)
    values = np.asarray(flux, dtype=float)
    if wave.ndim != 1 or values.ndim != 1 or wave.shape != values.shape:
        raise ValueError("wavelength and flux must be same-shape 1D arrays")
    if not np.isfinite(center_a):
        raise ValueError("center_a must be finite")
    peak_mask = np.isfinite(wave) & np.isfinite(values) & (np.abs(wave - center_a) <= peak_half_width_a)
    side_mask = np.isfinite(wave) & np.isfinite(values) & (np.abs(wave - center_a) >= side_inner_a) & (
        np.abs(wave - center_a) <= side_outer_a
    )
    if not np.any(peak_mask) or np.count_nonzero(side_mask) < 5:
        raise ValueError("spectrum does not cover the requested peak and sideband windows")
    side = values[side_mask]
    baseline = float(np.median(side))
    mad_sigma = float(1.4826 * np.median(np.abs(side - baseline)))
    candidates = np.flatnonzero(peak_mask)
    peak_index = candidates[int(np.argmax(values[peak_mask]))]
    peak_flux = float(values[peak_index])
    contrast = (peak_flux - baseline) / mad_sigma if mad_sigma > 0 else float("nan")
    return {
        "peak_wavelength_A": float(wave[peak_index]),
        "peak_flux": peak_flux,
        "sideband_median_flux": baseline,
        "sideband_MAD_sigma": mad_sigma,
        "local_robust_contrast": float(contrast),
    }
