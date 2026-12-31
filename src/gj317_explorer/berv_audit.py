"""Audit printed barycentric-to-observatory wavelength conversions."""

from __future__ import annotations

from math import isfinite

C_KMS = 299_792.458


def audit_conversion(wavelength_bary_a: float, berv_kms: float,
                     wavelength_reported_a: float) -> dict[str, float]:
    """Compare the forward and inverse first-order wavelength transforms.

    Under the convention used in the HARPS FITS products,
    lambda_bary = lambda_topocentric * (1 + BERV/c). Recovering a
    topocentric wavelength therefore requires division.
    """
    if not all(isfinite(value) for value in
               (wavelength_bary_a, berv_kms, wavelength_reported_a)):
        raise ValueError("inputs must be finite")
    if wavelength_bary_a <= 0 or wavelength_reported_a <= 0:
        raise ValueError("wavelengths must be positive and inputs finite")
    factor = 1.0 + berv_kms / C_KMS
    if factor <= 0:
        raise ValueError("BERV gives a nonpositive Doppler factor")
    multiplied = wavelength_bary_a * factor
    inverted = wavelength_bary_a / factor
    return {
        "lambda_multiply_a": multiplied,
        "lambda_inverse_a": inverted,
        "reported_minus_multiply_a": wavelength_reported_a - multiplied,
        "reported_minus_inverse_a": wavelength_reported_a - inverted,
    }
