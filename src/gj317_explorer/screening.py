"""Screening rules for the reported GJ 317 optical feature."""

TARGET_A = 4662.77

def candidate_rule_passes(wavelength_a: float, peak_ratio: float, fwhm_a: float) -> bool:
    """Require wavelength, amplitude, and width to match the declared screen."""
    return abs(wavelength_a - TARGET_A) <= 0.04 and peak_ratio >= 5.0 and 0.03 <= fwhm_a <= 0.08
