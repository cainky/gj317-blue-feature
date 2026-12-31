"""Reference-frame calculations for the 2018 HARPS candidate."""

from __future__ import annotations

import astropy.units as u
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.time import Time

C_KMS = 299_792.458
EVENT_BARYCENTRIC_A = 4662.77
PAPER_BERV_KMS = -17.533
PAPER_TOPOCENTRIC_A = 4662.49


def _doppler_factor(berv_kms: float) -> float:
    if not (-100.0 < berv_kms < 100.0):
        raise ValueError("BERV must be plausible in km/s")
    factor = 1.0 + berv_kms / C_KMS
    if factor <= 0:
        raise ValueError("BERV gives a nonphysical wavelength factor")
    return factor


def topocentric_wavelength_from_barycentric(wavelength_a: float, berv_kms: float) -> float:
    """Invert the HARPS convention lambda_bary=lambda_topo*(1+BERV/c)."""
    if wavelength_a <= 0:
        raise ValueError("wavelength must be positive and BERV must be plausible in km/s")
    return wavelength_a / _doppler_factor(berv_kms)


def barycentric_wavelength_from_topocentric(wavelength_a: float, berv_kms: float) -> float:
    """Apply the HARPS convention lambda_bary=lambda_topo*(1+BERV/c)."""
    if wavelength_a <= 0:
        raise ValueError("wavelength must be positive and BERV must be plausible in km/s")
    return wavelength_a * _doppler_factor(berv_kms)


def astropy_mid_exposure_berv_kms(
    header: dict,
    *,
    longitude_deg: float = -70.7380,
    latitude_deg: float = -29.2563,
    elevation_m: float = 2400.0,
) -> float:
    """Independently calculate the barycentric correction at exposure midpoint."""
    observation_time = Time(str(header["DATE-OBS"]), format="isot", scale="utc")
    exposure_seconds = float(header["EXPTIME"])
    if exposure_seconds <= 0:
        raise ValueError("EXPTIME must be positive")
    midpoint = observation_time + (exposure_seconds / 2.0) * u.s
    target = SkyCoord(
        ra=float(header["RA"]) * u.deg,
        dec=float(header["DEC"]) * u.deg,
        frame="fk5",
        equinox="J2000",
    )
    site = EarthLocation.from_geodetic(
        lon=longitude_deg * u.deg,
        lat=latitude_deg * u.deg,
        height=elevation_m * u.m,
    )
    return float(target.radial_velocity_correction("barycentric", obstime=midpoint, location=site).to_value(u.km / u.s))
