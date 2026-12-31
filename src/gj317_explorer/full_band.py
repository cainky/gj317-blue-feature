"""Local-contrast narrow emission screening for HARPS 1D spectra."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter, uniform_filter


def local_spike_runs(
    flux: np.ndarray,
    *,
    sigma: float = 3.5,
    window: int = 101,
    min_pixels: int = 4,
    max_pixels: int = 8,
) -> list[tuple[int, int, float]]:
    """Return [start, stop) runs above median + sigma*local_std.

    The definition follows Fields & Goodman (2025)'s public screening code.
    Width limits reject single-pixel cosmic-ray-like events; this is a screen,
    not a calibrated false-alarm probability or an artifact classification.
    """
    values = np.asarray(flux, dtype=float)
    if values.ndim != 1 or window < 3 or window % 2 != 1:
        raise ValueError("flux must be 1D and window must be an odd integer >= 3")
    if not (1 <= min_pixels <= max_pixels):
        raise ValueError("pixel run limits must be positive and ordered")
    finite = np.isfinite(values)
    if not finite.all():
        raise ValueError("flux contains non-finite values")
    center = median_filter(values, size=window, mode="nearest")
    mean = uniform_filter(values, size=window, mode="nearest")
    mean_sq = uniform_filter(values * values, size=window, mode="nearest")
    local_std = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))
    above = values >= center + sigma * local_std
    padded = np.r_[False, above, False].astype(np.int8)
    edges = np.diff(padded)
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)
    result = []
    for start, stop in zip(starts, stops, strict=True):
        width = int(stop - start)
        if min_pixels <= width <= max_pixels:
            peak = float(np.max((values - center)[start:stop]))
            result.append((int(start), int(stop), peak))
    return result
