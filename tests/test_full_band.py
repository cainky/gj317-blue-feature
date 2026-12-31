import numpy as np

from gj317_explorer.full_band import local_spike_runs


def test_psf_width_candidate_survives_but_single_pixel_cosmic_is_rejected():
    flux = np.full(400, 100.0)
    flux[150:154] += 80.0
    flux[280] += 200.0

    hits = local_spike_runs(flux)

    assert [(start, stop) for start, stop, _ in hits] == [(150, 154)]


def test_broad_continuum_step_does_not_become_a_narrow_candidate():
    flux = np.full(400, 100.0)
    flux[150:180] += 20.0

    assert local_spike_runs(flux) == []
