from gj317_explorer.screening import candidate_rule_passes


def test_published_feature_passes_declared_screen():
    assert candidate_rule_passes(4662.78, 5.21, 0.06)


def test_nearby_2024_feature_fails_amplitude_and_width_screen():
    assert not candidate_rule_passes(4662.80, 4.46, 0.02)


def test_off_wavelength_peak_is_not_a_repeat():
    assert not candidate_rule_passes(4662.83, 8.0, 0.05)
