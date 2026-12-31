import pytest

from gj317_explorer.frames import (
    barycentric_wavelength_from_topocentric,
    topocentric_wavelength_from_barycentric,
)
from gj317_explorer.fiber_audit import harps_physical_order_number


def test_reverse_transform_shifts_negative_berv_redward():
    paper_topocentric = topocentric_wavelength_from_barycentric(4662.77, -17.533)
    header_topocentric = topocentric_wavelength_from_barycentric(4662.77, -19.6278039607114)

    assert paper_topocentric == pytest.approx(4663.0427, abs=0.0001)
    assert header_topocentric == pytest.approx(4663.0753, abs=0.0001)
    assert header_topocentric - paper_topocentric == pytest.approx(0.0326, abs=0.0001)
    assert barycentric_wavelength_from_topocentric(header_topocentric, -19.6278039607114) == pytest.approx(4662.77)


def test_zero_berv_is_identity_and_negative_berv_blueshifts_topocentric_light():
    assert topocentric_wavelength_from_barycentric(4662.77, 0.0) == 4662.77
    assert topocentric_wavelength_from_barycentric(4662.77, -10.0) > 4662.77
    assert barycentric_wavelength_from_topocentric(4662.77, -10.0) < 4662.77


def test_fiber_b_airglow_lines_confirm_same_frame_direction_as_candidate():
    berv = -19.6278039607114

    assert barycentric_wavelength_from_topocentric(5577.313580141516, berv) == pytest.approx(5576.94843, abs=0.00001)
    assert barycentric_wavelength_from_topocentric(6300.289896479699, berv) == pytest.approx(6299.87741, abs=0.00001)


def test_harps_order_rows_decrease_from_blue_start_and_skip_detector_gap():
    header = {
        "ESO DRS CAL TH ORDER NBR": 72,
        "ESO DRS CAL TH ORDER START": 161,
        "ESO DRS CAL TH ORDER NBLUE": 46,
        "ESO DRS CAL TH ORDER NGAP": 1,
    }
    assert harps_physical_order_number(0, header) == 161
    assert harps_physical_order_number(30, header) == 131
    assert harps_physical_order_number(45, header) == 116
    assert harps_physical_order_number(46, header) == 114
    assert harps_physical_order_number(71, header) == 89


@pytest.mark.parametrize("wavelength,berv", [(0, 2), (4662.77, 500)])
def test_invalid_inputs_are_rejected(wavelength, berv):
    with pytest.raises(ValueError):
        topocentric_wavelength_from_barycentric(wavelength, berv)
