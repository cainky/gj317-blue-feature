import pytest

from gj317_explorer.berv_audit import audit_conversion


@pytest.mark.parametrize("bary,berv,reported", [
    (3931.24, -15.983, 3931.03),
    (4662.77, -17.533, 4662.49),
    (3784.09, -23.949, 3783.78),
    (3841.74, 20.089, 3841.997),
])
def test_table5_printed_values_match_multiplication_not_inverse(bary, berv, reported):
    result = audit_conversion(bary, berv, reported)

    assert abs(result["reported_minus_multiply_a"]) < 0.01
    assert abs(result["reported_minus_inverse_a"]) > 0.1


def test_berv_audit_rejects_nonpositive_doppler_factor():
    with pytest.raises(ValueError, match="nonpositive Doppler factor"):
        audit_conversion(4000.0, -299_792.458, 4000.0)
