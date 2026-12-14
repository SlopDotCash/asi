from alberta_framework._strict_json import _exact_json_equal


def test_negative_zero_is_not_exact_equal_to_zero():
    assert _exact_json_equal({"x": -0.0}, {"x": 0.0}) is False
    assert _exact_json_equal({"x": -0.0}, {"x": -0.0}) is True
    assert _exact_json_equal({"x": 0.0}, {"x": 0.0}) is True
