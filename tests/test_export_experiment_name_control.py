import pytest

from alberta_framework.utils.export import _require_filename_component


@pytest.mark.parametrize("name", ["a\nb", "a\rb", "a\tb", "a\x7fb", "a\x85b"])
def test_a_control_character_name_is_refused(name):
    with pytest.raises(ValueError, match="experiment_name"):
        _require_filename_component(name)


def test_a_plain_name_is_kept():
    assert _require_filename_component("run-1") == "run-1"
