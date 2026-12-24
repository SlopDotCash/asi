import pytest

from alberta_framework.utils.timing import Timer


@pytest.mark.parametrize("name", ["a\nb", "a\rb", "a\x1b[31mred", "a\tb", "a\x7fb"])
def test_timer_rejects_control_characters_in_name(name):
    with pytest.raises(ValueError, match="control characters"):
        Timer(name)


def test_timer_revalidates_mutated_name_on_enter():
    timer = Timer("ok", verbose=False)
    timer.name = "ok\nforged completed in 0.00s"
    with pytest.raises(ValueError, match="control characters"):
        timer.__enter__()


def test_timer_accepts_plain_name():
    assert Timer("Training loop", verbose=False).name == "Training loop"
