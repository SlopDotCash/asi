import pytest

from alberta_framework.utils.export import generate_significance_table
from alberta_framework.utils.statistics import SignificanceResult

RESULTS = {
    ("a", "b"): SignificanceResult(
        test_name="ttest", statistic=2.5, p_value=0.01, significant=True,
        alpha=0.05, effect_size=0.8, method_a="a", method_b="b",
    )
}


def test_capitalised_formats_render_like_their_lowercase_spelling():
    assert generate_significance_table(RESULTS, format="LaTeX") == \
        generate_significance_table(RESULTS, format="latex")
    assert generate_significance_table(RESULTS, format="Markdown") == \
        generate_significance_table(RESULTS, format="markdown")
    assert generate_significance_table(RESULTS, format=" LATEX ") == \
        generate_significance_table(RESULTS, format="latex")


def test_an_unknown_format_is_still_refused():
    with pytest.raises(ValueError, match="format must be"):
        generate_significance_table(RESULTS, format="html")
