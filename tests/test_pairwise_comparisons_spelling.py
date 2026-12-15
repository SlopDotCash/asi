import pytest

from alberta_framework.utils.statistics import pairwise_comparisons


def test_capitalised_test_and_correction_are_read_as_named():
    assert pairwise_comparisons({}, test="TTest", correction="Holm") == {}
    assert pairwise_comparisons({}, test=" Mann_Whitney ", correction="BONFERRONI") == {}
    assert pairwise_comparisons({}, test="Wilcoxon", correction="holm") == {}


def test_an_unknown_test_or_correction_is_still_refused():
    with pytest.raises(ValueError, match="Unknown test"):
        pairwise_comparisons({}, test="anova")
    with pytest.raises(ValueError, match="Unknown correction"):
        pairwise_comparisons({}, correction="fdr")
