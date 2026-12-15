"""Evidence manifest blank exact text."""

from __future__ import annotations

import pytest

from alberta_framework.evaluation.evidence_manifest import _require_exact_text


def test_a_blank_text_is_refused() -> None:
    for value in ("", " ", "\t"):
        with pytest.raises(ValueError, match="limitations"):
            _require_exact_text("limitations", value)
    assert _require_exact_text("limitations", "development only") == "development only"
