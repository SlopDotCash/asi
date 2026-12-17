"""resource_manager surrogate policy_names must fail closed as ValueError."""

from __future__ import annotations

import pytest

from alberta_framework.core.resource_manager import GeneratorMetaResourceManager

pytestmark = pytest.mark.unit


def _manager(policy_names: tuple[str, ...]) -> GeneratorMetaResourceManager:
    return GeneratorMetaResourceManager(
        policy_names=policy_names,
        op_ids=(1,),
        parent_modes=(0,),
        replacement_multipliers=(1.0,),
        promotion_margin_multipliers=(1.0,),
        candidate_min_age_multipliers=(1.0,),
        imprint_scales=(0.0,),
    )


def test_rejects_surrogate_policy_name() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _manager(("bad\ud800",))


def test_ordinary_policy_name_accepted() -> None:
    assert _manager(("safe",)).to_config()["policy_names"] == ["safe"]
