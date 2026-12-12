"""Hostile state identities for save_prototype_feature_lifecycle_checkpoint."""

from __future__ import annotations

import pytest

from alberta_framework.core import prototype_feature_lifecycle as mod


@pytest.mark.parametrize("hostile", [None, 5, "state", {}])
def test_save_rejects_hostile_state_identity(hostile, tmp_path) -> None:
    lifecycle = mod.PrototypeFeatureLifecycle.__new__(mod.PrototypeFeatureLifecycle)
    with pytest.raises(TypeError, match=r"state must be an exact"):
        mod.save_prototype_feature_lifecycle_checkpoint(
            lifecycle, hostile, tmp_path / "ckpt"
        )
    assert not (tmp_path / "ckpt").exists()
