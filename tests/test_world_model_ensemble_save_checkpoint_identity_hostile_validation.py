"""Hostile owner/state identities for save_world_model_ensemble_checkpoint."""

from __future__ import annotations

import pytest

from alberta_framework.core import world_model_ensemble as wm


class _FakeDuck:
    """Duck-typed impostor: every validity/config hook claims success."""

    def validate_state(self, state) -> None:
        return None

    def _checkpoint_state_valid(self, state) -> bool:
        return True

    def state_valid(self, state) -> bool:
        return True

    def to_config(self) -> dict:
        return {"fake": 1}

    def resource_budget(self, *args):
        class _Budget:
            def to_config(self) -> dict:
                return {}

        return _Budget()


@pytest.mark.parametrize("hostile", [None, 5, "owner", {}, _FakeDuck()])
def test_save_rejects_hostile_ensemble_identity(hostile, tmp_path) -> None:
    with pytest.raises(TypeError, match=r"ensemble must be an exact"):
        wm.save_world_model_ensemble_checkpoint(hostile, None, tmp_path / "ckpt")
    assert not (tmp_path / "ckpt").exists()


def test_save_rejects_ensemble_subclass_identity(tmp_path) -> None:
    class _Subclass(wm.WorldModelEnsemble):
        pass

    subclass = _Subclass.__new__(_Subclass)
    with pytest.raises(TypeError, match=r"ensemble must be an exact"):
        wm.save_world_model_ensemble_checkpoint(subclass, None, tmp_path / "ckpt")


@pytest.mark.parametrize("hostile", [None, 5, "state", {}])
def test_save_rejects_hostile_state_identity(hostile, tmp_path) -> None:
    owner = wm.WorldModelEnsemble.__new__(wm.WorldModelEnsemble)
    with pytest.raises(TypeError, match=r"state must be an exact"):
        wm.save_world_model_ensemble_checkpoint(owner, hostile, tmp_path / "ckpt")
    assert not (tmp_path / "ckpt").exists()
