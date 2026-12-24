"""Hostile owner/state identities for save_model_replay_rehearsal_checkpoint."""

from __future__ import annotations

import pytest

from alberta_framework.core import model_replay_rehearsal as mr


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
def test_save_rejects_hostile_composer_identity(hostile, tmp_path) -> None:
    with pytest.raises(TypeError, match=r"composer must be an exact"):
        mr.save_model_replay_rehearsal_checkpoint(hostile, None, tmp_path / "ckpt")
    assert not (tmp_path / "ckpt").exists()


def test_save_rejects_composer_subclass_identity(tmp_path) -> None:
    class _Subclass(mr.ModelReplayRehearsal):
        pass

    subclass = _Subclass.__new__(_Subclass)
    with pytest.raises(TypeError, match=r"composer must be an exact"):
        mr.save_model_replay_rehearsal_checkpoint(subclass, None, tmp_path / "ckpt")


@pytest.mark.parametrize("hostile", [None, 5, "state", {}])
def test_save_rejects_hostile_state_identity(hostile, tmp_path) -> None:
    owner = mr.ModelReplayRehearsal.__new__(mr.ModelReplayRehearsal)
    with pytest.raises(TypeError, match=r"state must be an exact"):
        mr.save_model_replay_rehearsal_checkpoint(owner, hostile, tmp_path / "ckpt")
    assert not (tmp_path / "ckpt").exists()
