"""Hostile owner/state identities for save_state_builder_checkpoint."""

from __future__ import annotations

import pytest

from alberta_framework.core import state_builder as sb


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
def test_save_rejects_hostile_builder_identity(hostile, tmp_path) -> None:
    with pytest.raises(TypeError, match=r"builder must be an exact IdentityStateBuilder"):
        sb.save_state_builder_checkpoint(hostile, None, tmp_path / "ckpt")
    assert not (tmp_path / "ckpt").exists()


def test_save_rejects_builder_subclass_identity(tmp_path) -> None:
    class _Subclass(sb.IdentityStateBuilder):
        pass

    subclass = _Subclass.__new__(_Subclass)
    with pytest.raises(TypeError, match=r"builder must be an exact IdentityStateBuilder"):
        sb.save_state_builder_checkpoint(subclass, None, tmp_path / "ckpt")


@pytest.mark.parametrize("hostile", [None, 5, "state", {}])
def test_save_rejects_hostile_state_identity(hostile, tmp_path) -> None:
    owner = sb.IdentityStateBuilder.__new__(sb.IdentityStateBuilder)
    with pytest.raises(TypeError, match=r"state must be an exact IdentityStateBuilderState"):
        sb.save_state_builder_checkpoint(owner, hostile, tmp_path / "ckpt")
    assert not (tmp_path / "ckpt").exists()


def test_valid_identity_builder_checkpoint_still_saves(tmp_path) -> None:
    import jax.random as jr

    builder = sb.IdentityStateBuilder(sb.IdentityStateBuilderConfig(observation_dim=2))
    path = tmp_path / "identity"
    sb.save_state_builder_checkpoint(builder, builder.init(jr.key(0)), path)
    assert path.exists()
