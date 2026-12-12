"""Hostile container/identity inputs to reference-agent host constructors."""

from __future__ import annotations

import pytest

from alberta_framework.reference_agent import (
    REFERENCE_AGENT_MANIFEST_SCHEMA,
    AgentCapabilities,
    AgentManifest,
    SpaceSpec,
)


@pytest.mark.parametrize(
    "shape",
    [
        {2: "x", 3: "y"},
        b"\x02\x03",
        {2, 3},
        "23",
        range(2, 4),
        None,
        5,
    ],
)
def test_box_shape_requires_exact_list_or_tuple(shape: object) -> None:
    with pytest.raises(ValueError, match="shape"):
        SpaceSpec.box(
            shape=shape,  # type: ignore[arg-type]
            dtype="float32",
            low=None,
            high=None,
            semantic_id="obs",
        )


def test_box_shape_list_and_tuple_still_work() -> None:
    for shape in [(2, 3), [2, 3]]:
        spec = SpaceSpec.box(
            shape=shape,  # type: ignore[arg-type]
            dtype="float32",
            low=None,
            high=None,
            semantic_id="obs",
        )
        assert spec.shape == (2, 3)


def _manifest_kwargs() -> dict[str, object]:
    return {
        "schema": REFERENCE_AGENT_MANIFEST_SCHEMA,
        "implementation_id": "impl",
        "state_schema": "state.v1",
        "config": {},
        "observation_spec": SpaceSpec.box(
            shape=(2,),
            dtype="float32",
            low=None,
            high=None,
            semantic_id="obs",
        ),
        "action_spec": SpaceSpec.discrete(
            cardinality=2, dtype="int32", semantic_id="act"
        ),
        "capabilities": AgentCapabilities(),
    }


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("observation_spec", None, "observation_spec must be a SpaceSpec"),
        ("observation_spec", {}, "observation_spec must be a SpaceSpec"),
        ("action_spec", 5, "action_spec must be a SpaceSpec"),
        ("capabilities", None, "capabilities must be AgentCapabilities"),
        ("capabilities", {}, "capabilities must be AgentCapabilities"),
    ],
)
def test_from_config_rejects_hostile_spec_identities(
    field: str, value: object, message: str
) -> None:
    kwargs = _manifest_kwargs()
    kwargs[field] = value
    with pytest.raises(ValueError, match=message):
        AgentManifest.from_config(**kwargs)  # type: ignore[arg-type]


def test_from_config_valid_still_works() -> None:
    manifest = AgentManifest.from_config(**_manifest_kwargs())  # type: ignore[arg-type]
    assert len(manifest.manifest_id) == 64
