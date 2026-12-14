"""UPGD transforms must not silently adopt another transform's config."""

from __future__ import annotations

import pytest

from alberta_framework.core.canonical_upgd import (
    AlbertaAdaUPGD,
    AlbertaAdaUPGDConfig,
    CanonicalUPGD,
    CanonicalUPGDConfig,
    OfficialAdaUPGD,
    OfficialAdaUPGDConfig,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("transform", "config"),
    [
        (CanonicalUPGD, AlbertaAdaUPGDConfig()),
        (CanonicalUPGD, OfficialAdaUPGDConfig()),
        (AlbertaAdaUPGD, CanonicalUPGDConfig()),
        (AlbertaAdaUPGD, OfficialAdaUPGDConfig()),
        (OfficialAdaUPGD, CanonicalUPGDConfig()),
        (OfficialAdaUPGD, AlbertaAdaUPGDConfig()),
    ],
)
def test_transform_rejects_another_transforms_config(transform, config) -> None:
    with pytest.raises(ValueError, match="config must be"):
        transform(config)


@pytest.mark.parametrize(
    "transform",
    [CanonicalUPGD, AlbertaAdaUPGD, OfficialAdaUPGD],
)
@pytest.mark.parametrize("config", [False, 0, "", "config"])
def test_transform_rejects_falsy_or_wrong_type_config(transform, config) -> None:
    with pytest.raises(ValueError, match="config must be"):
        transform(config)


def test_transform_defaults_and_exact_configs_still_work() -> None:
    assert type(CanonicalUPGD().config) is CanonicalUPGDConfig
    assert type(AlbertaAdaUPGD().config) is AlbertaAdaUPGDConfig
    assert type(OfficialAdaUPGD().config) is OfficialAdaUPGDConfig
    assert CanonicalUPGD(CanonicalUPGDConfig()).to_config()["type"] == "CanonicalUPGD"
    assert AlbertaAdaUPGD(AlbertaAdaUPGDConfig()).to_config()["type"] == "AlbertaAdaUPGD"
    assert OfficialAdaUPGD(OfficialAdaUPGDConfig()).to_config()["type"] == "OfficialAdaUPGD"
