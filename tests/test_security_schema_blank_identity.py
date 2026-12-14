import pytest

from alberta_framework.security import SecurityFeatureSchema


@pytest.mark.parametrize("names", [("",), ("  ",), ("ok", "")])
def test_feature_schema_rejects_blank_names(names: tuple[str, ...]) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        SecurityFeatureSchema(names=names)


@pytest.mark.parametrize("version", ["", "   "])
def test_feature_schema_rejects_blank_version(version: str) -> None:
    with pytest.raises(ValueError, match="version must be non-empty"):
        SecurityFeatureSchema(names=("risk",), version=version)
