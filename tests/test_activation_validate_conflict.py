"""Shard-only validate options must not be ignored for plan/aggregate inputs."""
import json
import pytest
from alberta_framework.evaluation.activation_feature_campaign import (
    AGGREGATE_SCHEMA, PLAN_SCHEMA, main,
)

def _write(tmp_path, schema):
    path = tmp_path / "input.json"
    path.write_text(json.dumps({"schema": schema}), encoding="utf-8")
    return path

def test_validate_plan_with_plan_option_is_rejected(tmp_path):
    path = _write(tmp_path, PLAN_SCHEMA)
    with pytest.raises(ValueError, match="only apply when validating a shard"):
        main(["validate", str(path), "--plan", str(tmp_path / "p.json")])

def test_validate_aggregate_with_cheap_aggregate_is_rejected(tmp_path):
    path = _write(tmp_path, AGGREGATE_SCHEMA)
    with pytest.raises(ValueError, match="only apply when validating a shard"):
        main(["validate", str(path), "--cheap-aggregate", str(tmp_path / "c.json")])
