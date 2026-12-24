"""Hostile input and boundary validation for Forager matched executor records."""

from __future__ import annotations

from pathlib import Path

import pytest

from alberta_framework.benchmarks.forager_matched_executor import (
    ForagerMatchedExecutorError,
    LiveRuntimeIdentity,
    PreparedCandidate,
    SeedExecutionArtifacts,
)


def test_live_runtime_identity_validation() -> None:
    ident = LiveRuntimeIdentity(
        executable=Path("/usr/bin/podman"),
        executable_sha256="a" * 64,
        version={"major": 4},
        image_inspection={"id": "image_id"},
        executor_manifest_sha256="b" * 64,
    )
    assert ident.executable_sha256 == "a" * 64

    with pytest.raises(ForagerMatchedExecutorError, match="executable must be a Path"):
        LiveRuntimeIdentity(
            executable="/usr/bin/podman",  # type: ignore[arg-type]
            executable_sha256="a" * 64,
            version={},
            image_inspection={},
            executor_manifest_sha256="b" * 64,
        )

    with pytest.raises(ForagerMatchedExecutorError, match="must be a lowercase SHA-256"):
        LiveRuntimeIdentity(
            executable=Path("/usr/bin/podman"),
            executable_sha256="invalid",
            version={},
            image_inspection={},
            executor_manifest_sha256="b" * 64,
        )


def test_prepared_candidate_validation() -> None:
    with pytest.raises(ForagerMatchedExecutorError, match="candidate must be a MatchedCandidate"):
        PreparedCandidate(
            candidate=None,  # type: ignore[arg-type]
            source_root=Path("/source"),
            source_archive=Path("/source.tar"),
            original_configuration=Path("/config.json"),
            configuration=Path("/config_mod.json"),
            entrypoint_path="main.py",
            python_import_root=".",
            invocation_style="alberta_single_seed_v1",
            result_root="results",
            rng_isolation_patch_sha256=None,
            capability_receipt={},
            capability_receipt_sha256="c" * 64,
            source_inventory={},
        )


def _legal_seed_artifacts(**overrides: object) -> SeedExecutionArtifacts:
    payload: dict[str, object] = {
        "candidate_id": "isolated_ppo",
        "seed": 2_200_001,
        "score": 1.25,
        "live_runtime_identity_sha256": "a" * 64,
        "raw_artifact": {"kind": "raw"},
        "trace_artifact": {"kind": "trace"},
        "scoring_record": {"kind": "score"},
    }
    payload.update(overrides)
    return SeedExecutionArtifacts(**payload)  # type: ignore[arg-type]


def test_seed_execution_artifacts_remain_legal() -> None:
    legal = _legal_seed_artifacts()
    dumped = legal.to_dict()
    assert dumped["seed"] == 2_200_001
    assert dumped["seed"] is not True
    assert dumped["score_hex"] == (1.25).hex()
    assert dumped["candidate_id"] == "isolated_ppo"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("seed", True),
        ("seed", False),
        ("seed", -1),
        ("score", True),
        ("score", False),
        ("score", float("nan")),
        ("score", float("inf")),
        ("score", 1),
        ("candidate_id", ""),
        ("live_runtime_identity_sha256", "not-a-digest"),
        ("raw_artifact", ["not-a-mapping"]),
    ],
)
def test_seed_execution_artifacts_reject_bool_seed_and_score(
    field: str, value: object
) -> None:
    with pytest.raises(ForagerMatchedExecutorError, match=field):
        _legal_seed_artifacts(**{field: value})


def test_bounded_process_rejects_huge_int_timeout_as_value_error() -> None:
    from alberta_framework.benchmarks.forager_matched_executor import _run_bounded_process
    with pytest.raises(ValueError, match="bounded process timeout must be finite and positive"):
        _run_bounded_process(["true"], timeout=10**400, maximum_stdout_bytes=0, maximum_stderr_bytes=0)  # type: ignore[arg-type]
