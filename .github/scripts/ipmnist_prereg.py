#!/usr/bin/env python3
"""Fail-closed orchestration checks for manual IPMNIST preregistration runs."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import math
import os
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final, cast

WORKFLOW_PATH: Final = ".github/workflows/ipmnist-prereg.yml"
DRIVER_PATH: Final = ".github/scripts/ipmnist_prereg.py"
AUTHORIZED_REPOSITORY: Final = "SlopDotCash/asi"
AUTHORIZED_LOGIN: Final = "lalalune"
AUTHORIZED_USER_ID: Final = 18_633_264
AUTHORIZED_ASSOCIATION: Final = "MEMBER"
RUNNER_IDENTITY: Final = "github-hosted-macos-14-arm64-apple-m1"
EXPECTED_CONFIG: Final = {
    "n_tasks": 60,
    "task_length": 5000,
    "input_dim": 784,
    "hidden1": 300,
    "hidden2": 150,
    "n_classes": 10,
}
EXPECTED_POLICY: Final = {
    "evidence_class": "development_screening_diagnostic",
    "development_only": True,
    "scientific_promotion_allowed": False,
}
EXPECTED_PACKAGES: Final = {
    "chex": "0.1.92",
    "jax": "0.11.0",
    "jaxlib": "0.11.0",
    "numpy": "2.5.1",
    "scikit-learn": "1.9.0",
}
EXPECTED_JAX_CONFIG: Final = {
    "jax_enable_x64": False,
    "jax_default_matmul_precision": None,
    "jax_disable_jit": False,
    "jax_numpy_dtype_promotion": "standard",
    "jax_numpy_rank_promotion": "allow",
    "jax_random_seed_offset": 0,
    "jax_threefry_partitionable": True,
    "jax_default_prng_impl": "threefry2x32",
}


@dataclass(frozen=True)
class Protocol:
    key: str
    issue: int
    namespace: str
    control: str
    candidate: str
    seeds: tuple[int, ...]
    summary_filename: str
    requires_amendment: bool
    prerequisite: str | None
    prerequisite_artifact_condition: str | None


PROTOCOLS: Final = {
    "issue51": Protocol(
        key="issue51",
        issue=51,
        namespace="replication_r1",
        control="sigma0_shiftnorm_d099",
        candidate="rls_head_resid_l1_preset005",
        seeds=(0, 1, 2),
        summary_filename="summary.json",
        requires_amendment=False,
        prerequisite=None,
        prerequisite_artifact_condition=None,
    ),
    "issue184": Protocol(
        key="issue184",
        issue=184,
        namespace="rls_preset_ablation_r1",
        control="rls_head_resid_l1_preset005",
        candidate="rls_head_resid_l1_noreset",
        seeds=(0, 1, 2),
        summary_filename="summary.json",
        requires_amendment=True,
        prerequisite="issue51",
        prerequisite_artifact_condition="unexpired-90-day-github-actions-artifact",
    ),
    "issue188": Protocol(
        key="issue188",
        issue=188,
        namespace="gate_ablation_r3",
        control="rls_head_resid_l1_preset005",
        candidate="rls_head_resid_l1_preset005_nogate",
        seeds=tuple(range(3, 13)),
        summary_filename="summary_resid_gate_ablation_r3.json",
        requires_amendment=True,
        prerequisite=None,
        prerequisite_artifact_condition=None,
    ),
}


def protocol_for(key: str) -> Protocol:
    try:
        return PROTOCOLS[key]
    except KeyError as exc:
        raise ValueError(f"unsupported preregistration protocol: {key!r}") from exc


def _lower_hex(value: str, length: int, *, name: str) -> str:
    if not isinstance(value, str) or len(value) != length or any(
        char not in "0123456789abcdef" for char in value
    ):
        raise ValueError(f"{name} must be exactly {length} lowercase hexadecimal characters")
    return value


def _launch_binding(
    protocol: Protocol,
    *,
    source: str,
    tree: str,
    uv_lock_sha256: str,
    workflow_blob_sha1: str,
    driver_blob_sha1: str,
    ref_name: str,
) -> str:
    source = _lower_hex(source, 40, name="source")
    tree = _lower_hex(tree, 40, name="tree")
    uv_lock_sha256 = _lower_hex(uv_lock_sha256, 64, name="uv_lock_sha256")
    workflow_blob_sha1 = _lower_hex(workflow_blob_sha1, 40, name="workflow_blob_sha1")
    driver_blob_sha1 = _lower_hex(driver_blob_sha1, 40, name="driver_blob_sha1")
    if not isinstance(ref_name, str) or not ref_name or any(
        char.isspace() for char in ref_name
    ):
        raise ValueError("ref_name must be a non-empty tag name without whitespace")
    seeds = ",".join(str(seed) for seed in protocol.seeds)
    prerequisite_artifact = (
        f" prerequisite_artifact={protocol.prerequisite_artifact_condition}"
        if protocol.prerequisite_artifact_condition is not None
        else ""
    )
    return (
        f"issue={protocol.issue} protocol={protocol.key} "
        f"source={source} tree={tree} uv_lock_sha256={uv_lock_sha256} "
        f"workflow_blob_sha1={workflow_blob_sha1} driver_blob_sha1={driver_blob_sha1} "
        f"ref={ref_name} runner={RUNNER_IDENTITY}{prerequisite_artifact} "
        f"seeds={seeds} n={len(protocol.seeds)}"
    )


def authorization_line(
    protocol: Protocol,
    *,
    source: str,
    tree: str,
    uv_lock_sha256: str,
    workflow_blob_sha1: str,
    driver_blob_sha1: str,
    ref_name: str,
) -> str:
    binding = _launch_binding(
        protocol,
        source=source,
        tree=tree,
        uv_lock_sha256=uv_lock_sha256,
        workflow_blob_sha1=workflow_blob_sha1,
        driver_blob_sha1=driver_blob_sha1,
        ref_name=ref_name,
    )
    return (
        f"ASI_PREREG_LAUNCH_V1 {binding} "
        "protocol_approval=approved seed_budget=approved "
        "compute=authorized-uncompensated"
    )


def registration_amendment_line(
    protocol: Protocol,
    *,
    source: str,
    tree: str,
    uv_lock_sha256: str,
    workflow_blob_sha1: str,
    driver_blob_sha1: str,
    ref_name: str,
) -> str:
    if not protocol.requires_amendment:
        raise ValueError(f"protocol {protocol.key} does not require a registration amendment")
    binding = _launch_binding(
        protocol,
        source=source,
        tree=tree,
        uv_lock_sha256=uv_lock_sha256,
        workflow_blob_sha1=workflow_blob_sha1,
        driver_blob_sha1=driver_blob_sha1,
        ref_name=ref_name,
    )
    return f"ASI_PREREG_AMENDMENT_V1 {binding} compute=uncompensated"


def classify_outcome(
    protocol_key: str, *, mean_diff: float, stderr_diff: float, per_seed_diff: tuple[float, ...]
) -> str:
    if not math.isfinite(mean_diff) or not math.isfinite(stderr_diff) or stderr_diff < 0.0:
        raise ValueError("paired summary statistics must be finite and stderr non-negative")
    if not per_seed_diff or not all(math.isfinite(value) for value in per_seed_diff):
        raise ValueError("paired per-seed differences must be non-empty and finite")
    protocol = protocol_for(protocol_key)
    if len(per_seed_diff) != len(protocol.seeds):
        raise ValueError(
            f"paired per-seed differences must contain exactly {len(protocol.seeds)} values"
        )
    if protocol_key == "issue51":
        if any(value <= 0.0 for value in per_seed_diff):
            return "not_replicated"
        if 0.004882 <= mean_diff <= 0.005950:
            return "replicated"
        return "directionally_replicated"
    if protocol_key == "issue184":
        if mean_diff > 0.002 and all(value > 0.0 for value in per_seed_diff):
            return "no_reset_win"
        if mean_diff < -0.002 and all(value < 0.0 for value in per_seed_diff):
            return "reset_load_bearing"
        if abs(mean_diff) <= 0.001 and all(
            abs(value) <= 0.0015 for value in per_seed_diff
        ):
            return "practical_equivalence"
        return "inconclusive"
    if protocol_key == "issue188":
        margin = 0.0015
        if mean_diff - 2.0 * stderr_diff > -margin:
            return "not_load_bearing"
        if mean_diff + 2.0 * stderr_diff < -margin:
            return "load_bearing"
        return "inconclusive"
    raise ValueError(f"unsupported preregistration protocol: {protocol_key!r}")


def _parse_utc(value: str) -> dt.datetime:
    try:
        parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise RuntimeError("authorization timestamp is not valid ISO-8601") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != dt.timedelta(0):
        raise RuntimeError("authorization timestamp must identify UTC")
    return parsed


def _matching_owner_comments(
    comments: list[Any], *, expected_body: str
) -> list[dict[str, Any]]:
    return [
        cast(dict[str, Any], comment)
        for comment in comments
        if isinstance(comment, dict)
        and comment.get("body") == expected_body
        and isinstance(comment.get("user"), dict)
        and comment["user"].get("login") == AUTHORIZED_LOGIN
        and type(comment["user"].get("id")) is int
        and comment["user"].get("id") == AUTHORIZED_USER_ID
        and comment.get("author_association") == AUTHORIZED_ASSOCIATION
    ]


def _unchanged_comment_timestamp(
    comment: dict[str, Any], *, label: str
) -> tuple[str, dt.datetime]:
    created_at = comment.get("created_at")
    updated_at = comment.get("updated_at")
    if not isinstance(created_at, str) or not created_at:
        raise RuntimeError(f"{label} timestamps are missing or invalid")
    if not isinstance(updated_at, str) or not updated_at:
        raise RuntimeError(f"{label} timestamps are missing or invalid")
    if updated_at != created_at:
        raise RuntimeError(f"{label} comment must be exact and never edited")
    return created_at, _parse_utc(updated_at)


def _canonical_comment_record(
    comment: dict[str, Any], *, repository: str, issue: int, label: str
) -> tuple[int, str]:
    comment_id = comment.get("id")
    if type(comment_id) is not int or comment_id <= 0:
        raise RuntimeError(f"{label} comment ID must be a positive built-in integer")
    expected_url = f"https://github.com/{repository}/issues/{issue}#issuecomment-{comment_id}"
    comment_url = comment.get("html_url")
    if comment_url != expected_url:
        raise RuntimeError(f"{label} comment URL is not the canonical GitHub issue record")
    return comment_id, expected_url


def _github_json(path: str, *, token: str) -> Any:
    url = f"https://api.github.com{path}"
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "User-Agent": "asi-ipmnist-prereg-v1",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError, urllib.error.HTTPError) as exc:
        raise RuntimeError(f"GitHub API request failed for {path}: {exc}") from exc


class _AuthorizationStrippingRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Follow GitHub's signed artifact redirect without forwarding its API token."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None:
            redirected.remove_header("Authorization")
        return redirected


def _github_bytes(path: str, *, token: str) -> bytes:
    request = urllib.request.Request(
        f"https://api.github.com{path}",
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    try:
        opener = urllib.request.build_opener(_AuthorizationStrippingRedirectHandler())
        with opener.open(request, timeout=30) as response:
            return cast(bytes, response.read())
    except (OSError, urllib.error.HTTPError) as exc:
        raise RuntimeError(f"GitHub API request failed for {path}: {exc}") from exc


def _github_pages(path: str, *, token: str) -> list[Any]:
    separator = "&" if "?" in path else "?"
    values: list[Any] = []
    for page in range(1, 101):
        payload = _github_json(f"{path}{separator}per_page=100&page={page}", token=token)
        if not isinstance(payload, list):
            raise RuntimeError(f"GitHub API pagination expected a list for {path}")
        values.extend(payload)
        if len(payload) < 100:
            return values
    raise RuntimeError(f"GitHub API pagination exceeded 10,000 records for {path}")


def _workflow_runs(repository: str, *, source: str, token: str) -> list[dict[str, Any]]:
    source = _lower_hex(source, 40, name="source")
    encoded = urllib.parse.quote(Path(WORKFLOW_PATH).name, safe="")
    query = urllib.parse.urlencode(
        {"event": "workflow_dispatch", "head_sha": source, "per_page": 100}
    )
    path = f"/repos/{repository}/actions/workflows/{encoded}/runs?{query}"
    runs: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    expected_total: int | None = None
    for page in range(1, 11):
        payload = _github_json(f"{path}&page={page}", token=token)
        if not isinstance(payload, dict):
            raise RuntimeError("GitHub Actions run search returned a non-object payload")
        total_count = payload.get("total_count")
        raw_runs = payload.get("workflow_runs")
        if type(total_count) is not int or total_count < 0 or not isinstance(raw_runs, list):
            raise RuntimeError("GitHub Actions run search returned malformed pagination data")
        if total_count > 1_000:
            raise RuntimeError(
                "source-filtered workflow run search exceeds GitHub's 1,000-result API cap"
            )
        if expected_total is None:
            expected_total = total_count
        elif total_count != expected_total:
            raise RuntimeError("GitHub Actions run total changed during pagination")
        if len(raw_runs) > 100 or any(not isinstance(value, dict) for value in raw_runs):
            raise RuntimeError("GitHub Actions run search returned a malformed result page")
        page_runs = cast(list[dict[str, Any]], raw_runs)
        for run in page_runs:
            run_id = run.get("id")
            if (
                type(run_id) is not int
                or run_id <= 0
                or run.get("event") != "workflow_dispatch"
                or run.get("head_sha") != source
                or run.get("path") != WORKFLOW_PATH
                or not isinstance(run.get("display_title"), str)
                or not run["display_title"]
            ):
                raise RuntimeError("GitHub Actions run search returned a malformed result page")
            if run_id in seen_ids:
                raise RuntimeError("GitHub Actions run search repeated a workflow run ID")
            seen_ids.add(run_id)
        runs.extend(page_runs)
        if len(runs) > total_count:
            raise RuntimeError("GitHub Actions run search returned more runs than total_count")
        if len(runs) == total_count:
            return runs
        if len(raw_runs) < 100:
            raise RuntimeError("GitHub Actions run search ended before total_count")
    raise RuntimeError("GitHub Actions run search did not complete within the 1,000-result cap")


def verify_owner_authorization(
    *,
    protocol_key: str,
    repository: str,
    source: str,
    tree: str,
    uv_lock_sha256: str,
    workflow_blob_sha1: str,
    driver_blob_sha1: str,
    ref_name: str,
    run_id: int,
    run_attempt: int,
    token: str,
) -> dict[str, Any]:
    if repository != AUTHORIZED_REPOSITORY:
        raise RuntimeError(f"repository must be exactly {AUTHORIZED_REPOSITORY}")
    if type(run_id) is not int or run_id <= 0:
        raise RuntimeError("run_id must be a positive built-in integer")
    if type(run_attempt) is not int or run_attempt != 1:
        raise RuntimeError("rerun attempts are forbidden; dispatch a new reviewed source instead")
    protocol = protocol_for(protocol_key)
    source = _lower_hex(source, 40, name="source")
    expected_line = authorization_line(
        protocol,
        source=source,
        tree=tree,
        uv_lock_sha256=uv_lock_sha256,
        workflow_blob_sha1=workflow_blob_sha1,
        driver_blob_sha1=driver_blob_sha1,
        ref_name=ref_name,
    )
    expected_amendment = (
        registration_amendment_line(
            protocol,
            source=source,
            tree=tree,
            uv_lock_sha256=uv_lock_sha256,
            workflow_blob_sha1=workflow_blob_sha1,
            driver_blob_sha1=driver_blob_sha1,
            ref_name=ref_name,
        )
        if protocol.requires_amendment
        else None
    )
    current = _github_json(f"/repos/{repository}/actions/runs/{run_id}", token=token)
    if not isinstance(current, dict):
        raise RuntimeError("current workflow run metadata is unavailable")
    if type(current.get("id")) is not int or type(current.get("run_attempt")) is not int:
        raise RuntimeError("current workflow run ID and attempt must be built-in integers")
    expected_title = f"ipmnist-{protocol.key}-{source}"
    required_current = {
        "id": run_id,
        "event": "workflow_dispatch",
        "head_sha": source,
        "display_title": expected_title,
        "run_attempt": 1,
        "path": WORKFLOW_PATH,
    }
    mismatched = {
        key: (current.get(key), expected)
        for key, expected in required_current.items()
        if current.get(key) != expected
    }
    if mismatched:
        raise RuntimeError(f"current workflow run binding mismatch: {mismatched}")
    expected_run_url = f"https://github.com/{repository}/actions/runs/{run_id}"
    if current.get("html_url") != expected_run_url:
        raise RuntimeError("current workflow run URL is not the canonical GitHub Actions record")

    matching_runs = [
        run
        for run in _workflow_runs(repository, source=source, token=token)
        if run.get("event") == "workflow_dispatch"
        and run.get("head_sha") == source
        and run.get("display_title") == expected_title
    ]
    matching_ids = sorted(run["id"] for run in matching_runs)
    if matching_ids != [run_id]:
        raise RuntimeError(
            "this protocol/source must have exactly one dispatch; "
            f"observed matching run IDs {matching_ids}"
        )

    comments = _github_pages(f"/repos/{repository}/issues/{protocol.issue}/comments", token=token)
    matches = _matching_owner_comments(comments, expected_body=expected_line)
    if len(matches) != 1:
        raise RuntimeError(
            "expected exactly one standalone project-owner authorization comment; "
            f"found {len(matches)}"
        )
    comment = matches[0]
    authorization_comment_id, authorization_comment_url = _canonical_comment_record(
        comment,
        repository=repository,
        issue=protocol.issue,
        label="authorization",
    )
    run_created_at = current.get("created_at")
    if not isinstance(run_created_at, str) or not run_created_at:
        raise RuntimeError("authorization timestamps are missing or invalid")
    authorization_created_at, authorization_time = _unchanged_comment_timestamp(
        comment, label="authorization"
    )
    if authorization_time >= _parse_utc(run_created_at):
        raise RuntimeError("project-owner authorization must be durable before workflow dispatch")
    amendment: dict[str, Any] | None = None
    amendment_comment_id: int | None = None
    amendment_comment_url: str | None = None
    amendment_created_at: str | None = None
    if expected_amendment is not None:
        amendment_matches = _matching_owner_comments(
            comments, expected_body=expected_amendment
        )
        if len(amendment_matches) != 1:
            raise RuntimeError(
                "expected exactly one standalone registration amendment comment; "
                f"found {len(amendment_matches)}"
            )
        amendment = amendment_matches[0]
        amendment_comment_id, amendment_comment_url = _canonical_comment_record(
            amendment,
            repository=repository,
            issue=protocol.issue,
            label="registration amendment",
        )
        if amendment_comment_id == authorization_comment_id:
            raise RuntimeError(
                "registration amendment and final authorization must be distinct records"
            )
        amendment_created_at, amendment_time = _unchanged_comment_timestamp(
            amendment, label="registration amendment"
        )
        if amendment_time >= authorization_time:
            raise RuntimeError(
                "registration amendment must be durable before final authorization"
            )
    return {
        "schema": "asi.ipmnist_prereg.owner_authorization.v1",
        "protocol": asdict(protocol),
        "source": source,
        "tree": tree,
        "uv_lock_sha256": uv_lock_sha256,
        "workflow_blob_sha1": workflow_blob_sha1,
        "driver_blob_sha1": driver_blob_sha1,
        "ref_name": ref_name,
        "runner": RUNNER_IDENTITY,
        "run_id": run_id,
        "run_attempt": run_attempt,
        "run_url": expected_run_url,
        "authorization_comment_id": authorization_comment_id,
        "authorization_comment_url": authorization_comment_url,
        "authorization_created_at": authorization_created_at,
        "authorization_updated_at": authorization_created_at,
        "authorization_line": expected_line,
        "authorization_sha256": hashlib.sha256(expected_line.encode()).hexdigest(),
        "registration_amendment_comment_id": amendment_comment_id,
        "registration_amendment_comment_url": amendment_comment_url,
        "registration_amendment_created_at": amendment_created_at,
        "registration_amendment_updated_at": amendment_created_at,
        "registration_amendment_line": expected_amendment,
        "registration_amendment_sha256": (
            hashlib.sha256(expected_amendment.encode()).hexdigest()
            if expected_amendment is not None
            else None
        ),
    }


def verify_launch_authorization(
    *,
    protocol_key: str,
    repository: str,
    source: str,
    tree: str,
    uv_lock_sha256: str,
    workflow_blob_sha1: str,
    driver_blob_sha1: str,
    ref_name: str,
    run_id: int,
    run_attempt: int,
    token: str,
    root: Path | None = None,
    owner_authorization: Path | None = None,
) -> dict[str, Any]:
    """Recheck the early owner gate, then reconstruct dependency-backed prerequisites."""

    owner = verify_owner_authorization(
        protocol_key=protocol_key,
        repository=repository,
        source=source,
        tree=tree,
        uv_lock_sha256=uv_lock_sha256,
        workflow_blob_sha1=workflow_blob_sha1,
        driver_blob_sha1=driver_blob_sha1,
        ref_name=ref_name,
        run_id=run_id,
        run_attempt=run_attempt,
        token=token,
    )
    owner_receipt_sha256: str | None = None
    if owner_authorization is not None:
        stored_owner, stored_owner_raw = _strict_json_bytes(owner_authorization)
        if _canonical_json(stored_owner) != _canonical_json(owner):
            raise RuntimeError(
                "early owner authorization receipt differs from the synchronized recheck"
            )
        owner_receipt_sha256 = hashlib.sha256(stored_owner_raw).hexdigest()
    protocol = protocol_for(protocol_key)
    prerequisite = (
        _verify_prerequisite_completion(
            protocol,
            repository=repository,
            launch_source=cast(str, owner["source"]),
            root=root,
            token=token,
        )
        if protocol.prerequisite is not None
        else None
    )
    amendment_created_at = owner["registration_amendment_created_at"]
    if prerequisite is not None:
        if not isinstance(amendment_created_at, str):
            raise RuntimeError("prerequisite protocol requires a registration amendment")
        if _parse_utc(prerequisite["issue_closed_at"]) >= _parse_utc(amendment_created_at):
            raise RuntimeError(
                "prerequisite issue must be closed before the registration amendment"
            )
    return {
        **owner,
        "schema": "asi.ipmnist_prereg.launch_preflight.v3",
        "early_owner_authorization_schema": owner["schema"],
        "early_owner_authorization_sha256": owner_receipt_sha256,
        "prerequisite_completion": prerequisite,
    }


def _strict_json_bytes(path: Path) -> tuple[dict[str, Any], bytes]:
    def pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        value: dict[str, Any] = {}
        for key, item in pairs:
            if key in value:
                raise ValueError(f"{path}: duplicate JSON key {key!r}")
            value[key] = item
        return value

    def reject_constant(value: str) -> Any:
        raise ValueError(f"{path}: non-finite JSON constant {value!r}")

    def finite_float(value: str) -> float:
        parsed = float(value)
        if not math.isfinite(parsed):
            raise ValueError(f"{path}: non-finite JSON number {value!r}")
        return parsed

    try:
        raw = path.read_bytes()
        text = raw.decode("utf-8")
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"{path}: could not read one UTF-8 JSON artifact") from exc
    payload = json.loads(
        text,
        object_pairs_hook=pairs_hook,
        parse_constant=reject_constant,
        parse_float=finite_float,
    )
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected one JSON object")
    return payload, raw


def _strict_json(path: Path) -> dict[str, Any]:
    payload, _raw = _strict_json_bytes(path)
    return payload


def _canonical_json(value: Any) -> str:
    try:
        return json.dumps(
            value,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("artifact contains a noncanonical JSON value") from exc


def _validate_summary_reconstruction(
    *,
    summary: dict[str, Any],
    recomputed: dict[str, Any],
    expected_manifest: list[dict[str, Any]],
) -> None:
    """Require stored derived fields and input bindings to match a fresh merge exactly."""

    created_unix = summary.get("created_unix")
    if type(created_unix) is not float or not math.isfinite(created_unix) or created_unix < 0.0:
        raise ValueError("summary created_unix must be a finite non-negative float")
    if _canonical_json(summary.get("shard_manifest")) != _canonical_json(expected_manifest):
        raise ValueError("summary shard manifest does not bind the exact shard bytes and paths")
    normalized_recomputed = {**recomputed, "shard_manifest": expected_manifest}
    stored_derivation = {key: value for key, value in summary.items() if key != "created_unix"}
    fresh_derivation = {
        key: value for key, value in normalized_recomputed.items() if key != "created_unix"
    }
    if _canonical_json(stored_derivation) != _canonical_json(fresh_derivation):
        raise ValueError("summary derivation does not match an exact reconstruction from shards")


def _require_exact_keys(value: dict[str, Any], expected: set[str], *, context: str) -> None:
    if set(value) != expected:
        raise ValueError(
            f"{context}: key mismatch; missing={sorted(expected - set(value))}, "
            f"unexpected={sorted(set(value) - expected)}"
        )


def _validate_runtime(environment: dict[str, Any]) -> None:
    python = cast(dict[str, Any], environment["python"])
    host = cast(dict[str, Any], environment["platform"])
    packages = cast(dict[str, Any], environment["packages"])
    jax = cast(dict[str, Any], environment["jax"])
    process = cast(dict[str, Any], environment["process_environment"])
    if python != {"implementation": "CPython", "version": "3.12.12"}:
        raise ValueError(f"unexpected Python receipt: {python}")
    release = host.get("release")
    if (
        host.get("system") != "Darwin"
        or host.get("machine") != "arm64"
        or not isinstance(release, str)
        or release.split(".", maxsplit=1)[0] != "23"
    ):
        raise ValueError(f"runner must be macOS 14 (Darwin 23) arm64, got {host}")
    if packages != EXPECTED_PACKAGES:
        raise ValueError(f"unexpected locked package receipt: {packages}")
    if _canonical_json(jax.get("config")) != _canonical_json(EXPECTED_JAX_CONFIG):
        raise ValueError(f"unexpected JAX config receipt: {jax.get('config')}")
    devices = jax.get("devices")
    if jax.get("backend") != "cpu" or not isinstance(devices, list) or len(devices) != 1:
        raise ValueError(f"expected exactly one JAX CPU device, got {jax}")
    device = cast(dict[str, Any], devices[0])
    if device.get("platform") != "cpu":
        raise ValueError(f"expected a CPU JAX device, got {device}")
    expected_process = {
        "CUDA_VISIBLE_DEVICES": "",
        "JAX_DEFAULT_MATMUL_PRECISION": None,
        "JAX_ENABLE_X64": "false",
        "JAX_PLATFORM_NAME": "cpu",
        "JAX_PLATFORMS": "cpu",
        "OMP_NUM_THREADS": "1",
        "XLA_FLAGS": "--xla_force_host_platform_device_count=1",
    }
    if process != expected_process:
        raise ValueError(f"unexpected process-environment receipt: {process}")


def _validate_runner_receipt(
    payload: dict[str, Any], *, environment: dict[str, Any]
) -> None:
    _require_exact_keys(
        payload,
        {
            "schema",
            "runner_label",
            "runner_environment",
            "runner_os",
            "runner_arch",
            "cpu_brand",
            "platform",
            "macos_version",
            "machine",
            "python",
            "python_optimization_level",
            "python_optimize_environment",
            "packages",
            "jax_backend",
            "jax_devices",
            "jax_config",
        },
        context="runner receipt",
    )
    cpu_brand = payload["cpu_brand"]
    runner_platform = payload["platform"]
    optimization_level = payload["python_optimization_level"]
    if not isinstance(runner_platform, dict):
        raise ValueError("runner platform receipt must be a structured object")
    _require_exact_keys(
        runner_platform,
        {"system", "release", "machine"},
        context="runner platform receipt",
    )
    if (
        payload["schema"] != "asi.ipmnist_prereg.runner.v2"
        or payload["runner_label"] != "macos-14"
        or payload["runner_environment"] != "github-hosted"
        or payload["runner_os"] != "macOS"
        or payload["runner_arch"] != "ARM64"
        or not isinstance(cpu_brand, str)
        or "Apple M1" not in cpu_brand
        or not isinstance(payload["macos_version"], str)
        or not payload["macos_version"].startswith("14.")
        or payload["machine"] != "arm64"
        or payload["python"] != "3.12.12"
        or type(optimization_level) is not int
        or optimization_level != 0
        or payload["python_optimize_environment"] != "0"
        or payload["jax_backend"] != "cpu"
    ):
        raise ValueError(f"unexpected macos-14 arm64 runner receipt: {payload}")
    host_binding = cast(dict[str, Any], environment["platform"])
    if _canonical_json(runner_platform) != _canonical_json(host_binding):
        raise ValueError("runner platform receipt differs from shard provenance")
    packages = cast(dict[str, Any], environment["packages"])
    if _canonical_json(payload["packages"]) != _canonical_json(packages):
        raise ValueError("runner receipt package versions differ from shard provenance")
    jax_binding = cast(dict[str, Any], environment["jax"])
    if _canonical_json(payload["jax_devices"]) != _canonical_json(jax_binding["devices"]):
        raise ValueError("runner receipt JAX devices differ from shard provenance")
    if _canonical_json(payload["jax_config"]) != _canonical_json(EXPECTED_JAX_CONFIG):
        raise ValueError("runner receipt JAX config differs from the frozen launch contract")
    if _canonical_json(payload["jax_config"]) != _canonical_json(jax_binding["config"]):
        raise ValueError("runner receipt JAX config differs from shard provenance")


def validate_result_bundle(
    *,
    protocol_key: str,
    root: Path,
    runner_receipt: Path,
    source: str,
    tree: str,
    uv_lock_sha256: str,
) -> dict[str, Any]:
    from alberta_framework.benchmarks.ipmnist_screening import (
        SHARD_SCHEMA,
        SUMMARY_SCHEMA,
        load_shard,
        merge_shards,
    )

    if root.is_symlink():
        raise ValueError("repository root must not be a symlink")
    try:
        root = root.resolve(strict=True)
    except OSError as exc:
        raise ValueError("repository root is unavailable") from exc
    if runner_receipt.is_symlink() or not runner_receipt.is_file():
        raise ValueError("runner receipt must be one regular non-symlink file")
    protocol = protocol_for(protocol_key)
    source = _lower_hex(source, 40, name="source")
    tree = _lower_hex(tree, 40, name="tree")
    uv_lock_sha256 = _lower_hex(uv_lock_sha256, 64, name="uv_lock_sha256")
    namespace = root / "outputs" / "ipmnist_screening" / protocol.namespace
    shards_dir = namespace / "shards"
    for label, directory in (
        ("outputs root", root / "outputs"),
        ("screening root", root / "outputs" / "ipmnist_screening"),
        ("protocol namespace", namespace),
        ("shards directory", shards_dir),
    ):
        if directory.is_symlink():
            raise ValueError(f"{label} must not be a symlink")
        if not directory.is_dir():
            raise ValueError(f"{label} must be one existing directory")
    expected_pairs = {
        (arm, seed) for arm in (protocol.control, protocol.candidate) for seed in protocol.seeds
    }
    expected_paths = {shards_dir / f"{arm}_seed{seed}.json" for arm, seed in expected_pairs}
    observed_paths = set(shards_dir.glob("*.json"))
    if observed_paths != expected_paths:
        raise ValueError(
            "shard filename coverage mismatch; "
            f"missing={sorted(str(path) for path in expected_paths - observed_paths)}, "
            f"unexpected={sorted(str(path) for path in observed_paths - expected_paths)}"
        )
    symlinked_shards = sorted(str(path) for path in expected_paths if path.is_symlink())
    if symlinked_shards:
        raise ValueError(f"shard inputs must not be symlinks: {symlinked_shards}")
    if any(not path.is_file() for path in expected_paths):
        raise ValueError("every shard input must be one regular file")
    sorted_paths = sorted(expected_paths)
    shards = [load_shard(path) for path in sorted_paths]
    for path, shard in zip(sorted_paths, shards, strict=True):
        expected_name = f"{shard['config_name']}_seed{shard['seed']}.json"
        if path.name != expected_name:
            raise ValueError(
                "shard filename/payload identity mismatch; "
                f"{path.name!r} contains {expected_name!r}"
            )
    observed_pairs = {(shard["config_name"], shard["seed"]) for shard in shards}
    if observed_pairs != expected_pairs or len(shards) != len(expected_pairs):
        raise ValueError("shard payload arm/seed coverage is not exact")
    first = shards[0]
    for shard in shards:
        if shard["schema"] != SHARD_SCHEMA:
            raise ValueError("all shards must use the strict v2 schema")
        if shard["config"] != EXPECTED_CONFIG:
            raise ValueError(f"unexpected protocol config in shard: {shard['config']}")
        if shard["noise_mode"] != "step" or shard["noise_pool_steps"] is not None:
            raise ValueError("all shards must use exact step noise")
        provenance = cast(dict[str, Any], shard["source_provenance"])
        if (
            provenance.get("git_commit") != source
            or provenance.get("git_tree") != tree
            or provenance.get("uv_lock_sha256") != uv_lock_sha256
            or provenance.get("worktree_clean") is not True
        ):
            raise ValueError(f"shard source provenance mismatch: {provenance}")
        if shard["source_provenance"] != first["source_provenance"]:
            raise ValueError("shards do not share exact source provenance")
        if shard["dataset_provenance"] != first["dataset_provenance"]:
            raise ValueError("shards do not share exact dataset provenance")
        if shard["environment"] != first["environment"]:
            raise ValueError("shards do not share exact runtime provenance")
    environment = cast(dict[str, Any], first["environment"])
    _validate_runtime(environment)
    runner, runner_raw = _strict_json_bytes(runner_receipt)
    _validate_runner_receipt(runner, environment=environment)

    summary_path = namespace / protocol.summary_filename
    if summary_path.is_symlink() or not summary_path.is_file():
        raise ValueError("summary must be one regular non-symlink file")
    summary, summary_raw = _strict_json_bytes(summary_path)
    expected_summary_keys = {
        "schema",
        "evidence_policy",
        "created_unix",
        "protocol_config",
        "environment",
        "noise_mode",
        "noise_pool_steps",
        "control_name",
        "confirmation_threshold",
        "slope_window",
        "n_shards",
        "results",
        "source_provenance",
        "dataset_provenance",
        "shard_manifest",
    }
    _require_exact_keys(summary, expected_summary_keys, context=str(summary_path))
    recomputed = merge_shards(sorted_paths, control_name=protocol.control, slope_window=15)
    recomputed_manifest = recomputed.get("shard_manifest")
    if not isinstance(recomputed_manifest, list):
        raise ValueError("fresh strict-v2 merge did not produce a shard manifest")
    expected_manifest: list[dict[str, Any]] = []
    for raw_entry in recomputed_manifest:
        if not isinstance(raw_entry, dict):
            raise ValueError("fresh strict-v2 merge produced an invalid shard manifest")
        entry = dict(raw_entry)
        raw_path = entry.get("path")
        if not isinstance(raw_path, str) or not raw_path:
            raise ValueError("fresh strict-v2 merge produced an invalid shard path")
        try:
            canonical_path = Path(raw_path).resolve(strict=True)
            entry["path"] = canonical_path.relative_to(root).as_posix()
        except (OSError, ValueError) as exc:
            raise ValueError("fresh strict-v2 merge input escaped the repository root") from exc
        expected_manifest.append(entry)
    expected_manifest_paths = {
        path.relative_to(root).as_posix() for path in expected_paths
    }
    observed_manifest_paths = {entry.get("path") for entry in expected_manifest}
    if observed_manifest_paths != expected_manifest_paths:
        raise ValueError("fresh strict-v2 manifest paths do not match the exact shard namespace")
    _validate_summary_reconstruction(
        summary=summary,
        recomputed=recomputed,
        expected_manifest=expected_manifest,
    )
    if summary["schema"] != SUMMARY_SCHEMA or summary["evidence_policy"] != EXPECTED_POLICY:
        raise ValueError("summary must be a strict-v2 permanently nonpromoting artifact")
    if (
        summary["protocol_config"] != EXPECTED_CONFIG
        or summary["noise_mode"] != "step"
        or summary["noise_pool_steps"] is not None
        or summary["control_name"] != protocol.control
        or summary["n_shards"] != len(expected_pairs)
        or summary["source_provenance"] != first["source_provenance"]
        or summary["dataset_provenance"] != first["dataset_provenance"]
        or summary["environment"] != first["environment"]
    ):
        raise ValueError("summary protocol or provenance binding mismatch")
    results = recomputed["results"]
    if not isinstance(results, list) or len(results) != 2:
        raise ValueError("summary must contain exactly the control and candidate")
    by_name: dict[str, dict[str, Any]] = {}
    for result in results:
        if isinstance(result, dict) and isinstance(result.get("config_name"), str):
            by_name[cast(str, result["config_name"])] = result
    if set(by_name) != {protocol.control, protocol.candidate}:
        raise ValueError(f"summary arm set mismatch: {sorted(by_name)}")
    for name, result in by_name.items():
        if result.get("seeds") != list(protocol.seeds) or result.get("n_seeds") != len(
            protocol.seeds
        ):
            raise ValueError(f"summary seed coverage mismatch for {name}")
    candidate = by_name[protocol.candidate]
    paired = candidate.get("paired_vs_control")
    if not isinstance(paired, dict):
        raise ValueError("candidate summary is missing its paired comparison")
    if paired.get("control") != protocol.control or paired.get("seeds") != list(protocol.seeds):
        raise ValueError("paired comparison does not bind the frozen control/seeds")
    raw_diffs = paired.get("per_seed_diff")
    if not isinstance(raw_diffs, list) or len(raw_diffs) != len(protocol.seeds):
        raise ValueError("paired per-seed difference coverage mismatch")
    diffs = tuple(float(value) for value in raw_diffs)
    mean_diff = float(paired["mean_diff"])
    stderr_diff = float(paired["stderr_diff"])
    outcome = classify_outcome(
        protocol.key,
        mean_diff=mean_diff,
        stderr_diff=stderr_diff,
        per_seed_diff=diffs,
    )
    manifest = summary["shard_manifest"]
    if not isinstance(manifest, list) or len(manifest) != len(expected_pairs):
        raise ValueError("summary shard manifest coverage mismatch")
    manifest_pairs = {(entry.get("config_name"), entry.get("seed")) for entry in manifest}
    if manifest_pairs != expected_pairs:
        raise ValueError("summary shard manifest arm/seed identities mismatch")
    return {
        "schema": "asi.ipmnist_prereg.result_validation.v1",
        "protocol": asdict(protocol),
        "source": source,
        "tree": tree,
        "uv_lock_sha256": uv_lock_sha256,
        "summary": summary_path.relative_to(root).as_posix(),
        "summary_sha256": hashlib.sha256(summary_raw).hexdigest(),
        "mean_diff": mean_diff,
        "stderr_diff": stderr_diff,
        "per_seed_diff": list(diffs),
        "outcome": outcome,
        "runtime": environment,
        "runner": runner,
        "runner_receipt_sha256": hashlib.sha256(runner_raw).hexdigest(),
        "dataset_provenance": first["dataset_provenance"],
    }


def seal_completion_bundle(
    *,
    protocol_key: str,
    root: Path,
    launch_preflight: Path,
    result_validation: Path,
    runner_receipt: Path,
) -> Path:
    """Publish a self-contained, append-only completion record after validation."""

    protocol = protocol_for(protocol_key)
    launch = _strict_json(launch_preflight)
    result = _strict_json(result_validation)
    runner, runner_raw = _strict_json_bytes(runner_receipt)
    if launch.get("schema") != "asi.ipmnist_prereg.launch_preflight.v3":
        raise ValueError("launch preflight has the wrong schema")
    if result.get("schema") != "asi.ipmnist_prereg.result_validation.v1":
        raise ValueError("result validation has the wrong schema")
    expected_protocol = asdict(protocol)
    if (
        _canonical_json(launch.get("protocol")) != _canonical_json(expected_protocol)
        or _canonical_json(result.get("protocol")) != _canonical_json(expected_protocol)
    ):
        raise ValueError("completion inputs do not bind the selected protocol")
    for name in ("source", "tree", "uv_lock_sha256"):
        if launch.get(name) != result.get(name):
            raise ValueError(f"completion inputs disagree on {name}")
    recomputed = validate_result_bundle(
        protocol_key=protocol_key,
        root=root,
        runner_receipt=runner_receipt,
        source=cast(str, result["source"]),
        tree=cast(str, result["tree"]),
        uv_lock_sha256=cast(str, result["uv_lock_sha256"]),
    )
    if _canonical_json(result) != _canonical_json(recomputed):
        raise ValueError("stored result validation does not match a fresh reconstruction")
    resolved_root = root.resolve(strict=True)
    namespace = resolved_root / "outputs" / "ipmnist_screening" / protocol.namespace
    committed_runner = namespace / "runner.v2.json"
    completion_path = namespace / "completion.v1.json"
    if committed_runner.exists() or committed_runner.is_symlink():
        raise FileExistsError(f"runner receipt already exists: {committed_runner}")
    if completion_path.exists() or completion_path.is_symlink():
        raise FileExistsError(f"completion record already exists: {completion_path}")
    with committed_runner.open("xb") as stream:
        stream.write(runner_raw)
    completion = {
        "schema": "asi.ipmnist_prereg.completion.v1",
        "launch_preflight": launch,
        "result_validation": result,
        "runner_receipt": committed_runner.relative_to(resolved_root).as_posix(),
        "runner_receipt_sha256": hashlib.sha256(runner_raw).hexdigest(),
    }
    _write_json(completion_path, completion)
    return completion_path


def _verify_prerequisite_run_artifact(
    *,
    repository: str,
    protocol: Protocol,
    source: str,
    run_id: int,
    run_created_at: str,
    completion_raw: bytes,
    runner_raw: bytes,
    token: str,
) -> dict[str, Any]:
    """Bind committed completion bytes to the one artifact uploaded by the live run."""

    payload = _github_json(
        f"/repos/{repository}/actions/runs/{run_id}/artifacts?per_page=100",
        token=token,
    )
    if not isinstance(payload, dict):
        raise RuntimeError("prerequisite workflow artifact listing is malformed")
    artifacts = payload.get("artifacts")
    total_count = payload.get("total_count")
    if type(total_count) is not int or total_count != 1 or not isinstance(artifacts, list):
        raise RuntimeError("prerequisite workflow must retain exactly one result artifact")
    if len(artifacts) != 1 or not isinstance(artifacts[0], dict):
        raise RuntimeError("prerequisite workflow artifact listing is incomplete")
    artifact = artifacts[0]
    artifact_id = artifact.get("id")
    expected_name = f"ipmnist-{protocol.key}-{source}-{run_id}"
    workflow_run = artifact.get("workflow_run")
    created_at = artifact.get("created_at")
    expires_at = artifact.get("expires_at")
    digest = artifact.get("digest")
    if (
        type(artifact_id) is not int
        or artifact_id <= 0
        or artifact.get("name") != expected_name
        or artifact.get("expired") is not False
        or not isinstance(workflow_run, dict)
        or workflow_run.get("id") != run_id
        or workflow_run.get("head_sha") != source
        or not isinstance(created_at, str)
        or not isinstance(expires_at, str)
        or not isinstance(digest, str)
    ):
        raise RuntimeError("prerequisite workflow result artifact is not canonical")
    run_created = _parse_utc(run_created_at)
    artifact_created = _parse_utc(created_at)
    if artifact_created < run_created:
        raise RuntimeError("prerequisite workflow artifact was created before the workflow run")
    retention = _parse_utc(expires_at) - run_created
    # GitHub's public timestamps are whole-second values; the retention anchor can
    # therefore appear one second later than the run's displayed creation time.
    if retention not in {dt.timedelta(days=90), dt.timedelta(days=90, seconds=1)}:
        raise RuntimeError(
            "prerequisite workflow artifact must have the registered 90-day availability window"
        )
    archive = _github_bytes(
        f"/repos/{repository}/actions/artifacts/{artifact_id}/zip",
        token=token,
    )
    try:
        with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
            members = bundle.infolist()
            names = [member.filename for member in members]
            if len(names) != len(set(names)):
                raise RuntimeError("prerequisite workflow artifact repeats a path")
            namespace = f"outputs/ipmnist_screening/{protocol.namespace}/"

            def exact_member(filename: str) -> zipfile.ZipInfo:
                matches = [
                    member
                    for member in members
                    if member.filename == namespace + filename
                    or member.filename.endswith("/" + namespace + filename)
                ]
                if len(matches) != 1 or matches[0].is_dir():
                    raise RuntimeError(
                        f"prerequisite workflow artifact lacks one exact {filename}"
                    )
                mode = matches[0].external_attr >> 16
                if mode & 0o170000 == 0o120000:
                    raise RuntimeError("prerequisite workflow artifact contains a symlink")
                return matches[0]

            artifact_completion = bundle.read(exact_member("completion.v1.json"))
            artifact_runner = bundle.read(exact_member("runner.v2.json"))
    except (ValueError, zipfile.BadZipFile, KeyError, OSError) as exc:
        raise RuntimeError("prerequisite workflow result artifact is unreadable") from exc
    archive_sha256 = hashlib.sha256(archive).hexdigest()
    if digest != f"sha256:{archive_sha256}":
        raise RuntimeError("prerequisite workflow artifact digest mismatch")
    if artifact_completion != completion_raw or artifact_runner != runner_raw:
        raise RuntimeError("committed prerequisite receipts differ from the live run artifact")
    return {
        "artifact_id": artifact_id,
        "artifact_name": expected_name,
        "artifact_created_at": created_at,
        "artifact_expires_at": expires_at,
        "artifact_retention_days": 90,
        "artifact_archive_sha256": archive_sha256,
    }


def _verify_prerequisite_completion(
    protocol: Protocol,
    *,
    repository: str,
    launch_source: str,
    root: Path | None,
    token: str,
) -> dict[str, Any]:
    """Verify a committed predecessor result before a dependent dispatch."""

    if protocol.prerequisite is None:
        raise RuntimeError("protocol has no prerequisite")
    if root is None:
        raise RuntimeError("repository root is required for prerequisite verification")
    if root.is_symlink():
        raise RuntimeError("repository root must not be a symlink")
    prerequisite = protocol_for(protocol.prerequisite)
    resolved_root = root.resolve(strict=True)
    namespace = resolved_root / "outputs" / "ipmnist_screening" / prerequisite.namespace
    completion_path = namespace / "completion.v1.json"
    if completion_path.is_symlink() or not completion_path.is_file():
        raise RuntimeError("prerequisite completion record is missing")
    completion, completion_raw = _strict_json_bytes(completion_path)
    _require_exact_keys(
        completion,
        {
            "schema",
            "launch_preflight",
            "result_validation",
            "runner_receipt",
            "runner_receipt_sha256",
        },
        context="prerequisite completion",
    )
    launch = completion["launch_preflight"]
    stored_result = completion["result_validation"]
    runner_path_text = completion["runner_receipt"]
    if (
        completion["schema"] != "asi.ipmnist_prereg.completion.v1"
        or not isinstance(launch, dict)
        or not isinstance(stored_result, dict)
        or not isinstance(runner_path_text, str)
    ):
        raise RuntimeError("prerequisite completion record is malformed")
    expected_runner_path = (
        Path("outputs") / "ipmnist_screening" / prerequisite.namespace / "runner.v2.json"
    )
    if runner_path_text != expected_runner_path.as_posix():
        raise RuntimeError("prerequisite runner receipt path is not canonical")
    runner_path = resolved_root / expected_runner_path
    if runner_path.is_symlink() or not runner_path.is_file():
        raise RuntimeError("prerequisite runner receipt is missing")
    runner_raw = runner_path.read_bytes()
    if completion["runner_receipt_sha256"] != hashlib.sha256(runner_raw).hexdigest():
        raise RuntimeError("prerequisite runner receipt digest mismatch")
    if _canonical_json(launch.get("protocol")) != _canonical_json(asdict(prerequisite)):
        raise RuntimeError("prerequisite launch record binds the wrong protocol")
    source = launch.get("source")
    tree = launch.get("tree")
    uv_lock_sha256 = launch.get("uv_lock_sha256")
    if not all(isinstance(value, str) for value in (source, tree, uv_lock_sha256)):
        raise RuntimeError("prerequisite launch source identity is malformed")
    recomputed = validate_result_bundle(
        protocol_key=prerequisite.key,
        root=resolved_root,
        runner_receipt=runner_path,
        source=cast(str, source),
        tree=cast(str, tree),
        uv_lock_sha256=cast(str, uv_lock_sha256),
    )
    if _canonical_json(stored_result) != _canonical_json(recomputed):
        raise RuntimeError("prerequisite result does not match a fresh reconstruction")
    if recomputed.get("outcome") not in {"replicated", "directionally_replicated"}:
        raise RuntimeError(
            "prerequisite result did not establish an all-positive live incumbent"
        )
    run_id = launch.get("run_id")
    run_url = launch.get("run_url")
    if type(run_id) is not int or run_id <= 0:
        raise RuntimeError("prerequisite workflow run ID is malformed")
    expected_run_url = f"https://github.com/{repository}/actions/runs/{run_id}"
    if run_url != expected_run_url:
        raise RuntimeError("prerequisite workflow run URL is not canonical")
    run = _github_json(f"/repos/{repository}/actions/runs/{run_id}", token=token)
    run_created_at = run.get("created_at") if isinstance(run, dict) else None
    if not isinstance(run, dict) or {
        "id": run.get("id"),
        "event": run.get("event"),
        "head_sha": run.get("head_sha"),
        "path": run.get("path"),
        "display_title": run.get("display_title"),
        "run_attempt": run.get("run_attempt"),
        "status": run.get("status"),
        "conclusion": run.get("conclusion"),
        "html_url": run.get("html_url"),
        "created_at_is_string": isinstance(run_created_at, str),
    } != {
        "id": run_id,
        "event": "workflow_dispatch",
        "head_sha": source,
        "path": WORKFLOW_PATH,
        "display_title": f"ipmnist-{prerequisite.key}-{source}",
        "run_attempt": 1,
        "status": "completed",
        "conclusion": "success",
        "html_url": expected_run_url,
        "created_at_is_string": True,
    }:
        raise RuntimeError("prerequisite workflow run is not a canonical successful run")
    issue = _github_json(f"/repos/{repository}/issues/{prerequisite.issue}", token=token)
    if not isinstance(issue, dict) or issue.get("state") != "closed":
        raise RuntimeError("prerequisite issue is not closed")
    issue_closed_at = issue.get("closed_at")
    if not isinstance(issue_closed_at, str):
        raise RuntimeError("prerequisite issue closure timestamp is missing")
    _parse_utc(issue_closed_at)
    run_updated_at = run.get("updated_at")
    if not isinstance(run_updated_at, str) or _parse_utc(run_updated_at) >= _parse_utc(
        issue_closed_at
    ):
        raise RuntimeError("prerequisite issue must close after the successful workflow run")
    artifact = _verify_prerequisite_run_artifact(
        repository=repository,
        protocol=prerequisite,
        source=cast(str, source),
        run_id=run_id,
        run_created_at=cast(str, run_created_at),
        completion_raw=completion_raw,
        runner_raw=runner_raw,
        token=token,
    )
    comparison = _github_json(
        f"/repos/{repository}/compare/{source}...{launch_source}", token=token
    )
    if not isinstance(comparison, dict) or comparison.get("status") != "ahead":
        raise RuntimeError("prerequisite source is not an ancestor of the launch source")
    return {
        "schema": "asi.ipmnist_prereg.prerequisite.v1",
        "protocol": prerequisite.key,
        "completion": completion_path.relative_to(resolved_root).as_posix(),
        "completion_sha256": hashlib.sha256(completion_raw).hexdigest(),
        "source": source,
        "run_id": run_id,
        "run_url": expected_run_url,
        "issue": prerequisite.issue,
        "issue_closed_at": issue_closed_at,
        "outcome": recomputed["outcome"],
        "summary_sha256": recomputed["summary_sha256"],
        **artifact,
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, allow_nan=False, indent=2, sort_keys=True) + "\n")


def _preflight_command(args: argparse.Namespace) -> int:
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        raise RuntimeError("GITHUB_TOKEN is required")
    payload = verify_launch_authorization(
        protocol_key=args.protocol,
        repository=args.repository,
        source=args.source,
        tree=args.tree,
        uv_lock_sha256=args.uv_lock_sha256,
        workflow_blob_sha1=args.workflow_blob_sha1,
        driver_blob_sha1=args.driver_blob_sha1,
        ref_name=args.ref_name,
        run_id=args.run_id,
        run_attempt=args.run_attempt,
        token=token,
        root=args.root,
        owner_authorization=args.owner_authorization,
    )
    _write_json(args.output, payload)
    print(json.dumps(payload, allow_nan=False, sort_keys=True))
    return 0


def _authorize_command(args: argparse.Namespace) -> int:
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        raise RuntimeError("GITHUB_TOKEN is required")
    payload = verify_owner_authorization(
        protocol_key=args.protocol,
        repository=args.repository,
        source=args.source,
        tree=args.tree,
        uv_lock_sha256=args.uv_lock_sha256,
        workflow_blob_sha1=args.workflow_blob_sha1,
        driver_blob_sha1=args.driver_blob_sha1,
        ref_name=args.ref_name,
        run_id=args.run_id,
        run_attempt=args.run_attempt,
        token=token,
    )
    _write_json(args.output, payload)
    print(json.dumps(payload, allow_nan=False, sort_keys=True))
    return 0


def _validate_command(args: argparse.Namespace) -> int:
    payload = validate_result_bundle(
        protocol_key=args.protocol,
        root=args.root,
        runner_receipt=args.runner_receipt,
        source=args.source,
        tree=args.tree,
        uv_lock_sha256=args.uv_lock_sha256,
    )
    _write_json(args.output, payload)
    print(json.dumps(payload, allow_nan=False, sort_keys=True))
    return 0


def _seal_command(args: argparse.Namespace) -> int:
    path = seal_completion_bundle(
        protocol_key=args.protocol,
        root=args.root,
        launch_preflight=args.launch_preflight,
        result_validation=args.result_validation,
        runner_receipt=args.runner_receipt,
    )
    print(path)
    return 0


class _SingleValueAction(argparse.Action):
    """Store a scalar option, rejecting a repeated occurrence.

    Plain ``argparse`` silently keeps the last value when a scalar
    option is given twice, so a duplicated flag (for example from a
    copied command line) would quietly discard the first value
    instead of failing closed like the rest of this CLI.
    """

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: object,
        option_string: str | None = None,
    ) -> None:
        seen = getattr(namespace, "_single_value_options_seen", None)
        if seen is None:
            seen = set()
            namespace._single_value_options_seen = seen
        if self.dest in seen:
            parser.error(f"argument {option_string}: may only be given once")
        seen.add(self.dest)
        setattr(namespace, self.dest, values)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    def add_launch_arguments(command: argparse.ArgumentParser) -> None:
        command.add_argument(
            "--protocol", choices=sorted(PROTOCOLS), required=True,
            action=_SingleValueAction,
        )
        command.add_argument("--repository", required=True, action=_SingleValueAction)
        command.add_argument("--source", required=True, action=_SingleValueAction)
        command.add_argument("--tree", required=True, action=_SingleValueAction)
        command.add_argument("--uv-lock-sha256", required=True, action=_SingleValueAction)
        command.add_argument("--workflow-blob-sha1", required=True, action=_SingleValueAction)
        command.add_argument("--driver-blob-sha1", required=True, action=_SingleValueAction)
        command.add_argument("--ref-name", required=True, action=_SingleValueAction)
        command.add_argument("--run-id", type=int, required=True, action=_SingleValueAction)
        command.add_argument("--run-attempt", type=int, required=True, action=_SingleValueAction)
        command.add_argument("--output", type=Path, required=True, action=_SingleValueAction)

    authorize = subparsers.add_parser("authorize")
    add_launch_arguments(authorize)
    authorize.set_defaults(handler=_authorize_command)
    preflight = subparsers.add_parser("preflight")
    add_launch_arguments(preflight)
    preflight.add_argument("--root", type=Path, required=True, action=_SingleValueAction)
    preflight.add_argument(
        "--owner-authorization", type=Path, required=True,
        action=_SingleValueAction,
    )
    preflight.set_defaults(handler=_preflight_command)

    validate = subparsers.add_parser("validate")
    validate.add_argument(
        "--protocol", choices=sorted(PROTOCOLS), required=True,
        action=_SingleValueAction,
    )
    validate.add_argument("--root", type=Path, required=True, action=_SingleValueAction)
    validate.add_argument("--runner-receipt", type=Path, required=True, action=_SingleValueAction)
    validate.add_argument("--source", required=True, action=_SingleValueAction)
    validate.add_argument("--tree", required=True, action=_SingleValueAction)
    validate.add_argument("--uv-lock-sha256", required=True, action=_SingleValueAction)
    validate.add_argument("--output", type=Path, required=True, action=_SingleValueAction)
    validate.set_defaults(handler=_validate_command)
    seal = subparsers.add_parser("seal")
    seal.add_argument(
        "--protocol", choices=sorted(PROTOCOLS), required=True,
        action=_SingleValueAction,
    )
    seal.add_argument("--root", type=Path, required=True, action=_SingleValueAction)
    seal.add_argument("--launch-preflight", type=Path, required=True, action=_SingleValueAction)
    seal.add_argument("--result-validation", type=Path, required=True, action=_SingleValueAction)
    seal.add_argument("--runner-receipt", type=Path, required=True, action=_SingleValueAction)
    seal.set_defaults(handler=_seal_command)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handler = cast(Any, args.handler)
    return int(handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
