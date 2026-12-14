"""Runtime-profile path fields must be canonical and outside scratch roots.

The import-shadow contract is supposed to pin the workload cwd (and its
``src`` trusted source) outside the writable scratch roots ``/tmp`` and
``/run``, and the native inventory root check already rejects ``/tmp``
exactly and ``..`` components.  But the cwd check only rejected the
``/tmp/`` and ``/run/`` prefixes, so ``cwd="/tmp"`` itself, ``"//tmp"``
(POSIX double-slash, which ``PurePosixPath.as_posix`` preserves),
``"/opt/../tmp"`` and other non-canonical spellings were accepted; the
native root and base ``sys.path`` entries likewise accepted ``//tmp``
spellings that evade the prefix checks.
"""

from __future__ import annotations

import copy

import pytest
from test_runtime_profile import _matched_gpu_profile

from alberta_framework.benchmarks.runtime_profile import (
    validate_environment_runtime_profile,
)


def _set_cwd(profile: dict[str, object], cwd: str) -> None:
    shadow = profile["import_shadow_contract"]  # type: ignore[assignment]
    shadow["cwd"] = cwd
    shadow["trusted_source_path"] = cwd + "/src"
    workload = shadow["workload_sys_path_contract"]
    workload["cwd_append_path"] = cwd
    workload["ordered_prefix"][1]["path"] = cwd + "/src"


@pytest.mark.parametrize(
    "cwd",
    [
        "/tmp",
        "/run",
        "//tmp",
        "//opt/continual-foragax-agents",
        "/opt/../tmp",
        "/opt/./continual-foragax-agents",
        "/opt/continual-foragax-agents/",
    ],
)
def test_noncanonical_or_scratch_cwd_is_rejected(cwd: str) -> None:
    profile = copy.deepcopy(_matched_gpu_profile())
    _set_cwd(profile, cwd)
    with pytest.raises(ValueError, match="import-shadow isolation"):
        validate_environment_runtime_profile(profile)


def test_root_cwd_double_slash_trusted_source_is_rejected() -> None:
    # "/" itself is canonical and outside the scratch roots, so it does not
    # belong in the parametrize list above.  But the contract pins
    # trusted_source_path to cwd + "/src", so a root cwd forces the
    # non-canonical double-slash spelling "//src", which must be rejected
    # (the old prefix-only checks accepted it).
    profile = copy.deepcopy(_matched_gpu_profile())
    _set_cwd(profile, "/")
    shadow = profile["import_shadow_contract"]  # type: ignore[assignment]
    assert shadow["trusted_source_path"] == "//src"
    with pytest.raises(ValueError, match="import-shadow isolation"):
        validate_environment_runtime_profile(profile)


@pytest.mark.parametrize("root", ["//tmp", "//opt/venv"])
def test_double_slash_native_inventory_root_is_rejected(root: str) -> None:
    profile = copy.deepcopy(_matched_gpu_profile())
    profile["dependency_contract"]["native_runtime_inventory_root"] = root  # type: ignore[index]
    with pytest.raises(ValueError, match="native inventory root"):
        validate_environment_runtime_profile(profile)


@pytest.mark.parametrize(
    "path",
    ["//tmp/python3.12", "/opt/../tmp/python3.12", "//usr/lib/python3.12"],
)
def test_noncanonical_base_sys_path_entry_is_rejected(path: str) -> None:
    profile = copy.deepcopy(_matched_gpu_profile())
    entry = profile["import_shadow_contract"]["base_sys_path_contract"][0]  # type: ignore[index]
    entry["path"] = path
    entry["resolved_path"] = path
    with pytest.raises(ValueError, match="base sys.path isolation"):
        validate_environment_runtime_profile(profile)


def test_canonical_profile_still_validates() -> None:
    profile = copy.deepcopy(_matched_gpu_profile())
    assert validate_environment_runtime_profile(profile)
