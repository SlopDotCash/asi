"""Checkpoint utilities for saving and loading learner state.

Provides ``save_checkpoint`` and ``load_checkpoint`` for persisting any
learner state (``LearnerState``, ``MLPLearnerState``, ``MultiHeadMLPState``,
``TDLearnerState``) to disk using ``orbax-checkpoint``.

The caller provides a *template* state (from ``learner.init()``) to
``load_checkpoint`` so the tree structure is known at load time.

For loading just metadata without a template (e.g. to read learner config
before constructing the template), use ``load_checkpoint_metadata``.

Examples
--------
```python
import jax.random as jr
from alberta_framework import MultiHeadMLPLearner, save_checkpoint, load_checkpoint

learner = MultiHeadMLPLearner(n_heads=5, hidden_sizes=(64, 64))
state = learner.init(feature_dim=20, key=jr.key(42))

# Save (creates a checkpoint directory at the given path)
save_checkpoint(state, "agent.ckpt", metadata={"epoch": 1})

# Load (template provides tree structure)
template = learner.init(feature_dim=20, key=jr.key(0))
loaded_state, meta = load_checkpoint(template, "agent.ckpt")
assert meta["epoch"] == 1

# Load metadata only (no template needed)
meta = load_checkpoint_metadata("agent.ckpt")
assert meta["epoch"] == 1
```
"""

import json
import os
import stat as stat_module
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp

from alberta_framework._bounded_containers import (
    require_bounded_container_tree,
    require_json_text_nesting,
)
from alberta_framework._strict_json import load_strict_json_object_from_text

# Stamped into checkpoint metadata on save, but deliberately NOT validated on
# load: compatibility is enforced structurally instead, by restoring into the
# caller-provided template PyTree (orbax raises ValueError on a tree
# mismatch). The stamp is provenance for external tooling and any future
# migration path.
_FORMAT_VERSION = 2

# Internal metadata key — stripped from user-facing metadata
_VERSION_KEY = "_format_version"
_EMPTY_ARRAYS_KEY = "_empty_array_leaves"
# Same ceiling as security._JSON_MAX_DEPTH. Origin json.dumps RecursionErrors
# on a 10_000-deep metadata nest and cannot reject it as ValueError.
_JSON_MAX_DEPTH = 32
_JSON_MAX_NODES = 4096
# Orbax JsonRestore json.loads the on-disk metadata file with no nest
# preflight. Origin RecursionErrors a 16_000-deep object nest.
_JSON_MAX_BYTES = 16 * 1024 * 1024
_ON_DISK_METADATA_NAME = "metadata"


def _is_empty_array(value: object) -> bool:
    return isinstance(value, (jax.Array, np.ndarray)) and value.size == 0


def _orbax_compatible_tree(tree: Any) -> Any:
    """Represent empty leaves with typed sentinels Orbax can serialize.

    Empty arrays contain no payload bytes. Their exact shapes and dtypes come
    from the caller's restore template, so a one-element sentinel carries only
    the leaf type through Orbax without weakening structural restoration.
    """

    def compatible(leaf: Any) -> Any:
        if not _is_empty_array(leaf):
            return leaf
        if isinstance(leaf, jax.Array):
            return jnp.zeros((1,), dtype=leaf.dtype)
        return np.zeros((1,), dtype=leaf.dtype)

    return jax.tree.map(compatible, tree)


def _empty_array_manifest(tree: Any) -> list[dict[str, Any] | None] | None:
    """Describe exact empty leaves so sentinels cannot alias real data."""

    manifest: list[dict[str, Any] | None] = []
    has_empty = False
    for leaf in jax.tree.leaves(tree):
        if not _is_empty_array(leaf):
            manifest.append(None)
            continue
        has_empty = True
        manifest.append({"shape": list(leaf.shape), "dtype": str(leaf.dtype)})
    return manifest if has_empty else None


def _restore_empty_arrays(template: Any, restored: Any, manifest: object) -> Any:
    """Validate and reinstate exact empty leaves from checkpoint metadata."""

    template_leaves = jax.tree.leaves(template)
    if manifest is None:
        if any(_is_empty_array(leaf) for leaf in template_leaves):
            raise ValueError("checkpoint does not identify its empty array leaves")
        return restored
    if type(manifest) is not list or len(manifest) != len(template_leaves):
        raise ValueError("checkpoint empty array manifest does not match the state tree")

    for expected, raw_spec in zip(template_leaves, manifest, strict=True):
        if raw_spec is None:
            if _is_empty_array(expected):
                raise ValueError("checkpoint state leaf is nonempty but template leaf is empty")
            continue
        if type(raw_spec) is not dict or set(raw_spec) != {"shape", "dtype"}:
            raise ValueError("checkpoint empty array manifest is invalid")
        raw_shape = raw_spec["shape"]
        raw_dtype = raw_spec["dtype"]
        if (
            not _is_empty_array(expected)
            or type(raw_shape) is not list
            or any(type(dimension) is not int or dimension < 0 for dimension in raw_shape)
            or type(raw_dtype) is not str
            or list(expected.shape) != raw_shape
            or str(expected.dtype) != raw_dtype
        ):
            raise ValueError("checkpoint empty array leaf does not match the restore template")

    return jax.tree.map(
        lambda expected, actual: expected if _is_empty_array(expected) else actual,
        template,
        restored,
    )


def _validate_restore_template(path: Path, template: Any) -> None:
    """Reject shape or explicit array-dtype conversion before Orbax restore."""

    saved_tree = ocp.StandardCheckpointHandler().metadata(path / "state").tree
    saved_leaves = jax.tree.leaves(saved_tree)
    # Orbax records the saved tree in its serialized form, where NamedTuple
    # fields are keyed and ordered by name. Serialize the template the same
    # way so leaves pair by key path rather than by NamedTuple field order.
    template_leaves = jax.tree.leaves(ocp.tree.serialize_tree(template))
    if len(saved_leaves) != len(template_leaves):
        raise ValueError("checkpoint state leaf count does not match the restore template")

    for index, (saved, expected) in enumerate(
        zip(saved_leaves, template_leaves, strict=True)
    ):
        if hasattr(expected, "shape") and hasattr(expected, "dtype"):
            if jnp.issubdtype(expected.dtype, jax.dtypes.prng_key):
                key_data = jax.random.key_data(expected)
                expected_shape = tuple(key_data.shape)
                expected_dtype = str(key_data.dtype)
            else:
                expected_shape = tuple(expected.shape)
                expected_dtype = str(expected.dtype)
        else:
            expected_array = np.asarray(expected)
            expected_shape = expected_array.shape
            expected_dtype = None
        saved_shape = tuple(saved.shape)
        saved_dtype = str(saved.dtype)
        if saved_shape != expected_shape or (
            expected_dtype is not None and saved_dtype != expected_dtype
        ):
            raise ValueError(
                f"checkpoint state leaf {index} has shape {saved_shape} and dtype "
                f"{saved_dtype}; restore template requires shape {expected_shape} and "
                f"dtype {expected_dtype or 'its scalar type'}"
            )


def _copy_mapping(payload: object, *, name: str) -> dict[str, Any]:
    if not issubclass(type(payload), Mapping):
        raise ValueError(f"{name} must be a mapping")
    try:
        values = dict(cast(Mapping[str, Any], payload))
    except Exception as error:
        raise ValueError(f"{name} must be a readable mapping") from error
    if any(type(key) is not str for key in values):
        raise ValueError(f"{name} keys must be exact strings")
    return values


def _require_path(value: object, *, name: str = "checkpoint path") -> Path:
    if type(value) is str:
        return Path(value).absolute()
    if isinstance(value, Path) and type(value).__module__.startswith("pathlib"):
        return Path(value).absolute()
    raise ValueError(f"{name} must be an exact str or Path")


def _json_children(value: object) -> Iterable[object] | None:
    if type(value) is list:
        return cast(list[object], value)
    if type(value) is dict:
        return cast(dict[object, object], value).values()
    return None


def _on_disk_metadata_path(path: Path) -> Path:
    return path / _ON_DISK_METADATA_NAME / _ON_DISK_METADATA_NAME


def _preflight_on_disk_metadata(path: Path) -> None:
    """Reject ambiguous, symlinked, or deep metadata JSON before Orbax ``json.loads``."""

    meta_path = _on_disk_metadata_path(path)
    meta_dir = meta_path.parent
    try:
        dir_metadata = os.lstat(meta_dir)
    except FileNotFoundError:
        return
    except OSError as error:
        raise ValueError("checkpoint metadata directory is not readable") from error
    if (
        not stat_module.S_ISDIR(dir_metadata.st_mode)
        or getattr(dir_metadata, "st_reparse_tag", 0)
        == getattr(stat_module, "IO_REPARSE_TAG_MOUNT_POINT", -1)
    ):
        raise ValueError("checkpoint metadata directory must be a regular directory")

    dir_fd: int | None = None
    descriptor = -1
    target: str | Path = meta_path
    try:
        if (
            os.open in os.supports_dir_fd
            and os.stat in os.supports_dir_fd
            and os.stat in os.supports_follow_symlinks
        ):
            dir_flags = (
                os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_DIRECTORY", 0)
            )
            dir_fd = os.open(meta_dir, dir_flags)
            opened_dir = os.fstat(dir_fd)
            if not stat_module.S_ISDIR(opened_dir.st_mode) or not os.path.samestat(
                opened_dir, dir_metadata
            ):
                raise ValueError(
                    "checkpoint metadata directory must remain the same regular directory"
                )
            target = meta_path.name

        try:
            path_metadata = (
                os.lstat(meta_path)
                if dir_fd is None
                else os.stat(target, dir_fd=dir_fd, follow_symlinks=False)
            )
        except FileNotFoundError:
            return
        if not stat_module.S_ISREG(path_metadata.st_mode):
            raise ValueError("checkpoint metadata must be a regular file")

        descriptor = os.open(
            target,
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
            dir_fd=dir_fd,
        )
        opened_metadata = os.fstat(descriptor)
        if (
            not stat_module.S_ISREG(opened_metadata.st_mode)
            or opened_metadata.st_dev != path_metadata.st_dev
            or opened_metadata.st_ino != path_metadata.st_ino
        ):
            raise ValueError("checkpoint metadata must remain the same regular file")
        if not os.path.samestat(os.lstat(meta_dir), dir_metadata):
            raise ValueError("checkpoint metadata directory changed during preflight")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            raw = stream.read(_JSON_MAX_BYTES + 1)
    except OSError as error:
        raise ValueError("checkpoint metadata must be a readable regular file") from error
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        if dir_fd is not None:
            os.close(dir_fd)
    if len(raw) > _JSON_MAX_BYTES:
        raise ValueError("checkpoint metadata exceeds the JSON byte limit")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError("checkpoint metadata must be valid UTF-8") from error
    try:
        require_json_text_nesting(
            text,
            max_depth=_JSON_MAX_DEPTH,
            name="checkpoint metadata",
        )
    except ValueError as exc:
        if "nesting limit" not in str(exc):
            raise
        raise ValueError("checkpoint metadata exceeds the JSON nesting limit") from exc
    try:
        load_strict_json_object_from_text(text, label="checkpoint metadata")
    except ValueError as exc:
        message = str(exc)
        if message in {
            "non-finite JSON number is forbidden",
            "non-standard JSON numeric constant is forbidden",
        }:
            raise ValueError("checkpoint metadata must be JSON-safe and finite") from exc
        if message.endswith("payload must contain one JSON object"):
            raise ValueError("checkpoint metadata must be a mapping") from exc
        raise


def _preflight_on_disk_state(path: Path) -> None:
    """Reject symlinks and special files at or below ``<checkpoint>/state``.

    Only the ``state`` subtree is walked; ``path`` itself, its parents and the
    metadata file are not. The walk runs before Orbax opens the files, so it
    covers a static artifact (for example an unpacked archive), not a writer
    that swaps entries during the load. A missing ``state`` directory raises
    ``FileNotFoundError``, as a missing checkpoint does.
    """

    state_path = path / "state"
    pending = [state_path]
    while pending:
        directory = pending.pop()
        try:
            directory_stat = directory.lstat()
        except FileNotFoundError as error:
            raise FileNotFoundError(f"checkpoint state not found: {directory}") from error
        except OSError as error:
            raise ValueError(f"checkpoint state path is not readable: {directory}") from error
        if stat_module.S_ISLNK(directory_stat.st_mode) or not stat_module.S_ISDIR(
            directory_stat.st_mode
        ):
            raise ValueError(f"checkpoint state path must be a regular directory: {directory}")

        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    try:
                        entry_stat = entry.stat(follow_symlinks=False)
                    except OSError as error:
                        raise ValueError(
                            f"checkpoint state entry is not readable: {entry.path}"
                        ) from error
                    if stat_module.S_ISDIR(entry_stat.st_mode):
                        pending.append(Path(entry.path))
                    elif not stat_module.S_ISREG(entry_stat.st_mode):
                        raise ValueError(
                            "checkpoint state entry must be a regular file or directory: "
                            f"{entry.path}"
                        )
        except OSError as error:
            raise ValueError(
                f"checkpoint state directory is not readable: {directory}"
            ) from error


def _require_exact_metadata_keys(metadata: dict[str, Any]) -> None:
    """Reject nested object keys that JSON serialization would coerce.

    ``json.dumps`` silently stringifies int/bool/None/float keys, so
    ``{"metrics": {1: "a", "1": "b"}}`` serializes with duplicate ``"1"``
    keys: the checkpoint saves, then the strict load preflight rejects its
    own metadata as a duplicate-key payload. A lone coerced key likewise
    reloads with a different type than it was saved with. Top-level keys
    are already exact-checked by ``_copy_mapping``; nested objects (also
    inside lists/tuples, which serialize as JSON arrays) need the same
    gate at every depth.
    """

    pending: list[object] = [metadata]
    seen: set[int] = set()
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            if id(value) in seen:
                continue
            seen.add(id(value))
            for key, item in dict.items(value):
                if type(key) is not str:
                    raise ValueError(
                        "checkpoint metadata keys must be exact strings "
                        "at every depth"
                    )
                pending.append(item)
        elif isinstance(value, (list, tuple)):
            if id(value) in seen:
                continue
            seen.add(id(value))
            pending.extend(value)


def _require_json_safe_metadata(metadata: dict[str, Any]) -> None:
    """Reject metadata that cannot round-trip as finite JSON."""
    try:
        require_bounded_container_tree(
            metadata,
            children=_json_children,
            max_depth=_JSON_MAX_DEPTH,
            max_nodes=_JSON_MAX_NODES,
            name="checkpoint metadata",
            kind="JSON",
        )
    except ValueError as exc:
        if "maximum JSON nesting depth" not in str(exc):
            raise
        raise ValueError("checkpoint metadata exceeds the JSON nesting limit") from exc
    _require_exact_metadata_keys(metadata)
    try:
        serialized = json.dumps(metadata, allow_nan=False)
    except RecursionError as exc:
        raise ValueError("checkpoint metadata exceeds the JSON nesting limit") from exc
    except (TypeError, ValueError) as exc:
        raise ValueError("checkpoint metadata must be JSON-safe and finite") from exc
    if len(serialized.encode("utf-8")) > _JSON_MAX_BYTES:
        raise ValueError("checkpoint metadata exceeds the JSON byte limit")


def save_checkpoint(
    state: Any,
    path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Save learner state to disk.

    Creates a checkpoint directory at ``path`` containing the serialized
    state PyTree and optional user metadata as JSON.

    Args:
        state: Any learner state (LearnerState, MLPLearnerState,
            MultiHeadMLPState, TDLearnerState)
        path: Path for the checkpoint directory.
        metadata: Optional user metadata dict to store alongside
            the checkpoint (e.g. epoch, learner config, etc.)
    """
    path = _require_path(path)

    if metadata is None:
        meta_to_save: dict[str, Any] = {}
    else:
        meta_to_save = _copy_mapping(metadata, name="checkpoint metadata")
    _require_json_safe_metadata(meta_to_save)
    meta_to_save.pop(_EMPTY_ARRAYS_KEY, None)
    meta_to_save[_VERSION_KEY] = _FORMAT_VERSION
    empty_array_manifest = _empty_array_manifest(state)
    if empty_array_manifest is not None:
        meta_to_save[_EMPTY_ARRAYS_KEY] = empty_array_manifest
    # Re-check the exact dict Orbax writes: the version key and manifest
    # add bytes, so user metadata just under the limit could otherwise
    # still produce a checkpoint the load preflight refuses.
    _require_json_safe_metadata(meta_to_save)
    path.parent.mkdir(parents=True, exist_ok=True)

    with ocp.Checkpointer(ocp.CompositeCheckpointHandler()) as ckptr:
        ckptr.save(
            str(path),
            args=ocp.args.Composite(
                state=ocp.args.StandardSave(_orbax_compatible_tree(state)),
                metadata=ocp.args.JsonSave(meta_to_save),
            ),
        )


def load_checkpoint(
    state_template: Any,
    path: str | Path,
) -> tuple[Any, dict[str, Any]]:
    """Load checkpoint into a state matching the template's tree structure.

    The template state (from ``learner.init()``) provides the PyTree
    structure for deserialization.

    Args:
        state_template: A state of the same type and structure as the
            saved state. Typically created via ``learner.init()`` with
            the same architecture.
        path: Path to the checkpoint directory.

    Returns:
        Tuple of ``(loaded_state, user_metadata)`` where ``user_metadata``
        is the dict passed to ``save_checkpoint``, or an empty dict if
        none was provided.

    Raises:
        FileNotFoundError: If checkpoint directory doesn't exist
        ValueError: If state structure doesn't match template
    """
    path = _require_path(path)

    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    _preflight_on_disk_state(path)
    _preflight_on_disk_metadata(path)
    try:
        compatible_template = _orbax_compatible_tree(state_template)
        _validate_restore_template(path, compatible_template)
        with ocp.Checkpointer(ocp.CompositeCheckpointHandler()) as ckptr:
            loaded = ckptr.restore(
                str(path),
                args=ocp.args.Composite(
                    state=ocp.args.StandardRestore(compatible_template),
                    metadata=ocp.args.JsonRestore(),
                ),
            )
    except ValueError as e:
        raise ValueError(
            f"State structure mismatch. "
            f"Ensure the learner architecture matches the saved checkpoint. "
            f"Original error: {e}"
        ) from e

    raw_metadata = loaded.metadata
    user_metadata = _copy_mapping(raw_metadata, name="checkpoint metadata")
    user_metadata.pop(_VERSION_KEY, None)
    empty_array_manifest = user_metadata.pop(_EMPTY_ARRAYS_KEY, None)
    _require_json_safe_metadata(user_metadata)
    return (
        _restore_empty_arrays(state_template, loaded.state, empty_array_manifest),
        user_metadata,
    )


def load_checkpoint_metadata(path: str | Path) -> dict[str, Any]:
    """Load only the user metadata from a checkpoint, without a state template.

    This is useful when metadata contains configuration needed to construct
    the state template (e.g. learner_config in rlsecd).

    Args:
        path: Path to the checkpoint directory.

    Returns:
        The user metadata dict, or an empty dict if none was stored.

    Raises:
        FileNotFoundError: If checkpoint directory doesn't exist
    """
    path = _require_path(path)

    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    _preflight_on_disk_metadata(path)
    with ocp.Checkpointer(ocp.CompositeCheckpointHandler()) as ckptr:
        loaded = ckptr.restore(
            str(path),
            args=ocp.args.Composite(
                metadata=ocp.args.JsonRestore(),
            ),
        )

    raw_metadata = loaded.metadata
    user_metadata = _copy_mapping(raw_metadata, name="checkpoint metadata")
    user_metadata.pop(_VERSION_KEY, None)
    user_metadata.pop(_EMPTY_ARRAYS_KEY, None)
    _require_json_safe_metadata(user_metadata)
    return user_metadata


def checkpoint_exists(path: str | Path) -> bool:
    """Check whether a checkpoint exists at the given path.

    Args:
        path: Path to check for a checkpoint directory.

    Returns:
        True if a checkpoint directory exists at the path.
    """
    path = _require_path(path)
    # Orbax checkpoints are directories containing a state/ subdirectory
    return path.is_dir() and (path / "state").is_dir()
