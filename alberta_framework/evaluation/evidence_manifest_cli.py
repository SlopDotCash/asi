"""CLI for the versioned, fail-closed evidence-claim manifest."""

from __future__ import annotations

import argparse
import os
import secrets
import sys
from collections.abc import Sequence
from pathlib import Path

from alberta_framework.evaluation.evidence_manifest import (
    REPO_ROOT,
    build_evidence_manifest,
    evidence_manifest_exit_code,
    evidence_manifest_json,
)

DEFAULT_OUTPUT = REPO_ROOT / "outputs/evidence_manifest.json"


def _resolved_new_output(path: Path) -> Path:
    expanded = path.expanduser()
    resolved = expanded.resolve()
    canonical = DEFAULT_OUTPUT.expanduser().resolve()
    if resolved == canonical:
        raise FileExistsError(
            f"refusing to write pinned canonical artifact path: {resolved}; "
            "pass --output with a new path"
        )
    if os.path.lexists(expanded) or os.path.lexists(resolved):
        raise FileExistsError(
            f"refusing to overwrite existing output path: {resolved}; "
            "pass --output with a new path"
        )
    return resolved


def _publish_new_output(output_path: Path, serialized: str) -> None:
    """Publish a complete manifest at a new path, or leave no file there.

    Writing directly to the requested path would leave a truncated manifest
    behind on a failed write, and the no-overwrite rule would then refuse
    every retry to that path. Stage beside it and hard-link into place:
    the link fails if the path appeared meanwhile, so an existing file is
    still never overwritten.
    """
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    while True:
        temporary = output_path.parent / f".{output_path.name}.{secrets.token_hex(8)}.tmp"
        try:
            descriptor = os.open(temporary, flags, 0o666)
        except FileExistsError:
            continue
        break
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, output_path)
    finally:
        temporary.unlink(missing_ok=True)


def _emit_error(error: OSError) -> None:
    sys.stderr.write(f"error: {error}\n")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate every registered evidence claim and distinguish accepted, "
            "valid-rejection, not-run, invalid, and nonpromoting evidence."
        )
    )
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument(
        "--output",
        type=Path,
        help=(
            "optionally write the versioned JSON manifest to a new path as well as "
            f"printing it; {DEFAULT_OUTPUT} and existing paths are never overwritten"
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Validate registered artifacts without running scientific protocols."""

    args = _parser().parse_args(argv)
    output_path: Path | None = None
    if args.output is not None:
        try:
            output_path = _resolved_new_output(args.output)
        except OSError as error:
            _emit_error(error)
            return 2

    manifest = build_evidence_manifest(args.root)
    serialized = evidence_manifest_json(manifest)
    if output_path is not None:
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            _publish_new_output(output_path, serialized)
        except OSError as error:
            _emit_error(error)
            return 2
    sys.stdout.write(serialized)
    return evidence_manifest_exit_code(manifest)


if __name__ == "__main__":
    raise SystemExit(main())
