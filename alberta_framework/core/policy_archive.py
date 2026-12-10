"""Byte-bounded immutable policy archive and single-policy controls."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from fractions import Fraction
from types import MappingProxyType
from typing import Literal

_MAX_ARCHIVE_BYTES = 256 * 1024 * 1024
_MAX_ARCHIVE_ENTRIES = 4096
_MAX_IDENTITY_CHARACTERS = 1024
_MAX_POLICY_BYTES = 64 * 1024 * 1024
_MAX_LATENT_WIDTH = 65_536

POLICY_ARCHIVE_PROTOCOL = MappingProxyType(
    {
        "schema": "asi.policy-archive.protocol.v1",
        "paper_revision": "arXiv:2604.15414v1",
        "paper_revision_date": "2026-04-16",
        "adaptation_difference": "generic latent descriptors; no MiniGrid/task archive claim",
        "controls": ("one_model", "fixed_snapshot"),
        "matched_axes": ("seed", "updates", "observations", "policy_queries"),
        "persistent_bytes_accounting_required": True,
        "environment_steps_accounting_required": True,
        "model_queries_accounting_required": True,
        "timing_is_telemetry_only": True,
        "development_only": True,
        "scientific_promotion_allowed": False,
    }
)

ArchiveMode = Literal["diverse_archive", "one_model", "fixed_snapshot"]


@dataclass(frozen=True)
class PolicyEntry:
    identity: str
    policy_bytes: bytes
    latent: tuple[float, ...]
    score: float

    def __post_init__(self) -> None:
        if (
            type(self.identity) is not str
            or not self.identity
            or len(self.identity) > _MAX_IDENTITY_CHARACTERS
        ):
            raise ValueError("identity must be a non-empty string")
        try:
            self.identity.encode("utf-8")
        except UnicodeEncodeError as error:
            raise ValueError("identity must be valid UTF-8 text") from error
        if (
            type(self.policy_bytes) is not bytes
            or not self.policy_bytes
            or len(self.policy_bytes) > _MAX_POLICY_BYTES
        ):
            raise ValueError("policy_bytes must be non-empty exact bytes")
        if (
            type(self.latent) is not tuple
            or not self.latent
            or len(self.latent) > _MAX_LATENT_WIDTH
        ):
            raise ValueError("latent must be a non-empty tuple")
        if any(type(value) is not float or not math.isfinite(value) for value in self.latent):
            raise ValueError("latent values must be finite floats")
        if type(self.score) is not float or not math.isfinite(self.score):
            raise ValueError("score must be a finite float")

    @property
    def persistent_bytes(self) -> int:
        """Canonical retained payload: identity UTF-8, policy, latent, and score."""
        return (
            len(self.identity.encode("utf-8"))
            + len(self.policy_bytes)
            + 8 * len(self.latent)
            + 8
        )


@dataclass(frozen=True)
class BoundedPolicyArchive:
    """Pure archive reducer with an exact serialized-policy byte ceiling."""

    byte_budget: int
    min_latent_distance: float
    mode: ArchiveMode = "diverse_archive"
    entries: tuple[PolicyEntry, ...] = ()

    def __post_init__(self) -> None:
        if (
            type(self.byte_budget) is not int
            or self.byte_budget < 1
            or self.byte_budget > _MAX_ARCHIVE_BYTES
        ):
            raise ValueError("byte_budget must be in [1, 256 MiB]")
        if (
            type(self.min_latent_distance) is not float
            or not math.isfinite(self.min_latent_distance)
            or self.min_latent_distance < 0.0
        ):
            raise ValueError("min_latent_distance must be a finite non-negative float")
        if type(self.mode) is not str or self.mode not in {
            "diverse_archive",
            "one_model",
            "fixed_snapshot",
        }:
            raise ValueError("unknown archive mode")
        if type(self.entries) is not tuple or len(self.entries) > _MAX_ARCHIVE_ENTRIES:
            raise ValueError("entries must be an exact tuple of PolicyEntry values")
        if self.mode != "diverse_archive" and len(self.entries) > 1:
            raise ValueError("single-policy control modes accept at most one entry")
        retained_bytes = 0
        identities: set[str] = set()
        latent_width: int | None = None
        for entry in self.entries:
            if type(entry) is not PolicyEntry:
                raise ValueError("entries must be an exact tuple of PolicyEntry values")
            if latent_width is None:
                latent_width = len(entry.latent)
            elif len(entry.latent) != latent_width:
                raise ValueError("all latent descriptors must have equal width")
            retained_bytes += entry.persistent_bytes
            if retained_bytes > self.byte_budget:
                raise ValueError("entries exceed byte budget")
            if entry.identity in identities:
                raise ValueError("entry identities must be unique")
            identities.add(entry.identity)

    @property
    def persistent_bytes(self) -> int:
        return sum(entry.persistent_bytes for entry in self.entries)

    @staticmethod
    def _exact_squared_distance(
        left: tuple[float, ...], right: tuple[float, ...]
    ) -> Fraction:
        total = Fraction(0)
        for x, y in zip(left, right, strict=True):
            if x != y:
                diff = Fraction(x) - Fraction(y)
                total += diff * diff
        return total

    def _nearest_index_and_within_threshold(
        self, query: tuple[float, ...]
    ) -> tuple[int, bool]:
        distances = tuple(math.dist(query, entry.latent) for entry in self.entries)
        min_dist = min(distances)
        candidate_indices = [
            idx for idx, dist in enumerate(distances) if dist == min_dist
        ]
        exact_min_sq: Fraction | None = None
        if len(candidate_indices) > 1 or math.isinf(min_dist):
            nearest = min(
                candidate_indices,
                key=lambda idx: self._exact_squared_distance(
                    query, self.entries[idx].latent
                ),
            )
        else:
            nearest = candidate_indices[0]
        if self.min_latent_distance <= 0.0:
            return nearest, False
        nearest_dist = distances[nearest]
        if math.isinf(nearest_dist):
            exact_min_sq = self._exact_squared_distance(
                query, self.entries[nearest].latent
            )
            threshold_sq = Fraction(self.min_latent_distance) ** 2
            return nearest, exact_min_sq < threshold_sq
        tol = max(
            math.ulp(self.min_latent_distance), math.ulp(nearest_dist)
        ) * 8.0
        if abs(nearest_dist - self.min_latent_distance) <= tol:
            exact_min_sq = self._exact_squared_distance(
                query, self.entries[nearest].latent
            )
            threshold_sq = Fraction(self.min_latent_distance) ** 2
            return nearest, exact_min_sq < threshold_sq
        return nearest, nearest_dist < self.min_latent_distance

    def _within_threshold_indices(self, query: tuple[float, ...]) -> tuple[int, ...]:
        """Indices of retained entries strictly inside ``min_latent_distance``.

        Uses the same exact-rational fallback as the nearest-entry check so
        overflowed or threshold-adjacent float64 distances cannot misclassify
        an entry as separated.
        """
        if self.min_latent_distance <= 0.0:
            return ()
        threshold_sq: Fraction | None = None
        within: list[int] = []
        for idx, entry in enumerate(self.entries):
            dist = math.dist(query, entry.latent)
            if math.isinf(dist):
                if threshold_sq is None:
                    threshold_sq = Fraction(self.min_latent_distance) ** 2
                if self._exact_squared_distance(query, entry.latent) < threshold_sq:
                    within.append(idx)
                continue
            tol = max(math.ulp(self.min_latent_distance), math.ulp(dist)) * 8.0
            if abs(dist - self.min_latent_distance) <= tol:
                if threshold_sq is None:
                    threshold_sq = Fraction(self.min_latent_distance) ** 2
                if self._exact_squared_distance(query, entry.latent) < threshold_sq:
                    within.append(idx)
            elif dist < self.min_latent_distance:
                within.append(idx)
        return tuple(within)

    def retrieve_nearest(self, latent: tuple[float, ...]) -> PolicyEntry | None:
        """Return the first nearest retained policy for an exact latent query."""
        if (
            type(latent) is not tuple
            or not latent
            or len(latent) > _MAX_LATENT_WIDTH
            or any(type(value) is not float or not math.isfinite(value) for value in latent)
        ):
            raise ValueError("query latent must be a non-empty tuple of finite floats")
        if not self.entries:
            return None
        if len(latent) != len(self.entries[0].latent):
            raise ValueError("query latent width must match retained entries")
        nearest, _ = self._nearest_index_and_within_threshold(latent)
        return self.entries[nearest]

    def add(self, entry: PolicyEntry) -> BoundedPolicyArchive:
        """Return the deterministic successor archive."""
        if type(entry) is not PolicyEntry:
            raise ValueError("entry must be an exact PolicyEntry")
        if any(old.identity == entry.identity for old in self.entries):
            raise ValueError("entry identity already exists")
        if entry.persistent_bytes > self.byte_budget:
            raise ValueError("candidate would exceed byte budget")
        candidates: tuple[PolicyEntry, ...]
        if self.mode == "fixed_snapshot" and self.entries:
            return self
        if self.mode == "one_model":
            candidates = (entry,)
        elif not self.entries:
            candidates = (entry,)
        else:
            if len(entry.latent) != len(self.entries[0].latent):
                raise ValueError("all latent descriptors must have equal width")
            within = self._within_threshold_indices(entry.latent)
            if within:
                # The candidate cannot coexist with any entry inside the
                # separation threshold. It is admitted only by outscoring
                # and evicting every such entry; replacing just the nearest
                # would leave a retained pair closer than
                # min_latent_distance.
                if entry.score <= max(self.entries[idx].score for idx in within):
                    return self
                evicted = frozenset(within)
                retained = [
                    old for idx, old in enumerate(self.entries) if idx not in evicted
                ]
                retained.insert(within[0], entry)
                candidates = tuple(retained)
            else:
                if len(self.entries) >= _MAX_ARCHIVE_ENTRIES:
                    raise ValueError("candidate would exceed archive entry limit")
                if self.persistent_bytes + entry.persistent_bytes > self.byte_budget:
                    raise ValueError("candidate would exceed byte budget")
                candidates = self.entries + (entry,)
        if sum(item.persistent_bytes for item in candidates) > self.byte_budget:
            raise ValueError("candidate would exceed byte budget")
        return replace(self, entries=candidates)
