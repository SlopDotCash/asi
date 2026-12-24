import pytest

from alberta_framework.core.policy_archive import (
    POLICY_ARCHIVE_PROTOCOL,
    BoundedPolicyArchive,
    PolicyEntry,
)


def _entry(name: str, latent: tuple[float, ...], score: float, size: int = 4) -> PolicyEntry:
    return PolicyEntry(identity=name, policy_bytes=bytes(size), latent=latent, score=score)


def test_diverse_archive_respects_exact_byte_budget() -> None:
    archive = BoundedPolicyArchive(byte_budget=58, min_latent_distance=0.5)
    archive = archive.add(_entry("a", (0.0, 0.0), 1.0))
    archive = archive.add(_entry("b", (1.0, 0.0), 2.0))
    assert archive.persistent_bytes == 58
    with pytest.raises(ValueError, match="byte budget"):
        archive.add(_entry("c", (0.0, 1.0), 3.0))


def test_nearby_policy_only_replaces_on_higher_score() -> None:
    archive = BoundedPolicyArchive(byte_budget=32, min_latent_distance=0.5).add(
        _entry("a", (0.0,), 1.0)
    )
    assert archive.add(_entry("low", (0.1,), 0.5)) == archive
    improved = archive.add(_entry("high", (0.1,), 2.0))
    assert [entry.identity for entry in improved.entries] == ["high"]


def test_one_model_and_fixed_snapshot_controls() -> None:
    one = BoundedPolicyArchive(byte_budget=21, min_latent_distance=0.0, mode="one_model")
    one = one.add(_entry("a", (0.0,), 1.0)).add(_entry("b", (1.0,), 0.0))
    assert [entry.identity for entry in one.entries] == ["b"]
    fixed = BoundedPolicyArchive(byte_budget=21, min_latent_distance=0.0, mode="fixed_snapshot")
    fixed = fixed.add(_entry("a", (0.0,), 1.0)).add(_entry("b", (1.0,), 2.0))
    assert [entry.identity for entry in fixed.entries] == ["a"]


@pytest.mark.parametrize("mode", ["one_model", "fixed_snapshot"])
def test_single_policy_controls_reject_adopted_multi_entry_state(mode: str) -> None:
    first = _entry("first", (0.0,), 1.0)
    second = _entry("second", (1.0,), 2.0)

    with pytest.raises(ValueError, match="single-policy control"):
        BoundedPolicyArchive(
            byte_budget=1024,
            min_latent_distance=0.0,
            mode=mode,  # type: ignore[arg-type]
            entries=(first, second),
        )


def test_archive_rejects_duplicate_identity() -> None:
    archive = BoundedPolicyArchive(byte_budget=42, min_latent_distance=0.0).add(
        _entry("a", (0.0,), 1.0)
    )
    with pytest.raises(ValueError, match="identity already exists"):
        archive.add(_entry("a", (1.0,), 2.0))


def test_archive_preflights_host_dimensions() -> None:
    with pytest.raises(ValueError, match="256 MiB"):
        BoundedPolicyArchive(byte_budget=256 * 1024 * 1024 + 1, min_latent_distance=0.0)
    with pytest.raises(ValueError, match="identity"):
        _entry("x" * 1025, (0.0,), 1.0)
    with pytest.raises(ValueError, match="UTF-8"):
        _entry("\ud800", (0.0,), 1.0)
    entry = _entry("a", (0.0,), 1.0)
    with pytest.raises(ValueError, match="exact tuple"):
        BoundedPolicyArchive(
            byte_budget=256 * 1024 * 1024,
            min_latent_distance=0.0,
            entries=(entry,) * 4097,
        )


def test_diverse_archive_retrieves_nearest_latent_deterministically() -> None:
    first = _entry("first", (0.0, 0.0), 1.0)
    tied = _entry("tied", (2.0, 0.0), 2.0)
    archive = BoundedPolicyArchive(
        byte_budget=1024,
        min_latent_distance=0.1,
        entries=(first, tied),
    )

    assert archive.retrieve_nearest((1.0, 0.0)) is first
    with pytest.raises(ValueError, match="latent width"):
        archive.retrieve_nearest((1.0,))
    with pytest.raises(ValueError, match="finite float"):
        archive.retrieve_nearest((float("nan"), 0.0))


def test_empty_archive_has_no_nearest_policy() -> None:
    archive = BoundedPolicyArchive(byte_budget=1024, min_latent_distance=0.1)
    assert archive.retrieve_nearest((0.0, 0.0)) is None


def test_protocol_is_nonpromoting() -> None:
    assert POLICY_ARCHIVE_PROTOCOL["paper_revision"] == "arXiv:2604.15414v1"
    assert POLICY_ARCHIVE_PROTOCOL["controls"] == ("one_model", "fixed_snapshot")
    assert POLICY_ARCHIVE_PROTOCOL["scientific_promotion_allowed"] is False


@pytest.mark.parametrize(
    "query,far,near",
    [
        ((0.0,), (2e200,), (1e200,)),
        ((0.0,), (2e-200,), (1e-200,)),
        ((1e308,), (-1e308,), (-9e307,)),
        ((1e308, 0.0), (1e308, 2e-200), (1e308, 1e-200)),
    ],
)
def test_nearest_archive_preserves_finite_extreme_distances(query, far, near) -> None:
    first = _entry("far", far, 1.0)
    second = _entry("near", near, 1.0)
    archive = BoundedPolicyArchive(
        byte_budget=1024, min_latent_distance=0.0, entries=(first, second)
    )
    assert archive.retrieve_nearest(query) is second


def test_archive_constructor_enforces_equal_latent_width() -> None:
    narrow = _entry("a", (0.0,), 1.0)
    wide = _entry("b", (1.0, 2.0), 2.0)
    with pytest.raises(ValueError, match="all latent descriptors must have equal width"):
        BoundedPolicyArchive(byte_budget=1024, min_latent_distance=1.0, entries=(narrow, wide))


def test_control_modes_accept_varying_latent_widths_across_steps() -> None:
    one = BoundedPolicyArchive(byte_budget=1024, min_latent_distance=0.0, mode="one_model")
    one = one.add(_entry("a", (0.0,), 1.0)).add(_entry("b", (1.0, 2.0), 2.0))
    assert [entry.identity for entry in one.entries] == ["b"]

    fixed = BoundedPolicyArchive(byte_budget=1024, min_latent_distance=0.0, mode="fixed_snapshot")
    fixed = fixed.add(_entry("a", (0.0,), 1.0)).add(_entry("b", (1.0, 2.0), 2.0))
    assert [entry.identity for entry in fixed.entries] == ["a"]


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_archive_add_preserves_separation_across_scales(scale: float) -> None:
    first = _entry("first", (0.0,), 1.0)
    second = _entry("second", (scale,), 2.0)
    archive = BoundedPolicyArchive(
        byte_budget=1024, min_latent_distance=scale / 2.0, entries=(first,)
    )
    assert archive.add(second).entries == (first, second)


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_archive_add_replaces_actual_nearest_across_scales(scale: float) -> None:
    far = _entry("far", (3.0 * scale,), 1.0)
    near = _entry("near", (scale,), 2.0)
    improved = _entry("improved", (0.0,), 3.0)
    archive = BoundedPolicyArchive(
        byte_budget=1024, min_latent_distance=2.0 * scale, entries=(far, near)
    )
    assert archive.add(improved).entries == (far, improved)
    assert archive.entries == (far, near)


def test_archive_exact_distance_breaks_multiscale_ties_and_add_overflows() -> None:
    far = _entry("far", (-1e308, 2e290), 1.0)
    near = _entry("near", (-1e308, 1e290), 2.0)
    archive = BoundedPolicyArchive(
        byte_budget=1024, min_latent_distance=1.5e308, entries=(far, near)
    )
    assert archive.retrieve_nearest((1e308, 0.0)) is near

    far_unit = _entry("far_unit", (1.0, 2e-200), 1.0)
    near_unit = _entry("near_unit", (1.0, 1e-200), 2.0)
    unit_archive = BoundedPolicyArchive(
        byte_budget=1024, min_latent_distance=1.0, entries=(far_unit, near_unit)
    )
    assert unit_archive.retrieve_nearest((0.0, 0.0)) is near_unit
    # Both distances are strictly > 1.0 (sqrt(1 + 1e-400) > 1.0), so (0.0, 0.0) appends!
    added = unit_archive.add(_entry("origin", (0.0, 0.0), 3.0))
    assert [e.identity for e in added.entries] == ["far_unit", "near_unit", "origin"]

    # When float64 math.dist ties across multiscale coordinates, exact ordering picks near.
    multiscale_archive = BoundedPolicyArchive(
        byte_budget=1024,
        min_latent_distance=1.5e308,
        entries=(
            _entry("far_ms", (1e308, 2e290), 1.0),
            _entry("near_ms", (1e308, 1e290), 2.0),
        ),
    )
    # "better" is within min_latent_distance of BOTH retained entries
    # (~1e308 < 1.5e308), so admitting it evicts both; retaining far_ms
    # beside it would leave a pair closer than the separation threshold.
    replaced = multiscale_archive.add(_entry("better", (0.0, 0.0), 5.0))
    assert [e.identity for e in replaced.entries] == ["better"]

    empty = BoundedPolicyArchive(byte_budget=1024, min_latent_distance=0.0)
    with pytest.raises(ValueError, match="query latent"):
        empty.retrieve_nearest((0.0,) * 65_537)



def test_diverse_archive_replacement_preserves_min_separation() -> None:
    # Built solely through add(): a@0 and b@9 are separated by >= 6.
    archive = BoundedPolicyArchive(byte_budget=1024, min_latent_distance=6.0)
    archive = archive.add(_entry("a", (0.0,), 1.0)).add(_entry("b", (9.0,), 1.0))
    # c@4.5 is within 6.0 of BOTH retained entries. Replacing only the
    # nearest would leave a pair 4.5 apart, below min_latent_distance.
    improved = archive.add(_entry("c", (4.5,), 2.0))
    assert [entry.identity for entry in improved.entries] == ["c"]


def test_diverse_archive_candidate_must_outscore_every_close_entry() -> None:
    archive = BoundedPolicyArchive(byte_budget=1024, min_latent_distance=6.0)
    archive = archive.add(_entry("a", (0.0,), 1.0)).add(_entry("b", (9.0,), 3.0))
    # c outscores a but not b, and cannot coexist with either: no admission.
    assert archive.add(_entry("c", (4.5,), 2.0)) == archive
