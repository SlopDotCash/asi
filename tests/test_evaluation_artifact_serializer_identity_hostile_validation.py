"""Hostile serializer identities must fail closed in the evidence artifacts.

The five strict evidence-artifact modules expose canonical-byte and
human-readable JSON serializers typed as taking a ``Mapping``, but none
gated the identity: a ``list``/``str``/``None`` was silently serialized
(``artifact_json("x")`` returned ``'"x"\\n'``), a ``dict`` subclass or
``OrderedDict`` was accepted despite the exact-type discipline used by
the builders/loaders/writers/validators, and a non-dict ``Mapping``
leaked json's bare ``TypeError``.  All internal callers (builders,
writers, CLIs, digest checks) pass exact dicts, so requiring the exact
type is fail-closed without changing valid behaviour.  The IA,
multiagent, and FTL validators now also catch the digest
``TypeError``/``ValueError`` like the recurring/scale validators
already did, so a non-canonical nested content mapping yields an
invalid validation instead of escaping as an exception.
"""

from __future__ import annotations

from collections import OrderedDict
from types import MappingProxyType
from typing import Any

import pytest

from alberta_framework.evaluation.continual_ia_artifact import (
    canonical_content_bytes as ia_canonical,
)
from alberta_framework.evaluation.continual_ia_artifact import (
    ia_artifact_json,
)
from alberta_framework.evaluation.continual_multiagent_artifact import (
    artifact_json as multiagent_artifact_json,
)
from alberta_framework.evaluation.continual_multiagent_artifact import (
    canonical_content_bytes as multiagent_canonical,
)
from alberta_framework.evaluation.ftl_decision_artifact import (
    artifact_json as ftl_artifact_json,
)
from alberta_framework.evaluation.ftl_decision_artifact import (
    canonical_scientific_bytes as ftl_canonical,
)
from alberta_framework.evaluation.recurring_feature_artifact import (
    artifact_json as recurring_artifact_json,
)
from alberta_framework.evaluation.recurring_feature_artifact import (
    canonical_scientific_bytes as recurring_canonical,
)
from alberta_framework.evaluation.scale_robust_feature_artifact import (
    artifact_json as scale_artifact_json,
)
from alberta_framework.evaluation.scale_robust_feature_artifact import (
    canonical_scientific_bytes as scale_canonical,
)

pytestmark = pytest.mark.unit

_CANONICAL = (
    ia_canonical,
    multiagent_canonical,
    ftl_canonical,
    recurring_canonical,
    scale_canonical,
)
_JSON = (
    ia_artifact_json,
    multiagent_artifact_json,
    ftl_artifact_json,
    recurring_artifact_json,
    scale_artifact_json,
)


class _HostileDict(dict):  # type: ignore[type-arg]
    def keys(self):  # type: ignore[no-untyped-def]
        raise AssertionError("hostile keys() must not be consulted")

    def items(self):  # type: ignore[no-untyped-def]
        raise AssertionError("hostile items() must not be consulted")


def _bad_identities() -> tuple[Any, ...]:
    return (
        _HostileDict(a=1),
        OrderedDict(a=1),
        MappingProxyType({"a": 1}),
        [("a", 1)],
        "a",
        None,
        1,
    )


@pytest.mark.parametrize("canonical", _CANONICAL)
def test_canonical_bytes_require_exact_dict(canonical: Any) -> None:
    assert canonical({"b": 1, "a": [True, None]}) == b'{"a":[true,null],"b":1}'
    assert canonical({}) == b"{}"
    for bad in _bad_identities():
        with pytest.raises(TypeError, match="exact dictionary"):
            canonical(bad)


@pytest.mark.parametrize("serialize", _JSON)
def test_artifact_json_requires_exact_dict(serialize: Any) -> None:
    rendered = serialize({"b": 1, "a": 2})
    assert rendered.endswith("\n")
    assert rendered.index('"a"') < rendered.index('"b"')
    for bad in _bad_identities():
        with pytest.raises(TypeError, match="exact dictionary"):
            serialize(bad)
