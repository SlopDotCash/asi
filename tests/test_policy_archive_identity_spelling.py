import pytest

from alberta_framework.core.policy_archive import PolicyEntry


@pytest.mark.parametrize(
    "identity",
    [" policy-a", "policy-a ", " policy-a ", "policy\na", "policy\ta", "policy\x7fa"],
)
def test_policy_entry_rejects_padded_or_control_identity(identity: str) -> None:
    with pytest.raises(ValueError, match="non-empty string"):
        PolicyEntry(
            identity=identity,
            policy_bytes=b"policy",
            latent=(0.0,),
            score=0.0,
        )


def test_policy_entry_accepts_plain_identity() -> None:
    entry = PolicyEntry(
        identity="policy-a",
        policy_bytes=b"policy",
        latent=(0.0,),
        score=0.0,
    )
    assert entry.identity == "policy-a"
