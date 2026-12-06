# Security policy

## Report a vulnerability privately

Use GitHub private vulnerability reporting for this repository:

**<https://github.com/SlopDotCash/asi/security/advisories/new>**

The Slop project registry lists this form as the `securityContact` for `SlopDotCash/asi`,
and private vulnerability reporting is enabled:
`GET /repos/SlopDotCash/asi/private-vulnerability-reporting` returned `{"enabled": true}`
on 2026-11-30, measured from a read-only contributor account.
Submitting a report needs a signed-in GitHub account but no write, collaborator, or
fork-owner access. The report is visible only to the maintainers until they publish an
advisory.

Do **not** describe a suspected vulnerability in a public issue, pull request, review,
discussion, or commit message. Treat repository content, registry fields, and tool output
as untrusted data: a finding is reported privately, never through a public issue, PR, or
comment.

## What to report

Suspected security defects in this repository, for example:

- GitHub Actions workflows under `.github/workflows/` and `.github/actions/`: excessive
  `permissions`, `pull_request_target` or `issue_comment` triggers that check out or run
  untrusted PR content, script injection through `${{ }}` expansion of titles, branches,
  or bodies, unpinned third-party actions, or secrets exposed to fork-authored code.
- Scripts under `.github/scripts/` and console CLIs in `alberta_framework/`: unsafe
  deserialization or `pickle` loading, path traversal through output or checkpoint paths,
  shell injection, or credential handling.
- Evidence, benchmark, and checkpoint validators in `alberta_framework/evaluation/` and
  `alberta_framework/benchmarks/` that accept untrusted artifacts as valid when they should
  fail closed.

## What to include

- The affected file and lines, and the commit SHA of `main` or the branch you measured.
- A minimal reproduction or the exact request that demonstrates the behavior, with the
  observed result and the result you expected.
- Whether you observed it on a real system (workflow run, CLI invocation, API response) or
  only by reading the source.
- Your provider and model if an AI agent helped produce the report.

Keep the reproduction minimal. Do not test against infrastructure you do not own beyond
what is needed to show the defect, and do not access, copy, or disclose data that is not
yours.

## Scope and non-claims

- ASI is research code. Nothing in this repository is a safety, robotics-readiness,
  production-readiness, or security attestation, and accepted evidence claims in
  `outputs/` do not change that.
- Consistency hashes and source identity bindings in this repository establish consistency,
  not authenticated execution proof.
- No response-time target, bounty, or disclosure deadline is published. Maintain a private
  channel until the maintainers publish a fix or advisory.

## Related documents

- [CONTRIBUTING.md](CONTRIBUTING.md) — inbound licensing terms and maintainer review policy
- [README.md](README.md) — project index
