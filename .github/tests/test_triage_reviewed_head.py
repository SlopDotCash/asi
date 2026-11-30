"""Exercise the privileged triage steps without credentials or network calls."""

import json
import os
import re
import shutil
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

SHA = "a" * 40
OTHER_SHA = "b" * 40
BASE_SHA = "c" * 40
WORKFLOW = Path(__file__).resolve().parents[1] / "workflows" / "claude-pr-triage.yml"
FETCH_STEP = "Fetch PR data (as data, not code)"
AUTHOR_STEP = "Check author write access"
TRIAGE_STEP = "Parse verdict"
RESEARCH_PARSE_STEP = "Parse research verdict"
INCOMPLETE_STEP = "Flag an incomplete review for human review"
MALICIOUS_STEP = "Close malicious PR and block author"
DOWNGRADE_STEP = "Downgrade gated auto-merge to human review"
POST_STEP = "Post research review and label manual review"
MERGE_STEP = "Merge the reviewed PR"
# Steps of the read-only `review` job; everything else runs in `act`.
REVIEW_JOB_STEPS = (FETCH_STEP, TRIAGE_STEP, RESEARCH_PARSE_STEP)
CHECK_PATH = (
    f"repos/fixture/repo/commits/{SHA}/check-runs"
    "?check_name=ci-ok&filter=latest&per_page=100"
)
CI_CHECK = {
    "id": 1, "name": "ci-ok", "head_sha": SHA,
    "status": "completed", "conclusion": "success", "app": {"slug": "github-actions"},
}

STUBS = r"""
git() {
  case "$1" in
    fetch) printf '%s\n' "$*" > "$WORKDIR/fetch-args" ;;
    rev-parse) printf '%s\n' "$BASE_SHA" ;;
    diff)
      case "$*" in
        *"$BASE_SHA...$METADATA_HEAD") ;;
        *) return 97 ;;
      esac
      case "$*" in
        *--name-only*) printf '%s\0' "$DIFF_PATH" ;;
        *) if [ "$OVERSIZED" = 1 ]; then
             head -c 400001 /dev/zero | tr '\000' 'x'
           else
             printf 'fixture diff\n'
           fi ;;
      esac ;;
    *) return 97 ;;
  esac
}
gh() {
  if [ "$1 $2" = "pr view" ]; then
    case "$*" in
      *--jq*) printf '%s\n' "$LIVE_HEAD" ;;
      *) cat "$WORKDIR/metadata-response.json" ;;
    esac
  elif [ "$1" = api ] && [ "$2 $3" = "--method PUT" ]; then
    printf '%s\n' "$*" >> "$WORKDIR/merge-calls"
    printf '%s\n' "$4" >> "$WORKDIR/api-paths"
    case "$*" in
      *"sha=$LIVE_HEAD -f merge_method=squash"*) ;;
      *) return 1 ;;
    esac
    if [ "$DIRECT_FAILURE" = 1 ]; then return 1; fi
    printf 'true\n'
  elif [ "$1 $2 $3" = "api -X PUT" ]; then
    printf '%s\n' "$4" >> "$WORKDIR/block-calls"
  elif [ "$1" = api ]; then
    printf '%s\n' "$2" >> "$WORKDIR/api-paths"
    case "$2 $3 $4" in
      "$CHECK_PATH  ") cat "$WORKDIR/checks-response.json" ;;
      "repos/$REPO/pulls/$PR_NUMBER --jq .base.ref") printf '%s\n' "$LIVE_BASE_REF" ;;
      "repos/$REPO/branches/main --jq .commit.sha") printf '%s\n' "$LIVE_BASE_SHA" ;;
      "repos/$REPO/collaborators/fixture-author/permission --jq .permission")
        if [ "$AUTHOR_PERMISSION" = error ]; then return 1; fi
        printf '%s\n' "$AUTHOR_PERMISSION" ;;
      *) return 97 ;;
    esac
  elif [ "$1 $2" = "pr close" ]; then
    printf '%s\n' "$*" >> "$WORKDIR/close-calls"
  elif [ "$1 $2" = "pr edit" ]; then
    printf '%s\n' "$*" >> "$WORKDIR/edit-calls"
  elif [ "$1 $2" = "pr comment" ]; then
    printf '%s\n' "$*" >> "$WORKDIR/comment-calls"
  elif [ "$1 $2" = "pr review" ]; then
    printf '%s\n' "$*" >> "$WORKDIR/review-calls"
    # GitHub rejects a blank review body (HTTP 422), as the real client does.
    grep -q '[^[:space:]]' "${*: -1}" || return 1
  else
    return 97
  fi
}
# The workflow backs off between retries; the stubs fail or succeed at once.
sleep() { :; }
"""


def shell_step(name):
    """The `run` script of the step called `name`, from whichever job has it."""
    section = WORKFLOW.read_text(encoding="utf-8").split(f"      - name: {name}\n", 1)[1]
    section = section.split("\n      - name:", maxsplit=1)[0]
    # The last step of a job is followed by the next job's two-space header.
    section = re.split(r"\n(?=\S|  \S)", section, 1)[0]
    return textwrap.dedent(section.split("        run: |\n", maxsplit=1)[1])


class TriageHeadTests(unittest.TestCase):
    def run_step(
        self, name, *, live=SHA, metadata=SHA, reviewed=SHA, direct_failure=False,
        protected=False, diff_path="README.md", oversized=False, base_branch="main",
        reviewed_base_ref="main", reviewed_base_sha=BASE_SHA, live_base_ref="main",
        live_base_sha=BASE_SHA, check_runs=(CI_CHECK,), triage_outcome="success",
        triage_conclusion="success", research_outcome="success", research_conclusion="success",
        triage_verdict='{"verdict":"auto_merge"}', research_verdict='{"verdict":"merge"}',
        review="fixture review\n", author_permission="write", author_write=True,
        author="fixture-author", posted_verdict="merge", research_body="fixture review\n",
        review_result="failure", reasons="", admin_token="",
    ):
        bash = os.environ.get("TRIAGE_TEST_BASH") or shutil.which("bash")
        jq = os.environ.get("TRIAGE_TEST_JQ") or shutil.which("jq")
        self.assertTrue(bash and jq, "bash and jq are required")
        with tempfile.TemporaryDirectory(prefix="triage-head-") as temporary:
            root = Path(temporary)
            fixtures = {
                "metadata-response.json": json.dumps({
                    "headRefOid": metadata, "baseRefName": base_branch,
                    "author": {"login": "fixture-author"},
                }),
                "checks-response.json": json.dumps({"check_runs": check_runs}),
                "verdict.json": triage_verdict,
                "research_verdict.json": research_verdict,
                "review.md": review,
                "changed_files.txt": "README.md\n",
            }
            for filename, contents in fixtures.items():
                (root / filename).write_text(contents, encoding="utf-8")
            script = root / "step.sh"
            script.write_text(STUBS + shell_step(name), encoding="utf-8", newline="\n")
            env = {key: os.environ[key] for key in ("SYSTEMROOT", "WINDIR") if key in os.environ}
            env.update({
                "PATH": os.pathsep.join((str(Path(jq).parent), str(Path(bash).parent),
                                         "/usr/bin", "/bin")),
                "WORKDIR": root.as_posix(),
                "GITHUB_OUTPUT": (root / "github-output").as_posix(),
                "LIVE_HEAD": live, "METADATA_HEAD": metadata or "", "BASE_SHA": BASE_SHA,
                "DEFAULT_BRANCH": "main", "DIFF_PATH": diff_path,
                "CHECK_PATH": CHECK_PATH,
                "LIVE_BASE_REF": live_base_ref, "LIVE_BASE_SHA": live_base_sha,
                "OVERSIZED": "1" if oversized else "0",
                "DIRECT_FAILURE": "1" if direct_failure else "0",
                "TRIAGE_OUTCOME": triage_outcome, "TRIAGE_CONCLUSION": triage_conclusion,
                "RESEARCH_OUTCOME": research_outcome,
                "RESEARCH_CONCLUSION": research_conclusion,
                "PROTECTED_PATHS": "true" if protected else "false",
                "AUTHOR_PERMISSION": author_permission,
                "AUTHOR_WRITE": "true" if author_write else "false",
                "PR_NUMBER": "1", "REPO": "fixture/repo", "MSYS_NO_PATHCONV": "1",
                "AUTHOR": author, "RESEARCH_VERDICT": posted_verdict,
                "REVIEW_BODY": research_body, "REVIEW_RESULT": review_result,
                "REASONS": reasons,
            })
            if admin_token:
                env["ADMIN_TOKEN"] = admin_token
            if reviewed is not None:
                env["REVIEWED_HEAD"] = reviewed
            if reviewed_base_ref is not None:
                env["REVIEWED_BASE_REF"] = reviewed_base_ref
            if reviewed_base_sha is not None:
                env["REVIEWED_BASE_SHA"] = reviewed_base_sha
            run = subprocess.run(
                [bash, "--noprofile", "--norc", "-e", str(script)],
                env=env, capture_output=True, text=True, timeout=10,
            )
            files = {
                file.name: file.read_text(encoding="utf-8")
                for file in root.iterdir()
                if file.is_file() and file.name != "step.sh"
            }
            return run, files

    def test_fetch_pins_paths_and_patch_to_the_same_commit(self):
        run, files = self.run_step(FETCH_STEP)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(files["fetch-args"], f"fetch --no-tags origin {SHA}\n")
        self.assertIn(f"reviewed_head={SHA}\n", files["github-output"])
        self.assertIn("reviewed_base_ref=main\n", files["github-output"])
        self.assertIn(f"reviewed_base_sha={BASE_SHA}\n", files["github-output"])
        self.assertEqual(files["changed_files.txt"], "README.md\n")
        self.assertEqual(files["diff.patch"], "fixture diff\n")
        self.assertIn("protected=false", files["github-output"])
        self.assertIn("author=fixture-author\n", files["github-output"])
        # The read-only job reports the author; only the write job judges them.
        self.assertNotIn("author_write", files["github-output"])
        self.assertNotIn("collaborators", files.get("api-paths", ""))

    def test_write_job_checks_author_write_access(self):
        for permission, expected in (("admin", "true"), ("write", "true"), ("read", "false"),
                                      ("none", "false"), ("error", "false")):
            with self.subTest(permission=permission):
                run, files = self.run_step(AUTHOR_STEP, author_permission=permission)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertEqual(files["github-output"], f"author_write={expected}\n")
                self.assertIn("repos/fixture/repo/collaborators/fixture-author/permission",
                              files["api-paths"])

    def test_auto_merge_never_bypasses_the_merge_gates(self):
        for opts, comments in (
            ({"protected": True}, ["never auto-merged"]),
            ({"author_write": False}, ["never merged without a maintainer"]),
            ({"protected": True, "author_write": False},
             ["never auto-merged", "never merged without a maintainer"]),
        ):
            with self.subTest(opts=opts):
                run, files = self.run_step(DOWNGRADE_STEP, **opts)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertIn("--add-label needs-human-review", files["edit-calls"])
                self.assertEqual(len(files["comment-calls"].splitlines()), len(comments))
                for text in comments:
                    self.assertIn(text, files["comment-calls"])

    def test_fetch_flags_protected_paths(self):
        for path in (
            ".github", ".github/workflows/fixture.yml", "outputs", "outputs/fixture.json",
            ".claude", ".claude/settings.json", ".husky", ".husky/pre-commit",
            ".mcp.json", ".claude.json", ".gitmodules", ".gitattributes", ".ripgreprc",
            "CLAUDE.md", "CLAUDE.local.md", "AGENTS.md", "VENDORING.md", "pyproject.toml",
            "alberta_framework/evaluation/evidence_manifest.py",
        ):
            with self.subTest(path=path):
                run, files = self.run_step(FETCH_STEP, diff_path=path)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertIn("protected=true", files["github-output"])

    def test_fetch_fails_closed_on_unsafe_inputs(self):
        for opts in (
            {"live": OTHER_SHA}, {"metadata": None}, {"metadata": ""},
            {"metadata": f"{SHA}\nINJECTED=value"}, {"base_branch": "feature"},
            {"diff_path": ".github/workflows/with\nnewline"}, {"oversized": True},
        ):
            with self.subTest(opts=opts):
                run, files = self.run_step(FETCH_STEP, **opts)
                self.assertNotEqual(run.returncode, 0)
                self.assertNotIn("github-output", files)

    def test_same_head_uses_one_exact_direct_merge(self):
        run, files = self.run_step(MERGE_STEP)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(files["api-paths"].splitlines(), [
            CHECK_PATH, "repos/fixture/repo/pulls/1", "repos/fixture/repo/branches/main",
            "repos/fixture/repo/pulls/1/merge",
        ])
        self.assertIn(f"sha={SHA} -f merge_method=squash", files["merge-calls"])
        self.assertNotIn("edit-calls", files)

    def test_changed_head_or_blocked_merge_needs_manual_review(self):
        for opts in ({"live": OTHER_SHA}, {"direct_failure": True}):
            with self.subTest(opts=opts):
                run, files = self.run_step(MERGE_STEP, **opts)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertEqual(len(files["merge-calls"].splitlines()), 1)
                self.assertIn(f"sha={SHA}", files["merge-calls"])
                self.assertIn("--add-label needs-human-review", files["edit-calls"])

    def test_missing_reviewed_refs_disallow_merge(self):
        for field in ("reviewed", "reviewed_base_ref", "reviewed_base_sha"):
            with self.subTest(field=field):
                run, files = self.run_step(MERGE_STEP, **{field: None})
                self.assertNotEqual(run.returncode, 0)
                self.assertNotIn("merge-calls", files)

    def test_changed_base_needs_manual_review(self):
        for opts in ({"live_base_ref": "feature"}, {"live_base_sha": OTHER_SHA}):
            with self.subTest(opts=opts):
                run, files = self.run_step(MERGE_STEP, **opts)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertNotIn("merge-calls", files)
                self.assertIn("--add-label needs-human-review", files["edit-calls"])

    def test_missing_or_unsuccessful_head_ci_needs_manual_review(self):
        for checks in (
            [], [{**CI_CHECK, "name": "elsewhere"}], [{**CI_CHECK, "head_sha": OTHER_SHA}],
            [{**CI_CHECK, "app": {"slug": "other-app"}}],
            [{**CI_CHECK, "conclusion": "failure"}],
            [CI_CHECK, {**CI_CHECK, "id": 2, "status": "in_progress", "conclusion": None}],
        ):
            with self.subTest(checks=checks):
                run, files = self.run_step(MERGE_STEP, check_runs=checks)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertNotIn("merge-calls", files)
                self.assertIn("--add-label needs-human-review", files["edit-calls"])

    def test_classification_needs_both_success_signals_and_valid_verdict(self):
        for opts in (
            {}, {"triage_outcome": "failure"}, {"triage_conclusion": "failure"},
            {"triage_conclusion": ""}, {"triage_verdict": "[]"},
        ):
            with self.subTest(opts=opts):
                run, files = self.run_step(TRIAGE_STEP, **opts)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertEqual(files["github-output"].splitlines()[0],
                                 "verdict=needs_research" if opts else "verdict=auto_merge")

    def test_classification_passes_only_bounded_single_line_reasons(self):
        for verdict, expected in (
            ('{"verdict":"malicious","reasons":"line one\\nline two"}', "line one line two"),
            ('{"verdict":"malicious","reasons":["a", "b\\nc"]}', "a b c"),
            ('{"verdict":"malicious","reasons":"' + "x" * 1000 + '"}', "x" * 800),
            ('{"verdict":"malicious"}', ""),
            ("[]", ""),
        ):
            with self.subTest(verdict=verdict[:40]):
                run, files = self.run_step(TRIAGE_STEP, triage_verdict=verdict)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertEqual(files["github-output"].splitlines()[1], f"reasons={expected}")

    def test_research_failure_or_empty_report_disallows_merge(self):
        for opts in (
            {"research_outcome": "failure"}, {"research_conclusion": "failure"},
            {"research_conclusion": ""}, {"review": ""},
            {"review": "fixture review\nresearch_body_eof\n"},
            {"review": "x" * 70000}, {"review": " \n\t\n"},
        ):
            with self.subTest(opts=opts):
                run, files = self.run_step(RESEARCH_PARSE_STEP, **opts)
                self.assertNotEqual(run.returncode, 0)
                self.assertNotIn("github-output", files)

    def test_research_parse_reports_verdict_and_bounded_body(self):
        # The body is cut at a line boundary under 60,000 bytes and always
        # ends in a newline, so the delimiter stands alone on the last line
        # of the job output. A file without a final newline keeps its last
        # line. A cut body ends with a marker whose 56 bytes (57 with its
        # newline) come out of the same bound: (60,000 - 57) // 21 = 2,854
        # lines fit, 2,855 do not. A line over the bound cuts the text there.
        marker = "\n*(Automated review text cut at the 60,000-byte bound.)*" + "\n"
        line = "x" * 20 + "\n"
        for opts, body in (({}, "fixture review\n"),
                           ({"research_verdict": "[]"}, "fixture review\n"),
                           ({"research_verdict": '{"verdict":"other"}'}, "fixture review\n"),
                           ({"review": "fixture review"}, "fixture review\n"),
                           ({"review": line * 2854}, line * 2854),
                           ({"review": line * 2855}, line * 2854 + marker),
                           ({"review": line * 3000}, line * 2854 + marker),
                           ({"review": "first line\n" + "y" * 70000},
                            "first line\n" + marker)):
            with self.subTest(opts=list(opts)):
                run, files = self.run_step(RESEARCH_PARSE_STEP, **opts)
                self.assertEqual(run.returncode, 0, run.stderr)
                verdict = "manual_review" if "research_verdict" in opts else "merge"
                output = files["github-output"]
                self.assertEqual(output, f"verdict={verdict}\nbody<<research_body_eof\n{body}"
                                           "research_body_eof\n")
                self.assertEqual(output.splitlines().count("research_body_eof"), 1)
                self.assertLessEqual(len(body.encode()), 60000)

    def test_research_first_line_bound_is_59942_bytes(self):
        # The step states the bound it uses: a first line of 59,942 bytes
        # passes (60,000 minus the 56-byte marker with its newline and the
        # line end), 59,943 bytes yields no body and fails with that number.
        for size, accepted in ((59942, True), (59943, False)):
            with self.subTest(size=size):
                run, files = self.run_step(RESEARCH_PARSE_STEP, review="x" * size)
                if accepted:
                    self.assertEqual(run.returncode, 0, run.stderr)
                    self.assertEqual(
                        files["github-output"],
                        "verdict=merge\nbody<<research_body_eof\n" + "x" * size + "\n"
                        "research_body_eof\n",
                    )
                else:
                    self.assertNotEqual(run.returncode, 0)
                    self.assertIn("first line exceeds 59,942 bytes", run.stdout + run.stderr)

    def test_incomplete_review_is_flagged_for_a_human(self):
        for result in ("failure", "cancelled", "skipped"):
            with self.subTest(result=result):
                run, files = self.run_step(INCOMPLETE_STEP, review_result=result)
                self.assertNotEqual(run.returncode, 0)
                self.assertIn("--add-label needs-human-review", files["edit-calls"])
                self.assertIn(f"review job result: {result}", files["comment-calls"])
                self.assertNotIn("review-calls", files)
                self.assertNotIn("merge-calls", files)

    def test_malicious_pr_is_closed_with_the_flagged_reasons(self):
        default_reason = "Automated review flagged this pull request as malicious."
        for opts, reason in (({"reasons": "injected step"}, "injected step"),
                             ({"reasons": ""}, default_reason),
                             ({"reasons": "x" * 900, "admin_token": "t"}, "x" * 900)):
            with self.subTest(opts=list(opts)):
                run, files = self.run_step(MALICIOUS_STEP, **opts)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertIn("--add-label flagged-malicious", files["edit-calls"])
                self.assertIn(f"Summary of concern: {reason}", files["close-calls"])
                self.assertEqual("block-calls" in files, bool(opts.get("admin_token")))
                self.assertNotIn("merge-calls", files)
                self.assertNotIn("review-calls", files)

    def test_research_needs_valid_verdict_and_unprotected_paths(self):
        # The protected-path and author gates are `act`'s merge conditions, so a
        # `merge` research verdict is posted as a review and nothing else.
        run, files = self.run_step(POST_STEP, posted_verdict="merge")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("--comment --body-file", files["review-calls"])
        self.assertEqual(files["review.md"], "fixture review\n")
        self.assertNotIn("edit-calls", files)
        self.assertNotIn("comment-calls", files)

    def test_research_manual_review_posts_the_review_and_labels(self):
        run, files = self.run_step(POST_STEP, posted_verdict="manual_review")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("--comment --body-file", files["review-calls"])
        self.assertIn("--add-label needs-human-review", files["edit-calls"])
        self.assertNotIn("merge-calls", files)

    def test_blank_posted_body_fails_before_labeling_so_review_fails_closed(self):
        # GitHub rejects a blank review body, so `act` cannot post or label it.
        # This is why `review` fails closed on a blank or oversized text above
        # and the PR takes the incomplete-review path instead.
        for verdict in ("merge", "manual_review"):
            with self.subTest(verdict=verdict):
                run, files = self.run_step(POST_STEP, posted_verdict=verdict, research_body="")
                self.assertNotEqual(run.returncode, 0)
                self.assertIn("--comment --body-file", files["review-calls"])
                self.assertNotIn("edit-calls", files)
                self.assertNotIn("comment-calls", files)
                self.assertNotIn("merge-calls", files)

    def test_model_runs_only_in_the_read_only_job(self):
        text = WORKFLOW.read_text(encoding="utf-8")
        review, act = text.split("\n  act:\n", maxsplit=1)
        self.assertEqual(text.count("claude-code-action@"), review.count("claude-code-action@"))
        permissions = review.split("    permissions:\n", maxsplit=1)[1]
        permissions = permissions.split("    outputs:", maxsplit=1)[0]
        self.assertEqual({line.strip() for line in permissions.strip().splitlines()},
                         {"contents: read", "pull-requests: read", "issues: read",
                          "checks: read"})
        for name in REVIEW_JOB_STEPS:
            self.assertEqual(review.count(f"      - name: {name}\n"), 1, name)
            self.assertNotIn(f"      - name: {name}\n", act)
        for name in (AUTHOR_STEP, INCOMPLETE_STEP, MALICIOUS_STEP, DOWNGRADE_STEP,
                     POST_STEP, MERGE_STEP):
            self.assertIn(f"      - name: {name}\n", act)
            self.assertNotIn(f"      - name: {name}\n", review)
        # The write job acts on job outputs only; it never reads the model's files.
        for model_file in ("verdict.json", "research_verdict.json", "metadata.json"):
            self.assertNotIn(model_file, act)
        self.assertIn("needs: review\n", act)
        self.assertIn("steps.author_access.outputs.author_write == 'true'", act)
        self.assertNotIn("steps.review_data.outputs.author_write", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
