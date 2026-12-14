from alberta_framework.evaluation import evidence_manifest_cli as cli


def test_output_under_a_file_is_refused_before_building(tmp_path, monkeypatch):
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory")

    def forbidden_build(root):
        raise AssertionError("manifest must not be built for an unusable output path")

    monkeypatch.setattr(cli, "build_evidence_manifest", forbidden_build)
    assert cli.main(["--output", str(blocker / "manifest.json")]) == 2


def test_output_under_a_new_directory_is_accepted(tmp_path):
    resolved = cli._resolved_new_output(tmp_path / "new" / "manifest.json")
    assert resolved == (tmp_path / "new" / "manifest.json").resolve()
