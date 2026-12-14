"""A blocked report artifact must not leave a mixed-generation report."""

from pathlib import Path

import numpy as np
import pytest

from alberta_framework.utils.experiments import AggregatedResults, MetricSummary
from alberta_framework.utils.export import save_experiment_report


def _constant_result(name: str, value: float = 1.0) -> AggregatedResults:
    values = np.asarray([value], dtype=np.float64)
    return AggregatedResults(
        config_name=name,
        seeds=[17],
        metric_arrays={"squared_error": values.reshape(1, 1)},
        summary={
            "squared_error": MetricSummary(
                mean=value,
                std=0.0,
                min=value,
                max=value,
                n_seeds=1,
                values=values,
            )
        },
    )


def test_report_refuses_blocked_later_artifact_before_writing_any(
    tmp_path: Path,
) -> None:
    summary_csv = tmp_path / "trial_summary.csv"
    summary_csv.write_text("previous generation\n", encoding="utf-8")
    # The markdown table is written last; as a directory it blocks the
    # report only after CSV/JSON/LaTeX would already have been replaced.
    (tmp_path / "trial_table.md").mkdir()

    with pytest.raises(ValueError, match="not a regular file"):
        save_experiment_report({"learner": _constant_result("learner")}, tmp_path, "trial")

    assert summary_csv.read_text(encoding="utf-8") == "previous generation\n"
    assert not (tmp_path / "trial_results.json").exists()
    assert not (tmp_path / "trial_table.tex").exists()


def test_report_still_writes_complete_artifact_set(tmp_path: Path) -> None:
    artifacts = save_experiment_report(
        {"learner": _constant_result("learner")}, tmp_path, "trial"
    )
    assert set(artifacts) == {"summary_csv", "json", "latex_table", "markdown_table"}
    assert all(path.is_file() for path in artifacts.values())
