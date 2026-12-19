#!/usr/bin/env python
"""Translate promoted wave-2 search genomes into screening-arm registry rows.

Reads ``search_gauss_v2.json`` (the gauss-lane search artifact), takes the
``promoted`` rows (holdout survivors over the budget-matched tuned
champion-form baseline), and prints two registry tuples per survivor:

- ``disc2_rK``     — the discovered flags + constants VERBATIM;
- ``disc2_rK_pscale`` — the same flag structure at champion-scale core
  constants (lr/wd/norm_decay/fast_decay/shift_k/utility_decay from
  ``sigma0_shiftnorm_d099``), keeping the discovered constants of the new
  mechanisms — the wave-1 lesson (`disc_r1_pscale_norms`) made this the
  transfer-relevant translation.

Development tooling only; promotes nothing by itself.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

FLAGS = (
    "norm", "shift_reset", "gate", "decay_to_init", "surprise_budget",
    "meta_decay", "utility_shift_reset", "w1_shift_reset", "hidden_rms",
    "rls_head", "rls_reset_p", "nb_member", "lr_anneal", "layer_lr",
    "kalman_norm",
)
PARAMS = (
    "lr", "weight_decay", "norm_decay", "fast_decay", "shift_k",
    "utility_decay", "gate_beta", "surprise_gain", "surprise_fast",
    "surprise_slow", "meta_gain", "rls_lambda", "nb_decay", "vote_decay",
    "anneal_lo", "anneal_hi", "layer_lr_ratio", "kalman_q",
)
PARAM_TO_HP = {"lr": "step_size"}
CHAMPION_SCALE = {
    "step_size": 0.01, "weight_decay": 0.01, "norm_decay": 0.99,
    "fast_decay": 0.9, "shift_k": 1.0, "utility_decay": 0.9999,
    "gate_beta": 1.0,
}


def _number(config: dict, name: str) -> float:
    value = config[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"config {name!r} must be a finite number, got {value!r}")
    return float(value)


def hp_dict(config: dict[str, float], pscale: bool) -> dict[str, float]:
    hp: dict[str, float] = {}
    for flag in FLAGS:
        value = _number(config, flag)
        if value not in (0.0, 1.0):
            raise ValueError(f"config flag {flag!r} must be 0 or 1, got {value!r}")
        hp[f"flag_{flag}"] = value
    for param in PARAMS:
        hp[PARAM_TO_HP.get(param, param)] = _number(config, param)
    if pscale:
        hp.update(CHAMPION_SCALE)
    return hp


def main() -> int:
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/rule_discovery/search_gauss_v2.json")
    payload = json.loads(path.read_text())
    # Validate every row before printing any of it: the output is pasted into
    # a registry, so a description carrying a newline would break out of its
    # comment line, and a non-finite constant would print as a bare nan/inf
    # name. Refuse the artifact instead of emitting half a translation.
    baseline_holdout = payload["baseline"]["holdout_accuracy"]
    if isinstance(baseline_holdout, bool) or not isinstance(baseline_holdout, (int, float)) or not math.isfinite(baseline_holdout):
        raise ValueError(f"baseline holdout_accuracy must be finite, got {baseline_holdout!r}")
    for row in payload["promoted"]:
        description = row["description"]
        if not isinstance(description, str) or "\n" in description or "\r" in description:
            raise ValueError(f"promoted description must be one line, got {description!r}")
        for field in ("holdout_accuracy",):
            value = row[field]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"promoted {field} must be finite, got {value!r}")
        per_task = row["holdout_per_task"]
        if not isinstance(per_task, list) or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in per_task
        ):
            raise ValueError(f"promoted holdout_per_task must be finite numbers, got {per_task!r}")
        hp_dict(row["config"], False)
    print(f"# promoted rows: {len(payload['promoted'])}")
    print(f"# baseline holdout: {payload['baseline']['holdout_accuracy']:.5f}")
    for rank, row in enumerate(payload["promoted"], start=1):
        config = row["config"]
        print(f"\n# --- disc2_r{rank}: {row['description']}")
        print(f"#     holdout {row['holdout_accuracy']:.5f} per-task {row['holdout_per_task']}")
        for suffix, pscale in (("", False), ("_pscale", True)):
            hp = hp_dict(config, pscale)
            print(f"(\n    \"disc2_r{rank}{suffix}\",")
            print("    {")
            for key, value in hp.items():
                print(f"        \"{key}\": {value!r},")
            print("    },\n),")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
