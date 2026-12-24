"""Rank wave-A update-rule arms vs the sigma0_ndecay099 champion (dev lane)."""

import glob
import json
import math
import re

import numpy as np

ROOT = "outputs/ipmnist_screening"
ARMS = ("colnorm_gate", "muon_gate", "lion_gate")
CHAMPION = "sigma0_ndecay099"


def acc(path: str) -> float:
    with open(path) as fh:
        values = json.load(fh)["per_task_accuracy"]
    if (
        not isinstance(values, list)
        or not values
        or any(
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not math.isfinite(v)
            or not 0.0 <= v <= 1.0
            for v in values
        )
    ):
        raise ValueError(
            f"{path}: per_task_accuracy must be a non-empty list of accuracies in [0, 1]"
        )
    return float(np.asarray(values, dtype=float).mean())


def confirm_values(cfg: str) -> list[tuple[int, float]]:
    """Confirm accuracies keyed by seed; one shard per seed, canonically named."""
    by_seed: dict[int, float] = {}
    for path in sorted(glob.glob(f"{ROOT}/confirm_full/{cfg}_seed*.json")):
        match = re.search(r"_seed(\d+)\.json$", path)
        if match is None or str(int(match.group(1))) != match.group(1):
            raise ValueError(f"{path}: confirm shard name must end in a canonical _seed<N>.json")
        seed = int(match.group(1))
        if seed in by_seed:
            raise ValueError(f"{cfg}: duplicate confirm shard for seed {seed}")
        by_seed[seed] = acc(path)
    return sorted(by_seed.items())


def main() -> None:
    base = {s: acc(f"{ROOT}/shards/{CHAMPION}_seed{s}.json") for s in (0, 1, 2)}
    out = {
        "evidence_class": "development_screening_diagnostic",
        "champion": CHAMPION,
        "champion_screen": base,
        "arms": {},
    }
    for cfg in ARMS:
        paths = sorted(glob.glob(f"{ROOT}/shards/{cfg}_seed[0-2].json"))
        if len(paths) < 3:
            continue
        vals = [acc(p) for p in paths]
        deltas = [v - base[s] for s, v in enumerate(vals)]
        entry = {
            "screen_mean": sum(vals) / len(vals),
            "per_seed": vals,
            "paired_delta_vs_champion": sum(deltas) / len(deltas),
            "per_seed_delta": deltas,
        }
        confirms = confirm_values(cfg)
        if confirms:
            cvals = [value for _, value in confirms]
            entry["confirm_200task"] = {"n": len(cvals), "mean": sum(cvals) / len(cvals),
                                        "seeds": [seed for seed, _ in confirms],
                                        "per_seed": cvals}
        out["arms"][cfg] = entry
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
