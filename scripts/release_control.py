"""Passive drift at the multi-fork design's exact starting positions and phases."""

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import numpy as np
from release_study import MODELS, OUT, ROOT

from cardio_env import DistributionShiftConfig, run_episode
from cardio_env.planners import PassiveDriftPlanner
from cardio_env.release import ReleaseEnv


def worker(pair):
    model, k = pair
    mid = model["model_id"]
    env = ReleaseEnv(anatomy="patient_vmr", topology_path=ROOT / model["file"], load_trimesh=False)
    env.design = "multi"
    batch = []
    for entry in json.loads((OUT / f"{mid}_multi_{k}.json").read_text()):
        trial = run_episode(
            env,
            PassiveDriftPlanner(),
            "Rest (100%)",
            entry["target_tip"],
            entry["seed"],
            DistributionShiftConfig(),
        )
        np.testing.assert_array_equal(trial.positions[0], entry["start_m"])
        assert env.t0 * env.hemo.cfg.heart_rate_hz == entry["phase"]
        row = asdict(trial)
        del row["positions"]
        row["planner_name"] = "matched"
        batch.append(row)
    (OUT / f"{mid}_matched_{k}.json").write_text(json.dumps(batch))
    print(mid, k, len(batch), flush=True)


if __name__ == "__main__":
    jobs = [
        (m, k)
        for m in sorted(
            MODELS, key=lambda m: m["model_id"] not in ("0068_H_CORO_KD", "0169_H_CORO_KD")
        )
        for k in range(0, 20, 5)
    ]
    with ProcessPoolExecutor(9) as pool:
        list(pool.map(worker, jobs))
