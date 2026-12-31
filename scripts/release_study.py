"""Fixed-design resting-flow study. No selection on evaluation seeds."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

from cardio_env import DistributionShiftConfig, run_episode
from cardio_env.benchmark import EVAL_SEEDS
from cardio_env.planners import GraphGuidedPlanner
from cardio_env.release import DESIGNS, LocalMPC, ReleaseEnv

ROOT = Path("exported_assets/vmr_cohort")
OUT = Path("results/release")
MODELS = json.loads((ROOT / "manifest.json").read_text())["models"]


def worker(job):
    m, design, first = job
    key = m["model_id"]
    dest = OUT / f"{key}_{design}_{first}.json"
    if dest.exists():
        return
    env = ReleaseEnv(anatomy="patient_vmr", topology_path=ROOT / m["file"], load_trimesh=False)
    env.design = design
    ctrl = LocalMPC() if design == "mpc" else GraphGuidedPlanner()
    rows = []
    start = time.time()
    for seed in EVAL_SEEDS[first : first + 5]:
        for tip in sorted(env.digital_env.outlet_nodes):
            r = run_episode(env, ctrl, "Rest (100%)", tip, seed, DistributionShiftConfig())
            row = asdict(r)
            del row["positions"]
            row.update(
                planner_name=design,
                phase=env.t0 * env.hemo.cfg.heart_rate_hz,
                start_m=env.start_pos.tolist(),
            )
            rows.append(row)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows))
    tmp.replace(dest)
    print(key, design, first, len(rows), round(time.time() - start, 1), flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    jobs = [
        (m, d, k)
        for k in range(0, 20, 5)
        for m in sorted(
            MODELS, key=lambda m: m["model_id"] not in ("0068_H_CORO_KD", "0169_H_CORO_KD")
        )
        for d in DESIGNS
    ]
    with ProcessPoolExecutor(9) as pool:
        list(pool.map(worker, jobs))
