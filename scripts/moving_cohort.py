"""Resumable moving-boundary replication, with separate caches from the rigid benchmark."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import benchmark_vmr_cohort as bench

from cardio_env.benchmark import EVAL_SEEDS, run_episode
from cardio_env.planners import GraphGuidedPlanner, PassiveDriftPlanner
from cardio_env.release import ReleaseEnv

out = Path("results/moving_v1")
root = Path("exported_assets/vmr_cohort")
models = json.loads((root / "manifest.json").read_text())["models"]


@lru_cache
def planners():
    bench.torch.set_num_threads(1)
    return [*bench.cohort_planners(), GraphGuidedPlanner(), PassiveDriftPlanner()]


@lru_cache(maxsize=4)
def environment(file, planned):
    cls = ReleaseEnv if planned else bench.CardioNavEnv
    e = cls(anatomy="patient_vmr", topology_path=root / file, load_trimesh=False)
    e.network_enabled = e.moving_walls = True
    e.design = "multi"
    e.jitter_scale = 0.5
    e.phase_span = 0.4
    return e


def batch(job):
    m, case, k, first = job
    key = m["model_id"]
    dest = out / f"{key}_{case}_{k}_{first}.json"
    if dest.exists():
        return
    e = environment(m["file"], k >= 9)
    ctrl = planners()[k]
    scenario = list(bench.SCENARIOS)[case]
    rows = []
    for seed in EVAL_SEEDS[first : first + 5]:
        for tip in sorted(e.digital_env.outlet_nodes):
            r = asdict(run_episode(e, ctrl, scenario, tip, seed, bench.SCENARIOS[scenario]))
            del r["positions"]
            if k >= 9:
                r["planner_name"] = ["Planned guided", "Planned passive"][k - 9]
            r["model"] = key
            rows.append(r)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, default=lambda x: x.item(), allow_nan=False))
    tmp.replace(dest)
    print(dest.name, len(rows), flush=True)


if __name__ == "__main__":
    out.mkdir(exist_ok=True)
    jobs = [
        (m, c, k, i)
        for ks in [[3, 9, 10, 0], [1, 2, 4, 5, 6, 7, 8]]
        for c in range(3)
        for i in range(0, 20, 5)
        for m in models
        for k in ks
    ]
    from moving_report import report

    jobs = [
        job
        for job in jobs
        if not (out / f"{job[0]['model_id']}_{job[1]}_{job[2]}_{job[3]}.json").exists()
    ]
    with ProcessPoolExecutor(7) as pool:
        for n, _ in enumerate(pool.map(batch, jobs), 1):
            if n % 24 == 0 or n == len(jobs):
                print("Total episodes", report(), flush=True)
    if report() != 34320:
        raise RuntimeError("Missing results")
    print("COMPLETE", flush=True)
