"""Prospective deployment trade-off on 20 additional resting seeds."""

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

from cardio_env.benchmark import run_episode
from cardio_env.gym_env import CardioNavEnv, DistributionShiftConfig
from cardio_env.planners import GraphGuidedPlanner, PassiveDriftPlanner
from cardio_env.release import ReleaseEnv

root = Path("exported_assets/vmr_cohort")
out = Path("results/offset_trial")


def run(job):
    m, design, first = job
    path = out / f"{m['model_id']}_{design}_{first}.json"
    if path.exists():
        return
    cls = CardioNavEnv if design in ("Graph", "Passive") else ReleaseEnv
    e = cls(anatomy="patient_vmr", topology_path=root / m["file"], load_trimesh=False)
    e.network_enabled = e.moving_walls = True
    e.design = "multi"
    e.jitter_scale = 0.5
    e.phase_span = 0.4
    e.offset_scale = 0.5 if design == "Half" else 1.0
    ctrl = PassiveDriftPlanner() if design == "Passive" else GraphGuidedPlanner()
    rows = []
    for seed in range(first, first + 5):
        for tip in sorted(e.digital_env.outlet_nodes):
            r = asdict(run_episode(e, ctrl, "Rest", tip, seed, DistributionShiftConfig()))
            del r["positions"]
            r.update(model=m["model_id"], planner_name=design)
            rows.append(r)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows))
    tmp.replace(path)
    print(path, flush=True)


if __name__ == "__main__":
    out.mkdir(exist_ok=True)
    models = json.loads((root / "manifest.json").read_text())["models"]
    with ProcessPoolExecutor(3) as pool:
        list(
            pool.map(
                run,
                [
                    (m, d, s)
                    for s in range(2200, 2220, 5)
                    for m in models
                    for d in ("Passive", "Graph", "Full", "Half")
                ],
            )
        )
