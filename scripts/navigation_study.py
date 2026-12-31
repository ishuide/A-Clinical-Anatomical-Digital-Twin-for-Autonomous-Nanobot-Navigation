"""Matched resting-flow experiment. Reduced-flow actions delegate unchanged to Graph-Guided."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

from cardio_env import CardioNavEnv, DistributionShiftConfig, run_episode
from cardio_env.anticipation import AnticipationPlanner
from cardio_env.benchmark import EVAL_SEEDS, TUNING_SEEDS
from cardio_env.planners import GraphGuidedPlanner

ROOT = Path("exported_assets/vmr_cohort")
MODELS = json.loads((ROOT / "manifest.json").read_text())["models"]
OUT = Path("results/navigation")
REST = "Rest (100%)"


def worker(args):
    model, mode, seeds = args
    key = model["model_id"]
    env = CardioNavEnv(
        anatomy="patient_vmr", topology_path=ROOT / model["file"], load_trimesh=False
    )
    controller = AnticipationPlanner(mode) if mode != "reference" else GraphGuidedPlanner()
    rows = []
    for seed in seeds:
        for tip in sorted(env.digital_env.outlet_nodes):
            r = run_episode(env, controller, REST, tip, seed, DistributionShiftConfig())
            d = asdict(r)
            del d["positions"]
            rows.append(dict(d, model=key, miss=getattr(controller, "first_miss", None)))
    label = "tune" if seeds == TUNING_SEEDS else "eval"
    (OUT / f"{label}_{key}_{mode}.json").write_text(json.dumps(rows))
    print(label, key, mode, sum(r["success"] for r in rows), len(rows), flush=True)
    return rows


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    assert not set(EVAL_SEEDS) & set(TUNING_SEEDS)
    modes = ["adaptive", "early", "clearance", "reference"]
    with ProcessPoolExecutor(7) as pool:
        jobs = [(m, k, TUNING_SEEDS) for m in MODELS if m["split"] == "train" for k in modes]
        scores = {k: [0, 0, 0] for k in modes}
        for (_, k, _), batch in zip(jobs, pool.map(worker, jobs), strict=True):
            for r in batch:
                scores[k][0] += int(r["success"])
                scores[k][1] += int(r["safe_success"])
                scores[k][2] -= r["contact_fraction"]
        best = max(modes[:-1], key=scores.get)
        print(scores, best, flush=True)
        (OUT / "selection.json").write_text(json.dumps(dict(mode=best, scores=scores)))
        list(pool.map(worker, [(m, best, EVAL_SEEDS) for m in MODELS]))
