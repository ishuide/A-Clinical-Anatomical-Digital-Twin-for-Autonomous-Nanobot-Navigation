"""Development-only residence times for the aneurysmal tree."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from cardio_env import CardioNavEnv, DistributionShiftConfig
from cardio_env.benchmark import TUNING_SEEDS
from cardio_env.planners import GraphGuidedPlanner


def main():
    root = Path("exported_assets/vmr_cohort")
    m = next(
        x
        for x in json.loads((root / "manifest.json").read_text())["models"]
        if x["model_id"].startswith("0068")
    )
    env = CardioNavEnv(anatomy="patient_vmr", topology_path=root / m["file"], load_trimesh=False)
    planner = GraphGuidedPlanner()
    rows = []
    for tip in sorted(env.digital_env.outlet_nodes):
        for seed in TUNING_SEEDS[:3]:
            obs, info = env.reset(
                seed=seed,
                options=dict(target_tip=tip, shift_cfg=DistributionShiftConfig(flow_scale=0.02)),
            )
            planner.reset(env, tip)
            dwell = Counter()
            while info["outcome"] == "running":
                dwell[info["segment_id"]] += env.dt
                obs, _, _, _, info = env.step(planner.act(obs, info))
            g = info["sensed"].geom
            rows.append(
                dict(
                    target=tip,
                    seed=seed,
                    outcome=info["outcome"],
                    terminal=g.segment_id,
                    arc_mm=g.s_arc * 1000,
                    remaining_mm=info["geodesic_to_goal"] * 1000,
                    speed_mm_s=np.linalg.norm(info["sensed"].v_flow) * 1000,
                    residence_s=dwell,
                )
            )
            print(tip, seed, info["outcome"], g.segment_id, flush=True)
    Path("results/0068_diagnostics.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
