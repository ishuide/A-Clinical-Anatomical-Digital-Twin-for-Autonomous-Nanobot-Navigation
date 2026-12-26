"""Export the compliance experiment and matched resting-flow wins and losses."""

import json
from pathlib import Path

import numpy as np
import render_robot_motion as viewer

from cardio_env import CardioNavEnv, DistributionShiftConfig, run_episode
from cardio_env.anticipation import AnticipationPlanner
from cardio_env.planners import GraphGuidedPlanner
from cardio_env.pulsing import WallCycle, transit

out = Path("results")
root = Path("exported_assets/vmr_cohort")
env = CardioNavEnv()
cases = {}
for name, m, c in [
    ("rigid", 0, 0),
    ("translation", 0.002, 0),
    ("compliance", 0, 1e-5),
    ("combined", 0.002, 1e-5),
]:
    for h in [0.01, 0.005]:
        rows = transit(WallCycle(1.2, m, c, 2000), env.hemo, h)
        print(name, h, rows[-1]["t"], min(r["clearance"] for r in rows))
        cases[name + str(h)] = rows
(out / "tube_study.json").write_text(json.dumps(cases))
mode = json.loads((out / "navigation/selection.json").read_text())["mode"]
found = set()
for model in json.loads((root / "manifest.json").read_text())["models"]:
    mid = model["model_id"]
    refs = {
        (r["target_tip"], r["seed"]): r
        for r in json.loads((out / f".vmr_cohort_cache/{mid}.json").read_text())["episodes"]
        if r["scenario_name"] == "Rest (100%)" and r["planner_name"] == GraphGuidedPlanner.name
    }
    for row in json.loads((out / f"navigation/eval_{mid}_{mode}.json").read_text()):
        tip, seed = row["target_tip"], row["seed"]
        ref = refs[tip, seed]
        if ref["success"] == row["success"] or row["success"] in found:
            continue
        found.add(row["success"])
        env = CardioNavEnv(
            anatomy="patient_vmr", topology_path=root / model["file"], load_trimesh=False
        )
        runs = []
        for ctrl, color, record in [
            (GraphGuidedPlanner(), "#2563eb", ref),
            (AnticipationPlanner(mode), "#d94668", row),
        ]:
            r = run_episode(env, ctrl, row["scenario_name"], tip, seed, DistributionShiftConfig())
            assert r.outcome == record["outcome"]
            runs.append(
                dict(
                    name=ctrl.name,
                    color=color,
                    t=np.arange(len(r.positions)) * env.dt,
                    pos=r.positions,
                    outcome=r.outcome,
                )
            )
        data = viewer.scene_data(env, runs, mid, tip, env.dt)
        data["seed"] = seed
        html = viewer._HTML.replace("__DATA__", json.dumps(data)).replace(
            "__TITLE__", f"{mid} / {tip}"
        )
        html = (
            html.replace(
                "This tree (0066) was never used to train the RL controllers.",
                "Illustrative paired resting-flow case. No trained controller.",
            )
            .replace("four controllers", "two controllers")
            .replace("2% of rest (balloon occlusion)", "resting flow")
            .replace("Passive widest", "Graph-Guided widest")
        )
        html = html.replace(
            '<option value="2" selected>2x',
            '<option value="0.25" selected>0.25x</option><option value="2">2x',
        )
        tag = "gain" if row["success"] else "loss"
        (out / f"navigation_{tag}.html").write_text(html, encoding="utf-8")
        print(tag, mid, tip, seed)
assert len(found) == 2
