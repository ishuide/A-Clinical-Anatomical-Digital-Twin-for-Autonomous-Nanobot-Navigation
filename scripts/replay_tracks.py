"""Regenerate and verify the complete heart movie inputs, without loading trained policies."""

import json
from pathlib import Path

import numpy as np

from cardio_env import CardioNavEnv, DistributionShiftConfig, run_episode
from cardio_env.planners import GraphGuidedPlanner, PassiveDriftPlanner
from cardio_env.pulsing import MovingTree, WallCycle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/animations"


def main():
    data = json.loads((OUT / "complete_heart_runs.json").read_text())
    assert (data["units"], data["frame"], data["seed"], data["scenario"]) == (
        "mm",
        "RAS",
        1000,
        "Balloon (2%)",
    )
    for side, tree in data["trees"].items():
        env = CardioNavEnv(
            topology_path=ROOT / f"exported_assets/complete_heart/complete_{side}_topology.json",
            load_trimesh=False,
        )
        de = env.digital_env
        for tr in tree["tracks"]:
            tip = tr["target"]
            planner = GraphGuidedPlanner() if tip else PassiveDriftPlanner()
            r = run_episode(
                env,
                planner,
                data["scenario"],
                tip or sorted(de.outlet_nodes)[0],
                data["seed"],
                DistributionShiftConfig(flow_scale=0.02),
            )
            t = np.array(tr["t"])
            assert np.all(np.diff(t) > 0) and t[0] == 0 and np.isclose(t[-1], r.time_s)
            idx = np.rint(t / env.dt).astype(int)
            np.testing.assert_allclose(r.positions[idx] * 1000, tr["p"], atol=0.000501, rtol=0)
            assert tr["outcome"] == r.outcome
            hz = env.hemo.cfg.heart_rate_hz
            geom = [de.query_geometry(p) for p in r.positions[idx]]
            # Synthetic 2 mm common translation in the lab frame. It does not change steering.
            moving = MovingTree(env.hemo, WallCycle(hz, 0.002))
            world_pos = [
                p + moving.cycle.frame(env.t0 + u)[0]
                for p, u in zip(r.positions[idx], t, strict=True)
            ]
            world_flow = [
                moving.evaluate(p, env.t0 + u)["flow"] for p, u in zip(world_pos, t, strict=True)
            ]
            tr.update(
                lab_mm=(np.asarray(world_pos) * 1000).tolist(),
                lab_flow_mm_s=(np.asarray(world_flow) * 1000).tolist(),
                translation_mm=[(moving.cycle.frame(env.t0 + u)[0] * 1000).tolist() for u in t],
            )
            tr.update(
                period_s=1 / hz,
                phase=(env.t0 * hz + env.hemo.cfg.phase_offset_rad / (2 * np.pi)) % 1,
                radius_um=env.simulator.cfg.radius_m * 1e6,
                final_branch=de.segments[geom[-1].segment_id].v,
                segments=[g.segment_id for g in geom],
                centres_mm=[(g.centerline_point * 1000).tolist() for g in geom],
                flow_mm_s=[
                    (env.hemo.evaluate(p, env.t0 + u)[0] * 1000).tolist()
                    for p, u in zip(r.positions[idx], t, strict=True)
                ],
                integration_mm=(r.positions * 1000).tolist(),
                dt=env.dt,
            )
            print(side, tip, r.outcome, tr["final_branch"], tr["phase"], flush=True)
    (OUT / "verified_tracks.json").write_text(json.dumps(data))


if __name__ == "__main__":
    main()
