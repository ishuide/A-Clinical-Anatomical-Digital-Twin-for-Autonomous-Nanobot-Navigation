"""Record the exact state sequence used in both views of the LAD replay."""

import json
from pathlib import Path

from cardio_env import CardioNavEnv
from cardio_env.planners import GraphGuidedPlanner


def main():
    env = CardioNavEnv(
        topology_path=Path("exported_assets/complete_heart/complete_left_topology.json"),
        load_trimesh=False,
    )
    planner = GraphGuidedPlanner()
    target = "lad_dist_tip"
    for seed in range(1000, 1020):
        obs, info = env.reset(seed=seed, options={"target_tip": target})
        planner.reset(env, target)
        samples = []

        def record(state, samples=samples):
            g = env.digital_env.query_geometry(state.pos)
            samples.append(
                dict(
                    t=state.t - env.t0,
                    p=(state.pos * 1000).tolist(),
                    edge=g.segment_id,
                    r=g.local_radius * 1000,
                )
            )

        record(env.state)
        step = env.simulator._step

        def trace(*args, original=step, save=record):
            result = original(*args)
            save(result[0])
            return result

        env.simulator._step = trace
        while info["outcome"] == "running":
            obs, _, _, _, info = env.step(planner.act(obs, info))
        print(seed, info["outcome"], info["t"], len(samples), info["min_clearance_m"], flush=True)
        if info["outcome"] == "success":
            data = dict(
                seed=seed,
                target=target,
                outcome=info["outcome"],
                samples=samples,
                flow_scale=env.shift_cfg.flow_scale,
                diameter_um=env.simulator.cfg.radius_m * 2e6,
            )
            Path("results/animations/lad_replay.json").write_text(json.dumps(data))
            return
    raise RuntimeError("No successful example")


if __name__ == "__main__":
    main()
