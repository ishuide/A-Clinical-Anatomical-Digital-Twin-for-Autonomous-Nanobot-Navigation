"""Fresh-seed matched deployment audit. Run from repository root."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

from cardio_env import CardioNavEnv, run_episode
from cardio_env import DistributionShiftConfig as Shift
from cardio_env.planners import GraphGuidedPlanner, PassiveDriftPlanner
from cardio_env.release import ReleaseEnv

ROOT = Path("exported_assets/vmr_cohort")
NETWORK = os.getenv("PULSE") == "1"
OUT = Path("results/pulse_audit" if NETWORK else "results/audit")
MODELS = json.loads((ROOT / "manifest.json").read_text())["models"]
noise = dict(position_noise_std_m=1e-4, flow_sense_noise_frac=0.1)
cases = {
    "Rest": Shift(),
    "Noisy": Shift(**noise),
    "Balloon": Shift(flow_scale=0.02),
    "Shift": Shift(
        flow_scale=0.02,
        heart_rate_hz=1.8,
        pulsatility=0.9,
        viscosity_scale=1.2,
        actuation_scale=0.7,
        **noise,
    ),
}


def batch(job):
    m, case, seed = job
    key = m["model_id"]
    path = OUT / f"{key}_{case}_{seed}.json"
    if path.exists():
        return
    rows = []
    for design in ["Passive", "Graph", "Matched", "Guided"] + (
        ["Precise", "Position error", "Timing error"] if case == "Rest" else []
    ):
        cls = CardioNavEnv if design in ("Passive", "Graph") else ReleaseEnv
        env = cls(anatomy="patient_vmr", topology_path=ROOT / m["file"], load_trimesh=False)
        env.network_enabled = NETWORK
        env.design = "multi"
        env.jitter_scale = 0.1 if design in ("Precise", "Timing error") else 0.5
        env.phase_span = 0.05 if design in ("Precise", "Position error") else 0.4
        ctrl = PassiveDriftPlanner() if design in ("Passive", "Matched") else GraphGuidedPlanner()
        for tip in sorted(env.digital_env.outlet_nodes):
            r = run_episode(env, ctrl, case, tip, seed, cases[case])
            row = asdict(r)
            del row["positions"]
            row.update(model=key, design=design, start=env.start_pos.tolist(), t0=env.t0)
            rows.append(row)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows))
    tmp.replace(path)
    print(path, flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    jobs = [(m, c, s) for s in range(2100, 2103) for c in cases for m in MODELS]
    with ProcessPoolExecutor(10) as pool:
        list(pool.map(batch, jobs))
