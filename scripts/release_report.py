"""Report paired effects of each release design. Requires original resting-flow cohort cache."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from cardio_env.benchmark import (
    EVAL_SEEDS,
    PATIENT_EVAL_MODELS,
    EpisodeResult,
    aggregate,
    paired_difference_ci,
)
from cardio_env.planners import GraphGuidedPlanner, PassiveDriftPlanner
from cardio_env.release import DESIGNS

models = json.loads(Path("exported_assets/vmr_cohort/manifest.json").read_text())["models"]
groups = {"Pooled": [m["model_id"] for m in models], "Held out": PATIENT_EVAL_MODELS}
rows = defaultdict(list)


def read(r, model):
    row = r.copy()
    row.pop("phase", None)
    row.pop("start_m", None)
    row["target_tip"] = model + "/" + row["target_tip"]
    return EpisodeResult(**row, positions=np.empty((0, 3)))


for m in models:
    mid = m["model_id"]
    groups[mid] = [mid]
    for r in json.loads(Path(f"results/.vmr_cohort_cache/{mid}.json").read_text())["episodes"]:
        if r["scenario_name"] != "Rest (100%)":
            continue
        if r["planner_name"] in (GraphGuidedPlanner.name, PassiveDriftPlanner.name):
            rows["Graph" if r["planner_name"] == GraphGuidedPlanner.name else "Passive"].append(
                read(r, mid)
            )
    for name in (*DESIGNS, "matched"):
        for k in range(0, 20, 5):
            for r in json.loads(Path(f"results/release/{mid}_{name}_{k}.json").read_text()):
                assert r["planner_name"] == name and r["scenario_name"] == "Rest (100%)"
                rows[name].append(read(r, mid))


def interval(data):
    a, b, c = data
    return f"{a:.2f} [{b:.2f}, {c:.2f}]"


def diff(a, b):
    return interval(np.array(paired_difference_ci(a, b)) * 100)


report = [
    "# Resting-flow release study",
    "",
    "All nine VMR trees, 52 target outlets and 20 matched seeds per outlet. Each new design used the same physical calibration and resting flow. The historical passive and Graph-Guided controls were loaded from the original cohort cache. The experiment changes initial conditions. It does not establish that such placement or timing is achievable in a patient.",
    "",
    "## Design",
    "",
    "- **matched** is a follow-up passive control. Each episode uses the exact starting position and phase of multi. It isolates the contribution of active steering after release.",
    "- **Graph** uses the original uniform 0.5-radius release disk and random cardiac phase.",
    "- **centre** uses a 0.05-radius disk around the centre with the original phase.",
    "- **position** targets a first-fork streamline using a projected disk search plus 0.05-radius placement jitter.",
    "- **phase** retains the original release disk and selects the lowest integrated waveform window on a 32-phase grid with ±0.025-cycle jitter.",
    "- **joint** combines position and phase. Selection uses an inlet transit approximation.",
    "- **multi** projects up to three fork directions onto the inlet plane and halves the weight at each subsequent fork. This approximates branching geometry without predicting full 3D streamlines.",
    "- **mpc** uses the multi release with a six-action receding-horizon controller and three local prediction steps. The predictor holds tangent, drag and flow constant over its horizon.",
    "",
    "Rates use Wilson 95% intervals at 20 seeds. Paired differences in percentage points use Student-t 95% intervals over 20 seed-level differences. Contrasts are exploratory, without multiplicity correction. Error rates do not cover anatomy sampling, instrumentation or model uncertainty. Contact is the mean per-episode fraction of control steps with contact. Time averages successful arrivals. Controller timing excludes release planning and depends on processor load. The narrow 0076 inlet and absent graft flows remain unchanged.",
    "",
]
for group, ids in groups.items():
    cells = {
        name: [r for r in data if r.target_tip.split("/")[0] in ids] for name, data in rows.items()
    }
    report += [
        f"## {group}",
        "",
        "|Design|Reached / N|Success %|Contact-free success %|Wrong|Inlet exit|Timeout|Contact %|Runs touching|Mean minimum clearance µm|Time s|µs/step|",
        "|---|" + "---:|" * 11,
    ]
    for name in ("Passive", "Graph", *DESIGNS, "matched"):
        cell = cells[name]
        assert len(cell) == sum(m["num_outlets"] for m in models if m["model_id"] in ids) * 20
        assert len({(r.seed, r.target_tip) for r in cell}) == len(cell)
        assert set(r.seed for r in cell) == set(EVAL_SEEDS)
        a = aggregate(cell)
        c = a.outcome_counts
        report.append(
            f"|{name}|{a.successes}/{len(cell)}|{interval((a.success_rate_pct, *a.success_ci_pct))}|{interval((a.safe_success_rate_pct, *a.safe_success_ci_pct))}|{c['wrong_outlet']}|{c['exited_inlet']}|{c['timeout']}|{100 * a.mean_contact_fraction:.2f}|{sum(r.contact_events > 0 for r in cell)}|{a.mean_min_clearance_um:.1f}|{a.mean_time_to_goal_s:.2f}|{a.planner_us_per_step:.1f}|"
        )
    report += ["", "|Design|vs Passive|vs Graph|vs centre|", "|---|---:|---:|---:|"]
    for name in ("Graph", *DESIGNS, "matched"):
        report.append(
            "|"
            + name
            + "|"
            + "|".join(diff(cells[name], cells[ref]) for ref in ("Passive", "Graph", "centre"))
            + "|"
        )
    report += [
        "",
        f"Multi vs matched passive {diff(cells['multi'], cells['matched'])} pp. Joint vs position {diff(cells['joint'], cells['position'])} pp. Multi vs joint {diff(cells['multi'], cells['joint'])} pp. MPC vs multi {diff(cells['mpc'], cells['multi'])} pp.",
        "",
    ]
Path("results/release_study.md").write_text("\n".join(report), encoding="utf-8")
