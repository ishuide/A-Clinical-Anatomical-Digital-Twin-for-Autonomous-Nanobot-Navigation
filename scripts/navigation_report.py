"""Rebuild the paired study from cached cohort controls and new resting-flow episodes."""

import json
from dataclasses import replace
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

out = Path("results/navigation")
selection = json.loads((out / "selection.json").read_text())
mode = selection["mode"]
controls = [PassiveDriftPlanner.name, GraphGuidedPlanner.name]
candidate = "Anticipation " + mode
rows = []
models = []
for f in sorted(Path("results/.vmr_cohort_cache").glob("*.json")):
    model = f.stem
    models.append(model)
    batch = json.loads((out / f"eval_{model}_{mode}.json").read_text())
    for r in batch:
        assert r.pop("model") == model
        r.pop("miss")
    batch.extend(r for r in json.loads(f.read_text())["episodes"] if r["planner_name"] in controls)
    for r in batch:
        e = EpisodeResult(**r, positions=np.empty((0, 3)))
        e.target_tip = model + "/" + e.target_tip
        rows.append(e)
        if e.planner_name == controls[1] and e.scenario_name != "Rest (100%)":
            rows.append(replace(e, planner_name=candidate))
assert len(models) == 9


def ci(vals, factor=1):
    m, lo, h = vals
    return f"{m * factor:.2f} [{lo * factor:.2f}, {h * factor:.2f}]"


lines = [
    "# Coronary navigation study",
    "",
    "The rigid model and force limits are unchanged. Selection used ten tuning seeds on seven training trees. "
    "The best new variant was selected by arrivals, then contact-free arrivals, then lowest mean contact fraction. "
    "The existing controller remained the reference.",
    "",
    "| Tuning variant | Reached | Contact-free arrivals |",
    "|---|---:|---:|",
]
for k, v in selection["scores"].items():
    lines.append(f"|{k}|{v[0]} / 400|{v[1]}|")
lines += [
    "",
    f"Selected variant **{mode}**. The new controller ran on every resting target with seeds 1000–1019. "
    "Passive and Graph-Guided controls come from the existing cohort cache. Below half flow the variant delegates "
    "to Graph-Guided. Reduced-flow candidate rows reuse those results by construction, without independent reruns. "
    "Compute times for reused rows refer to the original controller.",
    "",
    "Wilson 95% intervals use 20 seeds. Paired Student-t 95% intervals use differences within each seed in percentage points. "
    "Contact is the mean within-episode fraction of contact steps. Time covers successful runs. Clearance is the mean minimum. "
    "Disease groups describe this sample only. The 0076 inlet and missing graft flows remain unchanged.",
]
groups = {"Pooled": models, "Held out": PATIENT_EVAL_MODELS}
for code in ("H", "CAD", "KD", "SVGD"):
    groups[code] = [m for m in models if m.endswith("_" + code)]
groups.update({m: [m] for m in models})
for label, ids in groups.items():
    lines.extend(["", f"## {label}", ""])
    for scenario in ("Rest (100%)", "Balloon (2%)", "Balloon + shifts"):
        lines.extend(
            [
                f"### {scenario}",
                "",
                "|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|",
                "|---|" + "---:|" * 12,
            ]
        )
        cells = []
        for name in controls + [candidate]:
            cell = [
                e
                for e in rows
                if e.planner_name == name
                and e.scenario_name == scenario
                and e.target_tip.split("/")[0] in ids
            ]
            keys = {(r.seed, r.target_tip) for r in cell}
            assert len(keys) == len(cell) == len({r.target_tip for r in cell}) * 20 and {
                r.seed for r in cell
            } == set(EVAL_SEEDS)
            cells.append(cell)
            a = aggregate(cell)
            c = a.outcome_counts
            lines.append(
                f"|{name}|{len(cell)}|{ci((a.success_rate_pct, *a.success_ci_pct))}|{ci((a.safe_success_rate_pct, *a.safe_success_ci_pct))}|{c['wrong_outlet']}|{c['exited_inlet']}|{c['timeout']}|{a.mean_contact_fraction * 100:.5f}|{sum(round(r.contact_fraction * r.steps) for r in cell)}|{sum(r.contact_events > 0 for r in cell)}|{a.mean_min_clearance_um:.2f}|{a.mean_time_to_goal_s:.2f}|{a.planner_us_per_step:.1f}|"
            )
        lines += [
            "",
            f"Candidate vs passive {ci(paired_difference_ci(cells[2], cells[0]), 100)} pp. "
            f"Candidate vs Graph-Guided {ci(paired_difference_ci(cells[2], cells[1]), 100)} pp.",
            "",
        ]
Path("results/navigation_study.md").write_text("\n".join(lines), encoding="utf-8")
