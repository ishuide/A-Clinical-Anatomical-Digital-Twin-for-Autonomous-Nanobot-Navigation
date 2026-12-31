"""Report only complete, balanced cells of the moving-wall replication."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from cardio_env.benchmark import EVAL_SEEDS, EpisodeResult, aggregate, paired_difference_ci


def report(offset=False):
    seeds = tuple(range(2200, 2220)) if offset else EVAL_SEEDS
    folder = "results/offset_trial" if offset else "results/moving_v1"
    groups = defaultdict(list)
    for path in sorted(Path(folder).glob("*.json")):
        for row in json.loads(path.read_text()):
            key = row.pop("model")
            row["target_tip"] = key + "/" + row["target_tip"]
            groups[row["scenario_name"], row["planner_name"]].append(
                EpisodeResult(**row, positions=np.empty((0, 3)))
            )
    total = sum(map(len, groups.values()))
    lines = [
        "# Moving-wall replication",
        "",
        f"{total:,} of 34,320 episodes saved. Results below require all 52 outlets and all 20 paired seeds per method. The same 9 trees and evaluation seeds 1000–1019 are reused. Intervals describe variation across seeds.",
        "",
        "The original nine methods account for 28,080 episodes. Two additional controls share a planned release with up to 25% radius and ±20% cycle jitter. Vessel radii and radial velocities are driven by a linear compliance model. Centreline positions and branch selection geometry remain fixed. No CT mesh constraint is applied in these cohort runs.",
        "",
    ]

    if offset:
        lines = [
            "# Resting release sensitivity",
            "",
            f"{total:,} of 4,160 episodes saved. Fresh seeds 2200-2219. Full and Half scale the planned displacement to 100% and 50% while holding perturbations and timing fixed. Graph and Passive use the standard release. The nine trees are unchanged. This is an exploratory comparison.",
            "",
        ]

    def interval(rows, b):
        if len(b) != 1040:
            return "pending"
        return "{:+.2f} [{:+.2f}, {:+.2f}]".format(
            *(x * 100 for x in paired_difference_ci(rows, b))
        )

    for case in sorted({k[0] for k in groups}):
        lines += [
            "## " + case,
            "",
            "| Method | Reached | Wilson 95% (%) | Contact-free successes | Wrong / exit / timeout | Any contact | Contact steps (%) | Δ passive (pp) | Δ graph (pp) |",
            "|---|---:|---|---:|---|---:|---:|---|---|",
        ]
        for (scenario, name), rows in sorted(groups.items()):
            if case != scenario:
                continue
            keys = {(r.seed, r.target_tip) for r in rows}
            assert len(rows) == len(keys) <= 1040
            if len(rows) < 1040:
                continue
            assert all(sum(r.seed == s for r in rows) == 52 for s in seeds)
            a = aggregate(rows)
            oc = a.outcome_counts
            passive = interval(
                rows, groups.get((case, "Passive" if offset else "Passive Drift"), [])
            )
            graph = interval(
                rows,
                groups.get(
                    (case, "Graph" if offset else "Graph-Guided (Streamline Selection)"), []
                ),
            )
            lines.append(
                f"| {name} | {a.successes}/1040 | {a.success_rate_pct:.2f} [{a.success_ci_pct[0]:.2f}, {a.success_ci_pct[1]:.2f}] | {a.safe_successes} | {oc['wrong_outlet']} / {oc['exited_inlet']} / {oc['timeout']} | {sum(r.contact_events > 0 for r in rows)} | {a.mean_contact_fraction * 100:.2f} | {passive} | {graph} |"
            )
        guided = groups.get((case, "Planned guided"), [])
        if len(guided) == 1040:
            lines += [
                "",
                "Active minus passive at the same planned release, in percentage points with a paired 95% interval, is "
                + interval(guided, groups.get((case, "Planned passive"), []))
                + ".",
            ]
        lines += [""]
    if offset and total == 4160:
        full = groups["Rest", "Full"]
        half = groups["Rest", "Half"]
        lines += [
            "Half minus full offset, paired success difference in percentage points with 95% interval, is "
            + interval(half, full)
            + "."
        ]
    Path("results/Offset.md" if offset else "results/MovingWalls.md").write_text(
        "\n".join(lines), encoding="utf8"
    )
    return total


if __name__ == "__main__":
    print(report(), report(True))
