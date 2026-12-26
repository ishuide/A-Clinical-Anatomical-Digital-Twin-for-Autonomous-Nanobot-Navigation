"""Build a portable dashboard and paired summaries after both cohort runs."""

import base64
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from cardio_env.benchmark import clustered_rate_ci, mean_ci

root = Path("results")
ani = root / "animations"


def summarize(folder):
    groups = defaultdict(dict)
    for file in sorted(folder.glob("*.json")):
        for r in json.loads(file.read_text()):
            index = (r["model"], r["seed"], r["target_tip"])
            for name in [
                "All",
                r["model"][:4],
                r["model"].split("_")[-1],
                "Held out" if r["model"][:4] in ("0066", "0076") else "Development",
            ]:
                g = groups[name, r["scenario_name"], r["design"]]
                assert index not in g
                g[index] = r
    out = []
    for (name, case, d), g in groups.items():
        seeds = sorted({i[1] for i in g})
        assert seeds == [2100, 2101, 2102]
        if name == "All":
            assert len(g) == 156
        vals = list(g.values())
        counts = Counter(r["outcome"] for r in vals)

        def rate(field, vals=vals, g=g):
            flags = [r[field] for r in vals]
            return [mean(flags), *clustered_rate_ci(flags, [i[1] for i in g])]

        def diff(other, name=name, case=case, g=g, d=d, seeds=seeds):
            b = groups[name, case, other]
            assert g.keys() == b.keys()
            if d == "Guided" and other == "Matched":
                assert all(g[i]["start"] == b[i]["start"] and g[i]["t0"] == b[i]["t0"] for i in g)
            return mean_ci(
                [mean(g[i]["success"] - b[i]["success"] for i in g if i[1] == s) for s in seeds]
            )

        out.append(
            dict(
                group=name,
                case=case,
                design=d,
                n=len(g),
                won=counts["success"],
                rate=rate("success"),
                safe=rate("safe_success"),
                wrong=counts["wrong_outlet"],
                timeout=counts["timeout"],
                exit=counts["exited_inlet"],
                touch=sum(r["contact_events"] > 0 for r in vals),
                contact=mean(r["contact_fraction"] for r in vals),
                seconds=mean(r["time_s"] for r in vals),
                clearance=mean(r["min_clearance_um"] for r in vals),
                cost=mean(r["planner_us_per_step"] for r in vals),
                graph=diff("Graph"),
                passive=diff("Passive"),
                matched=diff("Matched"),
            )
        )
    assert len([r for r in out if r["group"] == "All"]) == 19
    return out


def build():
    data = {
        label: summarize(root / folder)
        for label, folder in [("Reference", "audit"), ("Elastic storage", "pulse_audit")]
    }
    (root / "audit_summary.json").write_text(json.dumps(data, indent=1))
    for name, rows in data.items():
        for r in rows:
            if r["group"] == "All":
                print(
                    name,
                    r["case"],
                    r["design"],
                    r["won"],
                    r["wrong"],
                    r["timeout"],
                    r["touch"],
                    round(100 * r["safe"][0], 2),
                    [round(x * 100, 2) for x in r["matched"]],
                )
    html = Path("scripts/audit.html").read_text(encoding="utf-8")
    for k, v in {
        "DATA": json.dumps(data),
        "TRACK": (ani / "atlas_track.json").read_text(),
        "IMAGE": base64.b64encode((ani / "Atlas0073.png").read_bytes()).decode(),
        "VIDEO": base64.b64encode((ani / "CoronaryRefinedClean.mp4").read_bytes()).decode(),
    }.items():
        html = html.replace("@" + k + "@", v)
    (root / "CoronaryAudit.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    build()

