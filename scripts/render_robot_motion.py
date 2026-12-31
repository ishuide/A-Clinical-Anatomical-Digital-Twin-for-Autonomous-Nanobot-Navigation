"""
Animate real microrobot runs in a patient coronary tree: an animated GIF and a self-contained HTML viewer.

The paths are replayed simulations (no hand-placed motion): held-out patient 0066, target
`lad_dist_tip`, seed `EVAL_SEEDS[0]` (1000), Balloon (2%) flow, for four controllers released from
the same point. The robot (5 um radius) is invisible at vessel scale, so it is drawn enlarged.

Usage:
    .venv\\Scripts\\python.exe scripts/render_robot_motion.py
Writes results/animations/robot_motion_<model>_<target>.gif, .html and .json (the run data that
scripts/blender_robot_scene.py turns into a Blender scene).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from cardio_env import EVAL_SEEDS, run_episode
from cardio_env.planners import GraphGuidedPlanner, PassiveDriftPlanner

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "animations"
SEED = EVAL_SEEDS[0]
OUTCOME_TEXT = {"success": "reached target", "wrong_outlet": "entered wrong outlet",
                "exited_inlet": "exited inlet", "timeout": "timed out"}


_FIG = None


def _figures_module():
    global _FIG
    if _FIG is not None:
        return _FIG
    spec = importlib.util.spec_from_file_location("render_figures", ROOT / "scripts" / "render_figures.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    _FIG = mod
    return mod


def _controllers():
    from cardio_env.graph_rl import ResidualGNNPlanner

    return [
        ("Passive Drift", "#64748b", lambda: PassiveDriftPlanner()),
        ("Graph-Guided", "#2563eb", lambda: GraphGuidedPlanner()),
        ("Residual PPO (zero-shot)", "#16a34a",
         lambda: ResidualGNNPlanner(ROOT / "checkpoints/ppo_residual_gnn_balloon.pt", device="cpu")),
        ("Inv. multi-anatomy PPO", "#db2777",
         lambda: ResidualGNNPlanner(ROOT / "checkpoints/ppo_inv_multi_residual_gnn.pt", device="cpu")),
    ]


def simulate(model_id: str, target: str) -> tuple[object, list[dict]]:
    fig = _figures_module()
    env = fig._env(model_id)
    if target not in env.digital_env.outlet_nodes:
        raise SystemExit(f"{target} is not an outlet of {model_id}: {sorted(env.digital_env.outlet_nodes)}")
    runs = []
    for name, color, make in _controllers():
        r = run_episode(env, make(), "Balloon (2%)", target, SEED, fig.BALLOON)
        pos = np.asarray(r.positions, dtype=float)
        runs.append({"name": name, "color": color, "outcome": r.outcome, "pos": pos,
                     "t": np.arange(len(pos)) * env.dt})
        print(f"[sim] {name}: {r.outcome} after {(len(pos) - 1) * env.dt:.1f} s", flush=True)
    return env, runs


# ----------------------------------------------------------------------------- GIF
def render_gif(env, runs: list[dict], model_id: str, target: str, path: Path, n_frames: int = 160) -> None:
    import pyvista as pv
    from PIL import Image

    fig = _figures_module()
    t_end = max(float(r["t"][-1]) for r in runs)
    goal = fig._outlet_pos(env, target)
    pts = np.vstack([s.centerline for s in env.digital_env.segments.values()])
    span = float(np.max(pts.max(axis=0) - pts.min(axis=0)))
    bot_r = 0.018 * span  # drawn size only

    plotter = pv.Plotter(off_screen=True, window_size=(960, 760))
    fig._setup(plotter)
    plotter.add_mesh(fig._tree_mesh(env), color="#fca5a5", opacity=0.30, smooth_shading=True)
    plotter.add_mesh(pv.Sphere(radius=bot_r * 1.6, center=goal), color="#facc15", opacity=0.85)
    fig._frame(plotter, fig._camera(env), zoom=1.0)
    frames: list[Image.Image] = []
    dynamic: list = []
    for k in range(n_frames):
        t = t_end * k / (n_frames - 1)
        for a in dynamic:
            plotter.remove_actor(a)
        dynamic = []
        status = []
        for j, r in enumerate(runs):
            width = (13.0, 9.0, 5.5, 2.5)[j % 4]  # nested widths keep shared routes visible
            i = int(min(np.searchsorted(r["t"], t, side="right") - 1, len(r["pos"]) - 1))
            trail = r["pos"][: i + 1]
            if len(trail) >= 2:
                dynamic.append(plotter.add_mesh(pv.lines_from_points(trail), color=r["color"], line_width=width))
            size = bot_r * (1.0 - 0.18 * (j % 4))  # nested sizes: overlapping robots show as rings
            dynamic.append(plotter.add_mesh(pv.Sphere(radius=size, center=trail[-1]), color=r["color"],
                                            opacity=1.0 if j == len(runs) - 1 else 0.55))
            done = t >= r["t"][-1]
            status.append(f"{r['name']}: {OUTCOME_TEXT[r['outcome']] if done else 'moving'}")
        dynamic.append(plotter.add_text(
            f"Patient {model_id} (held out), target {target}\n"
            f"t = {t:5.1f} s   flow 2% of rest (balloon)   seed {SEED}",
            font_size=11, color="black", position="upper_left"))
        dynamic.append(plotter.add_text("\n".join(status), font_size=10, color="black", position="lower_left"))
        dynamic.append(plotter.add_text(
            "colours: grey Passive, blue Graph-Guided,\ngreen Residual PPO, pink Inv. multi-anatomy PPO\n"
            "yellow = target outlet; paths overlap where routes match\nrobots drawn enlarged (true diameter 10 um)",
            font_size=9, color="#334155", position="upper_right"))
        img = plotter.screenshot(return_img=True)
        frames.append(Image.fromarray(img).convert("P", palette=Image.ADAPTIVE, colors=256))
    plotter.close()
    hold = [frames[-1]] * 20  # pause on the final state
    frames[0].save(path, save_all=True, append_images=frames[1:] + hold, duration=80, loop=0, optimize=True)


# ----------------------------------------------------------------------------- HTML
def scene_data(env, runs: list[dict], model_id: str, target: str, step_s: float = 0.1) -> dict:
    """Tree, outlets and sampled tracks in mm, rotated so the default view (+Z towards the viewer, +Y up)
    matches the static figures. Shared by the HTML viewer and the Blender scene."""
    fig = _figures_module()
    pts = np.vstack([s.centerline for s in env.digital_env.segments.values()])
    center = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
    cam = fig._camera(env)
    eye, focal, up = (np.asarray(v, dtype=float) for v in cam)
    back = eye - focal
    back /= np.linalg.norm(back)
    up = up - np.dot(up, back) * back
    up /= np.linalg.norm(up)
    right = np.cross(up, back)
    basis = np.vstack([right, up, back])  # rotate so the default view matches the static figures

    def to_mm(p: np.ndarray) -> list:
        return np.round(((np.asarray(p) - center) @ basis.T) * 1e3, 3).tolist()

    vessels = [{"p": to_mm(s.centerline), "r": np.round(np.asarray(s.local_radii) * 1e3, 3).tolist()}
               for s in env.digital_env.segments.values()]
    stride = max(1, int(round(step_s / env.dt)))
    tracks = []
    for r in runs:
        idx = list(range(0, len(r["pos"]), stride))
        if idx[-1] != len(r["pos"]) - 1:
            idx.append(len(r["pos"]) - 1)
        tracks.append({"name": r["name"], "color": r["color"], "outcome": OUTCOME_TEXT[r["outcome"]],
                       "t": np.round(r["t"][idx], 3).tolist(), "p": to_mm(r["pos"][idx])})
    data = {
        "model": model_id, "target": target, "seed": SEED,
        "goal": to_mm(fig._outlet_pos(env, target)),
        "outlets": {n: to_mm(fig._outlet_pos(env, n)) for n in sorted(env.digital_env.outlet_nodes)},
        "vessels": vessels, "tracks": tracks,
    }
    return data


def write_html(env, runs: list[dict], model_id: str, target: str, path: Path) -> None:
    data = scene_data(env, runs, model_id, target)
    html = _HTML.replace("__DATA__", json.dumps(data, separators=(",", ":")))
    html = html.replace("__TITLE__", f"Microrobot runs in patient {model_id}, target {target}")
    path.write_text(html, encoding="utf-8")


_HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
  :root { color-scheme: light; }
  body { margin: 0; font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; color: #1e293b; background: #f8fafc; }
  header { padding: 14px 20px 6px; }
  h1 { font-size: 18px; margin: 0 0 4px; }
  .sub { color: #475569; margin: 0; }
  main { display: grid; grid-template-columns: minmax(0, 1fr) 300px; gap: 14px; padding: 8px 20px 20px; }
  #view { width: 100%; height: 72vh; min-height: 420px; background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; cursor: grab; touch-action: none; }
  #view:active { cursor: grabbing; }
  aside { background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px 14px; }
  .controls { display: flex; align-items: center; gap: 10px; margin: 10px 0 0; }
  .controls input[type=range] { flex: 1; }
  button, select { font: inherit; padding: 4px 10px; border: 1px solid #cbd5e1; border-radius: 6px; background: #fff; cursor: pointer; }
  .row { display: flex; align-items: flex-start; gap: 8px; margin: 8px 0; }
  .sw { width: 12px; height: 12px; border-radius: 50%; margin-top: 4px; flex: none; }
  .row small { display: block; color: #475569; }
  #clock { font-variant-numeric: tabular-nums; min-width: 72px; }
  p.note { color: #475569; font-size: 13px; margin: 10px 0 0; }
  @media (max-width: 860px) { main { grid-template-columns: 1fr; } }
</style></head>
<body>
<header>
  <h1>__TITLE__</h1>
  <p class="sub">Replayed simulations: four controllers released from the same point, seed <span id="seed"></span>, blood flow at 2% of rest (balloon occlusion).</p>
</header>
<main>
  <section>
    <canvas id="view" aria-label="3D view of the coronary tree and robot paths"></canvas>
    <div class="controls">
      <button id="play">Pause</button>
      <input id="time" type="range" min="0" max="1000" value="0" aria-label="Simulation time">
      <span id="clock">0.0 s</span>
      <select id="speed" aria-label="Playback speed">
        <option value="1">1x</option><option value="2" selected>2x</option><option value="5">5x</option>
      </select>
      <button id="reset">Reset view</button>
    </div>
  </section>
  <aside>
    <strong>Controllers</strong>
    <div id="legend"></div>
    <p class="note"><b>How to read it.</b> Pale pink tubes are the patient's arteries at their measured radius; blood enters at the wide end.
      The yellow sphere is the target outlet, grey dots are the other outlets. Each coloured line is where that robot has been;
      the dot is where it is now. Lines and dots are nested (Passive widest), so robots on the same route stay visible as rings. Untick a controller to hide it.</p>
    <p class="note"><b>Controls.</b> Drag to rotate, scroll or pinch to zoom, use the slider to scrub through time.</p>
    <p class="note">The robot is 10 &micro;m across, far too small to see at this scale, so it is drawn enlarged.
      This tree (0066) was never used to train the RL controllers.</p>
  </aside>
</main>
<script>
const D = __DATA__;
document.getElementById("seed").textContent = D.seed;
const cv = document.getElementById("view"), ctx = cv.getContext("2d");
const tEnd = Math.max(...D.tracks.map(k => k.t[k.t.length - 1]));
let yaw = 0, pitch = 0, zoom = 1, t = 0, playing = true, last = null;
const show = D.tracks.map(() => true);

// scene radius for framing
let R = 1;
for (const v of D.vessels) for (const p of v.p) R = Math.max(R, Math.hypot(p[0], p[1], p[2]));

function project(p, W, H) {
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  let x = cy * p[0] + sy * p[2], z = -sy * p[0] + cy * p[2], y = p[1];
  const y2 = cp * y - sp * z, z2 = sp * y + cp * z;
  const dist = 3.2 * R, f = Math.min(W, H) * 1.25 * zoom;
  const s = f / (dist - z2);
  return [W / 2 + x * s, H / 2 - y2 * s, z2, s];
}

function draw() {
  const dpr = window.devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
  if (cv.width !== W * dpr) { cv.width = W * dpr; cv.height = H * dpr; }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  // vessel pieces, far to near
  const pieces = [];
  for (const v of D.vessels) for (let i = 0; i + 1 < v.p.length; i++) {
    const a = project(v.p[i], W, H), b = project(v.p[i + 1], W, H);
    pieces.push([a, b, (v.r[i] + v.r[i + 1]) / 2, (a[2] + b[2]) / 2]);
  }
  pieces.sort((u, w) => u[3] - w[3]);
  ctx.lineCap = "round";
  for (const [a, b, r] of pieces) {  // solid tube: soft outline, then lighter core
    const w = Math.max(1.5, 2 * r * (a[3] + b[3]) / 2);
    ctx.strokeStyle = "#eaa8a8"; ctx.lineWidth = w + 2;
    ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
    ctx.strokeStyle = "#fbe0e0"; ctx.lineWidth = w;
    ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
  }
  // outlets and target
  for (const [name, p] of Object.entries(D.outlets)) {
    const q = project(p, W, H);
    ctx.fillStyle = name === D.target ? "#eab308" : "#475569";
    ctx.beginPath(); ctx.arc(q[0], q[1], name === D.target ? 8 : 3.5, 0, 7); ctx.fill();
    if (name === D.target) { ctx.fillStyle = "#854d0e"; ctx.font = "12px system-ui"; ctx.fillText("target " + name, q[0] + 10, q[1] - 8); }
  }
  // trails and robots
  D.tracks.forEach((k, j) => {
    if (!show[j]) return;
    let n = 0; while (n + 1 < k.t.length && k.t[n + 1] <= t) n++;
    ctx.strokeStyle = k.color; ctx.lineWidth = [8, 5.5, 3.5, 1.8][j % 4]; ctx.beginPath();  // nested widths
    for (let i = 0; i <= n; i++) { const q = project(k.p[i], W, H); i ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1]); }
    ctx.stroke();
    const q = project(k.p[n], W, H);
    ctx.fillStyle = k.color; ctx.strokeStyle = "#fff"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(q[0], q[1], [11, 8.5, 6.5, 4.5][j % 4], 0, 7); ctx.fill(); ctx.stroke();
    document.getElementById("st" + j).textContent = t >= k.t[k.t.length - 1] ? k.outcome : "moving";
  });
  document.getElementById("clock").textContent = t.toFixed(1) + " s";
  document.getElementById("time").value = Math.round(1000 * t / tEnd);
}

function tick(ts) {
  if (playing && last !== null) {
    t += (ts - last) / 1000 * Number(document.getElementById("speed").value);
    if (t >= tEnd) { t = tEnd; playing = false; document.getElementById("play").textContent = "Replay"; }
  }
  last = ts; draw(); requestAnimationFrame(tick);
}

const legend = document.getElementById("legend");
D.tracks.forEach((k, j) => {
  const row = document.createElement("label"); row.className = "row";
  row.innerHTML = `<input type="checkbox" checked><span class="sw" style="background:${k.color}"></span>
    <span>${k.name}<small>final: ${k.outcome} &middot; now: <span id="st${j}">moving</span></small></span>`;
  row.querySelector("input").onchange = e => { show[j] = e.target.checked; };
  legend.appendChild(row);
});
document.getElementById("play").onclick = e => {
  if (t >= tEnd) t = 0;
  playing = !playing; e.target.textContent = playing ? "Pause" : "Play";
};
document.getElementById("time").oninput = e => { t = tEnd * e.target.value / 1000; playing = false; document.getElementById("play").textContent = "Play"; };
document.getElementById("reset").onclick = () => { yaw = 0; pitch = 0; zoom = 1; };
let drag = null;
cv.addEventListener("pointerdown", e => { drag = [e.clientX, e.clientY]; cv.setPointerCapture(e.pointerId); });
cv.addEventListener("pointermove", e => {
  if (!drag) return;
  yaw += (e.clientX - drag[0]) * 0.008; pitch = Math.max(-1.5, Math.min(1.5, pitch + (e.clientY - drag[1]) * 0.008));
  drag = [e.clientX, e.clientY];
});
cv.addEventListener("pointerup", () => { drag = null; });
cv.addEventListener("wheel", e => { e.preventDefault(); zoom = Math.max(0.4, Math.min(5, zoom * Math.exp(-e.deltaY * 0.001))); }, { passive: false });
requestAnimationFrame(tick);
</script>
</body></html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description="Animate microrobot runs (GIF + interactive HTML).")
    ap.add_argument("--model", default="0066_H_CORO_H")
    ap.add_argument("--target", default="lad_dist_tip")
    args = ap.parse_args()
    import torch

    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    env, runs = simulate(args.model, args.target)
    stem = OUT / f"robot_motion_{args.model}_{args.target}"
    write_html(env, runs, args.model, args.target, stem.with_suffix(".html"))
    stem.with_suffix(".json").write_text(  # input for scripts/blender_robot_scene.py
        json.dumps(scene_data(env, runs, args.model, args.target), separators=(",", ":")), encoding="utf-8")
    render_gif(env, runs, args.model, args.target, stem.with_suffix(".gif"))
    for p in (stem.with_suffix(".html"), stem.with_suffix(".gif"), stem.with_suffix(".json")):
        print(f"wrote {p.relative_to(ROOT)} ({p.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
