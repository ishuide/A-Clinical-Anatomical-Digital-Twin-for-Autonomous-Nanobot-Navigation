"""Encode a clean take and an optional locator from the continuous Blender manifest."""

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

out = Path("results/animations")
refined = "--refined" in sys.argv
folder = "lcx_refined" if refined else "lcx_continuous"
frames = json.loads((out / f"{folder}.json").read_text())
data = json.loads((out / "lcx_samples.json").read_text())
tree = json.loads((Path("exported_assets/vmr_cohort") / (data["model"] + ".json")).read_text())
lines = [np.array(e["centerline"]) * 1000 for e in tree["edges"]]
samples = data["samples"]
times = np.array([s["t"] for s in samples])
pos = np.array([s["p"] for s in samples])
clock = np.linspace(times[0], times[-1], len(frames))
assert len(frames) == 241
assert [r["frame"] for r in frames] == list(range(1, 242))
np.testing.assert_allclose(clock, [r["time_s"] for r in frames], atol=1e-10, rtol=0)
np.testing.assert_allclose(
    [r["position_mm"] for r in frames],
    np.column_stack([np.interp(clock, times, c) for c in pos.T]),
    atol=1e-6,
    rtol=0,
)
cloud = np.vstack(lines)
centre = cloud.mean(axis=0)
basis = np.linalg.svd(cloud - centre, full_matrices=False)[2][:2].T
extent = (cloud - centre) @ basis
offset = (extent.max(axis=0) + extent.min(axis=0)) / 2
scale = 290 / np.ptp(extent, axis=0).max()


def project(p):
    v = ((p - centre) @ basis - offset) * scale + [1665, 263]
    return tuple(v.round().astype(int))


def encoder(name):
    return subprocess.Popen(
        [
            sys.argv[1],
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1920x1080",
            "-framerate",
            "24",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-crf",
            "16",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out / name),
        ],
        stdin=subprocess.PIPE,
    )


def load_frame(number):
    path = out / folder / f"frame{number:04}.png"
    for _ in range(300):
        try:
            with Image.open(path) as image:
                return image.convert("RGB")
        except (OSError, SyntaxError):
            time.sleep(0.5)
    raise TimeoutError(path)


font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 26)
bold = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 26)
mint = "#6BEBDE"
clean = encoder("CoronaryRefinedClean.mp4" if refined else "CoronaryContinuous.mp4")
guided = encoder("CoronaryRefined.mp4" if refined else "CoronaryTracked.mp4")
try:
    for row in frames:
        f = row["frame"]
        t = row["time_s"]
        p = np.array(row["position_mm"])
        im = load_frame(f)
        clean.stdin.write(im.tobytes())
        draw = ImageDraw.Draw(im, "RGBA")
        draw.rounded_rectangle((1465, 46, 1864, 468), radius=25, fill=(6, 18, 28, 210))
        draw.text((1500, 68), "LCx    /    Route tracker", font=bold, fill=mint)
        for line in lines:
            draw.line([project(q) for q in line], fill="#A46D68", width=5, joint="curve")
        trail = [project(q) for q in pos[: np.searchsorted(times, t)]] + [project(p)]
        if len(trail) > 1:
            draw.line(trail, fill=mint, width=5, joint="curve")
        x, y = project(pos[-1])
        draw.ellipse((x - 8, y - 8, x + 8, y + 8), outline="#FFCD72", width=3)
        x, y = project(p)
        draw.ellipse((x - 8, y - 8, x + 8, y + 8), fill="white", outline=mint, width=3)
        draw.text(
            (1500, 407), f"{t * 1000:05.1f} / {times[-1] * 1000:.0f} ms", font=bold, fill="white"
        )
        draw.rounded_rectangle((54, 925, 1086, 1034), radius=18, fill=(6, 18, 28, 205))
        draw.text(
            (80, 937),
            "Tracking camera    /    10 µm robot enlarged 28×    /    Resting flow",
            fill="white",
            font=bold,
        )
        draw.text(
            (80, 979),
            "VMR 0073    •    The camera follows the robot along the highlighted path.",
            font=font,
            fill=mint,
        )
        if refined and f == 88:
            im.save(out / "CoronaryRefined.png")
        guided.stdin.write(im.tobytes())
finally:
    for proc in (clean, guided):
        proc.stdin.close()
    if any(code != 0 for code in [clean.wait(), guided.wait()]):
        raise RuntimeError("Encoding failed")
