"""Composite a projected vessel locator, simulated time and marker scale on the Cycles frames."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

out = Path("results/animations")
data = json.loads((out / "lcx_samples.json").read_text())
tree = json.loads((Path("exported_assets/vmr_cohort") / (data["model"] + ".json")).read_text())
samples = data["samples"]
times = np.array([s["t"] for s in samples])
points = np.array([s["p"] for s in samples])
lines = [1000 * np.array(e["centerline"]) for e in tree["edges"]]
cloud = np.vstack(lines)
centre = cloud.mean(0)
_, _, basis = np.linalg.svd(cloud - centre, full_matrices=False)
projection = basis[:2].T
extent = (cloud - centre) @ projection
scale = 234 / max(np.ptp(extent, axis=0))


def project(p):
    return tuple(
        np.rint(
            (((p - centre) @ projection) - (extent.min(0) + extent.max(0)) / 2) * scale
            + [1690, 226]
        ).astype(int)
    )


mapped = [project(p) for p in points]
fonts = {}
for size in [21, 23, 26, 30, 42, 50]:
    for suffix in ["", "b"]:
        fonts[size, suffix] = ImageFont.truetype(f"C:/Windows/Fonts/segoeui{suffix}.ttf", size)
mint = "#6BEBDE"
white = "#FFF9EF"
soft = "#E2D6D6"


def text(x, y, msg, size=26, color=white, bold=False, anchor="lt"):
    draw.text(
        (x, y),
        msg,
        font=fonts[size, "b" if bold else ""],
        fill=color,
        anchor=anchor,
        stroke_width=1,
        stroke_fill=(18, 9, 11, 90),
    )


proc = subprocess.Popen(
    [
        sys.argv[1],
        "-y",
        "-loglevel",
        "error",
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
        "-crf",
        "16",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out / "CoronaryCloseup.mp4"),
    ],
    stdin=subprocess.PIPE,
)
for f in range(1, 265):
    im = Image.open(out / "lcx_frames" / f"shot{f:04}.png").convert("RGB")
    draw = ImageDraw.Draw(im, "RGBA")
    t = float(np.interp(f, [1, 84, 85, 180, 181, 264], [0, 0.18, 0.18, 0.21, 0.21, 0.6]))
    ix = np.searchsorted(times, t).clip(0, len(times) - 1)
    mode = 0 if f <= 84 else 1 if f <= 180 else 2
    for y in range(215):
        draw.line((0, y, 1920, y), fill=(10, 7, 12, int(188 * (1 - y / 215) ** 1.25)))
        draw.line((0, 1079 - y, 1920, 1079 - y), fill=(10, 7, 12, int(237 * (1 - y / 215) ** 0.8)))
    text(68, 60, "CARDIO–ENV     /     VMR 0073     /     RESTING FLOW", 23, mint, True)
    text(
        66,
        105,
        ["Entering the circumflex", "A 10 µm microrobot", "Distal circumflex"][mode],
        50,
        white,
        True,
    )
    text(
        68,
        176,
        [
            "Patient-derived geometry   •   Guided release",
            "Robot and illustrative red cells at the same scale",
            "Following the simulated path to the outlet",
        ][mode],
        26,
        soft,
    )
    draw.rounded_rectangle(
        (1530, 42, 1850, 394),
        radius=24,
        fill=(12, 16, 24, 187),
        outline=(255, 255, 255, 40),
        width=2,
    )
    text(1560, 67, "ROUTE   /   LCx", 21, mint, True)
    for line in lines:
        draw.line([project(p) for p in line], fill=(227, 164, 152, 222), width=4, joint="curve")
    draw.line(mapped[: ix + 1], fill=mint, width=5, joint="curve")
    x, y = mapped[-1]
    draw.ellipse((x - 6, y - 6, x + 6, y + 6), outline="#FFC874", width=3)
    x, y = mapped[ix]
    draw.ellipse((x - 8, y - 8, x + 8, y + 8), fill=white, outline=mint, width=3)
    text(68, 924, "SIMULATED TIME", 21, mint, True)
    text(68, 962, f"{1000 * t:05.1f} ms", 42, white, True)
    text(460, 924, "MARKER SIZE", 21, mint, True)
    text(460, 966, "1×   /   10 µm" if mode == 1 else "32× enlarged", 30, white, True)
    if f >= 248:
        text(915, 924, "FINAL OUTCOME", 21, mint, True)
        text(915, 966, "Reached LCx outlet", 30, white, True)
    else:
        text(915, 924, "LOCAL LUMEN DIAMETER", 21, mint, True)
        text(915, 966, f"{2 * samples[ix]['r']:.2f} mm", 30, white, True)
    text(1848, 926, "Simulation replay   /   Seed 1000", 23, white, True, "rt")
    text(1848, 969, "Illustrative materials and cell motion", 23, soft, False, "rt")
    draw.rectangle((68, 1030, 1850, 1035), fill=(255, 255, 255, 55))
    draw.rectangle((68, 1030, 68 + 1782 * t / 0.6, 1035), fill=mint)
    if f in (34, 122, 255):
        im.save(out / f"LCx_{f}.jpg", quality=95)
    proc.stdin.write(im.tobytes())
proc.stdin.close()
if proc.wait():
    raise RuntimeError("encoding failed")
