"""Compose two locked projections of the same simulated 3D microrobot."""

import bisect
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

root = Path("results/animations")
run = json.loads((root / "lad_camera.json").read_text())
rows = run["samples"]
ts = [r["t"] for r in rows]
assert all(b > a for a, b in zip(ts[:-1], ts[1:], strict=True))
base = Image.open(root / "Epicardium.png").convert("RGBA")
lumen = Image.open(root / "OpenedLAD.png").convert("RGBA")
assert base.size == lumen.size == (2400, 3000)
bg = "#09151F"
white = "#F0F4F5"
muted = "#B3C7D1"
mint = "#69FCE2"
gold = "#FFCF77"
font = {}


def label(d, xy, s, n, col=white, b=False, anchor="lt"):
    key = (n, b)
    if key not in font:
        font[key] = ImageFont.truetype("C:/Windows/Fonts/segoeui" + ("b" if b else "") + ".ttf", n)
    d.text(xy, s, font=font[key], fill=col, anchor=anchor)


def paste(im, layer, box):
    x, y, w, h = box
    im.paste(layer.resize((w, h), Image.Resampling.LANCZOS), (x, y))


canvas = Image.new("RGB", (1920, 1080), bg)
body = Image.new("RGB", base.size, bg)
body.paste(base, mask=base.getchannel("A"))
box1 = (34, 106, 704, 880)
paste(canvas, body, box1)
crop = (690, 1260, 2010, 2820)
box2 = (827, 121, 726, 858)
detail = Image.blend(Image.new("RGB", base.size, "#0B1521"), body, 0.37)
detail.paste(lumen, mask=lumen.getchannel("A"))
paste(canvas, detail.crop(crop), box2)
d = ImageDraw.Draw(canvas)
label(d, (62, 43), "Whole heart", 39, white, True)
label(d, (821, 43), "Left coronary artery", 39, white, True)
label(d, (1547, 60), "CUTAWAY", 22, mint, True, "rt")
d.line((779, 45, 779, 980), fill="#38505F", width=2)
d.line((50, 999, 1868, 999), fill="#38505F", width=2)
label(
    d,
    (62, 1026),
    "Procedural heart    /    Resting flow    /    10 µm robot shown enlarged    /    Surface veins and fat are illustrative",
    23,
    muted,
)
label(d, (1590, 156), "SIMULATION TIME", 22, muted, True)
label(d, (1590, 346), "VESSEL", 22, muted, True)
label(d, (1590, 551), "REPLAY KEY", 22, muted, True)
for i, (name, col) in enumerate([("Robot", mint), ("LAD target", gold), ("Path travelled", mint)]):
    y = 621 + i * 57
    if i == 2:
        d.line((1591, y, 1623, y), fill=col, width=3)
    else:
        d.ellipse((1597, y - 10, 1617, y + 10), fill=col if i == 0 else None, outline=col, width=3)
    label(d, (1643, y - 14), name, 25)
label(d, (1590, 851), "One run", 28, white, True)
label(d, (1590, 900), "Two fixed views", 25, muted)
label(d, (1590, 937), "Seed " + str(run["seed"]), 23, muted)


def project(uv, view):
    x, y, w, h = (box1, box2)[view]
    a, b, c, e = ((0, 0, *base.size), crop)[view]
    return x + (uv[0] * base.width - a) * w / (c - a), y + (uv[1] * base.height - b) * h / (e - b)


def at(t):
    i = min(len(rows) - 1, max(1, bisect.bisect_left(ts, t)))
    k = (t - ts[i - 1]) / (ts[i] - ts[i - 1])
    uv = [a + k * (b - a) for a, b in zip(rows[i - 1]["uv"], rows[i]["uv"], strict=True)]
    return i, uv, rows[i if k >= 0.5 else i - 1]["edge"]


names = {
    "LMCA": "Left main",
    "LAD_prox": "Proximal LAD",
    "LAD_mid": "Mid LAD",
    "LAD_dist": "Distal LAD",
}


def frame(f):
    im = canvas.copy()
    d = ImageDraw.Draw(im, "RGBA")
    t = min(200, f) * ts[-1] / 200
    i, uv, edge = at(t)
    for view in (0, 1):
        trace = [project(row["uv"], view) for row in rows[:i]] + [project(uv, view)]
        a, b = project(rows[-1]["uv"], view)
        d.ellipse((a - 13, b - 13, a + 13, b + 13), outline=gold, width=4)
        d.line(trace, fill=(0, 10, 20, 190), width=6, joint="curve")
        d.line(trace, fill=mint, width=3, joint="curve")
        x, y = trace[-1]
        radius = (10, 14)[view]
        d.ellipse(
            (x - radius - 4, y - radius - 4, x + radius + 4, y + radius + 4),
            fill="#082637",
            outline=white,
            width=2,
        )
        d.ellipse((x - radius + 1, y - radius + 1, x + radius - 1, y + radius - 1), fill=mint)
        d.ellipse((x - 5, y - 6, x - 1, y - 2), fill=white)
        assert (x - a) ** 2 + (y - b) ** 2 < 0.0001 if f >= 200 else True
    label(d, (1588, 210), f"{t:.3f} s", 47, white, True)
    d.line((1592, 292, 1851, 292), fill="#38505F", width=5)
    d.line((1592, 292, 1592 + 259 * t / ts[-1], 292), fill=mint, width=5)
    label(d, (1590, 399), names[edge], 30, white, True)
    label(
        d,
        (1590, 455),
        "Target reached" if f >= 200 else "In transit",
        26,
        gold if f >= 200 else mint,
    )
    return im


still = frame(96)
still.save(root / "HeartReplay.png")
if "--preview" in sys.argv:
    still.resize((1152, 648)).save(root / "paired_preview.png")
else:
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
            "25",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "15",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(root / "HeartReplay.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    for f in range(225):
        proc.stdin.write(frame(f).tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError("Video encoding failed")

