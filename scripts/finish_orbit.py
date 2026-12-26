"""Compose telemetry and outcome overlays on Blender's orbit_raw.mp4 with FFmpeg."""

import json
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

root = Path("results/animations")
ff = sys.argv[1]
data = json.loads((root / "verified_tracks.json").read_text())
tracks = [tr for tree in data["trees"].values() for tr in tree["tracks"]]
fontdir = Path("C:/Windows/Fonts")
fonts = {
    (b, n): ImageFont.truetype(str(fontdir / ("segoeuib.ttf" if b else "segoeui.ttf")), n)
    for b in (0, 1)
    for n in (22, 25, 28, 32, 38, 54)
}
mint = "#56EDCC"
white = "#F2F7FF"
muted = "#BBCEE2"
gold = "#FFD57C"


def label(x, y, txt, size=28, color=white, b=0):
    draw.text((x, y), txt, font=fonts[b, size], fill=color)


graph = (
    "[0:v]split=3[a][b][c];[a]trim=end_frame=301,setpts=PTS-STARTPTS[overview];"
    "[b]trim=start_frame=341,setpts=PTS-STARTPTS[fork];"
    "[c]trim=start_frame=301:end_frame=341,setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop=40[end];"
    "[overview][fork][end]concat=n=3:v=1:a=0[base];[base][1:v]overlay=shortest=1"
)
proc = subprocess.Popen(
    [
        ff,
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(root / "orbit_raw.mp4"),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-s",
        "1920x1080",
        "-r",
        "20",
        "-i",
        "-",
        "-filter_complex",
        graph,
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(root / "CoronaryOrbit.mp4"),
    ],
    stdin=subprocess.PIPE,
)
inset = Image.open(root / "preview341.png").crop((206, 12, 466, 366)).convert("RGBA")
for i in range(541):
    im = Image.new("RGBA", (1920, 1080))
    draw = ImageDraw.Draw(im)
    inside = 301 <= i < 461
    end = i >= 461
    n = 0 if i < 301 else 1 if i < 381 else 2 if i < 461 else 3
    if inside:
        draw.rounded_rectangle((45, 40, 890, 242), radius=22, fill="#091421DD")
        draw.rectangle((0, 948, 1920, 1080), fill="#091421DD")
        im.alpha_composite(inset, (1595, 54))
        label(1600, 410, "Anterior view", 25)
    label(80, 68, f"0{n + 1}   /   CORONARY NAVIGATION", 25, mint, 1)
    label(
        76,
        109,
        ["Two coronary trees", "LAD route", "Missed LCx turn", "Arrival map"][n],
        54,
        white,
        1,
    )
    label(
        80,
        187,
        [
            "10 independent releases",
            "The robot enters the LAD and reaches its target.",
            "The robot enters the LAD instead of the LCx.",
            "Eight guided runs and two passive runs",
        ][n],
        28,
    )
    if not inside:
        label(80, 320, "FLOW CONDITION", 22, mint, 1)
        label(80, 360, "2% of resting flow", 38, white, 1)
        label(80, 428, "Procedural heart   /   Seed 1000", 25, muted)
        label(80, 480, "Graph-guided steering", 28)
        label(80, 527, "Passive drift for comparison", 28)
        label(80, 685, "SIMULATION TIME", 22, mint, 1)
        label(80, 720, f"{min(i * 0.1, 30):04.1f} s", 54, white, 1)
        label(1360, 115, "TARGET", 22, muted, 1)
        label(1590, 115, "OUTCOME", 22, muted, 1)
        for j, tr in enumerate(tracks):
            y = 225 + j * 56 + (74 if j >= 6 else 0)
            if j in (0, 6):
                label(1360, y - 52, "LEFT TREE" if j == 0 else "RIGHT TREE", 22, mint, 1)
            name = (tr["target"] or "Passive").replace("_dist_tip", "").replace("_tip", "").upper()
            finished = end or i * 0.1 >= tr["t"][-1]
            status = (
                {"success": "Reached", "wrong_outlet": "Wrong outlet", "timeout": "Timeout"}[
                    tr["outcome"]
                ]
                if finished
                else "In transit"
            )
            label(1360, y, name, 25, white, 1)
            label(1590, y, status, 25, mint if status == "Reached" else gold if finished else muted)
        if end:
            label(80, 840, "5 reached  /  3 missed  /  2 timed out", 28, gold, 1)
    else:
        label(80, 864, f"Fork replay    /    {((i - 301) % 80) * 0.04:.2f} s", 32, white, 1)
    label(
        80,
        975,
        "10 µm robots shown enlarged    /    Illustrative heartbeat and tracers    /    Independent simulations",
        25,
        muted,
    )
    draw.rectangle((0, 1068, 1920 * (i + 1) / 541, 1080), fill=mint)
    proc.stdin.write(im.tobytes())
proc.stdin.close()
if proc.wait():
    raise RuntimeError("encoding failed")
