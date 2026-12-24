"""抽取展示视频的若干帧拼成预览图，便于检查排版。用法：python tools/reel_frames.py alpasim 1.5 8 20"""
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg
from PIL import Image

FF = imageio_ffmpeg.get_ffmpeg_exe()
V = Path(__file__).resolve().parent.parent / "assets" / "videos"
name, times = sys.argv[1], [float(t) for t in sys.argv[2:]]
tmp = Path(sys.argv[0]).resolve().parent / "_frames"
tmp.mkdir(exist_ok=True)
ims = []
for i, t in enumerate(times):
    p = tmp / f"{name}_{i}.png"
    subprocess.run([FF, "-y", "-loglevel", "error", "-ss", str(t), "-i", str(V / f"{name}.mp4"), "-frames:v", "1", str(p)])
    ims.append(Image.open(p).convert("RGB").resize((960, 540)))
sheet = Image.new("RGB", (960, 548 * len(ims)), "white")
for i, im in enumerate(ims):
    sheet.paste(im, (0, 548 * i))
out = tmp / f"{name}_sheet.png"
sheet.save(out)
print(out)
