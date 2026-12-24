"""首页 hero 背景混剪：一个模型，驾驶 / 导航 / 真机操作 / 仿真操作交替出现。

用法：python tools/build_hero.py
输出：assets/videos/hero.mp4（1280x720、30 fps、无音频、可无缝循环）与封面 hero.jpg。
只取各素材里的纯画面区域（不含原视频的标题栏、字幕和小地图）。
领域标签不烧进视频，由网页按播放时间显示（js/site.js 的 HERO_SHOTS，顺序需与 SHOTS 一致）。
"""

import shutil
import tempfile
from pathlib import Path

from build_videos import BG_HEX, OUT, REAL_ARM, REAL_NAV, poster, run

W, H, FPS = 1280, 720, 30
CLIP = 4.0   # 每段在成片中的时长（秒）
XF = 0.6     # 段间交叉淡化时长
BENCH = Path(r"C:\Users\murphy.zhong\Videos\benchmark视频")
ALPA = BENCH / "alpasim视频"
DOJO = BENCH / "robodojo视频"

DRIVE, NAV, MANIP = (94, 200, 255), (95, 211, 160), (139, 124, 255)


def alpasim(uid):
    return next(f for f in ALPA.rglob("*.mp4") if uid in f.name)


# (源文件, 源起点秒, 播放倍速, 裁剪 w:h:x:y, 领域, 标签, 颜色)
# 导航源视频本身是 4×–5× 加速，且约 40% 是重复帧（造成卡顿）：先去掉重复帧，再均匀重排时间戳并运动补偿插帧到 30 fps。
# 真机操作用固定机位的第三人称视角，按原速播放，选运动最平顺的区间。
SHOTS = [
    (alpasim("9b4cdc78"), 2.0, 2.0, "840:473:30:517", "DRIVING", "NVIDIA AlpaSim · closed-loop", DRIVE),
    (REAL_NAV, 44.9, 0.4, "640:360:640:100", "NAVIGATION", "Unitree Go2-W · real robot", NAV),
    (REAL_ARM / "奈雪的茶第三视角.mp4", 12.5, 1.0, "1280:720:0:0", "MANIPULATION", "AgileX PiPER · real robot", MANIP),
    (DOJO / "泛化" / "make_toast" / "head.mp4", 4.0, 1.5, "640:360:0:60", "MANIPULATION", "RoboDojo · bimanual", MANIP),
    (alpasim("09528162"), 0.5, 2.0, "840:473:30:517", "DRIVING", "NVIDIA AlpaSim · closed-loop", DRIVE),
    (REAL_NAV, 80.9, 0.5, "640:360:640:100", "NAVIGATION", "Unitree Go2-W · real robot", NAV),
    (REAL_ARM / "瓶子第三视角.mp4", 8.5, 1.0, "1280:720:0:0", "MANIPULATION", "AgileX PiPER · real robot", MANIP),
    (DOJO / "精细操作" / "build_tower" / "head.mp4", 6.0, 1.5, "640:360:0:60", "MANIPULATION", "RoboDojo · bimanual", MANIP),
]


def unique_frames(src, start, dur):
    """返回 [start, start+dur) 内非重复帧的序号。源视频加速时留下大量近似重复帧（带压缩噪声，mpdecimate 识别不全）。"""
    import subprocess
    import numpy as np
    from build_videos import FF
    raw = subprocess.run([FF, "-hide_banner", "-loglevel", "error", "-ss", str(start), "-t", str(dur), "-i", str(src),
                          "-vf", "crop=640:400:640:60,scale=160:100,format=gray", "-f", "rawvideo", "-"],
                         capture_output=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, 100, 160).astype(np.float32)
    d = np.abs(np.diff(fr, axis=0)).mean(axis=(1, 2))
    thr = 0.35 * np.median(d)
    keep, last = [0], fr[0]
    for i in range(1, len(fr)):
        if np.abs(fr[i] - last).mean() > thr:
            keep.append(i)
            last = fr[i]
    return keep


def main():
    work = Path(tempfile.mkdtemp(prefix="hero_"))
    try:
        parts = []
        for i, (src, start, speed, crop, domain, text, color) in enumerate(SHOTS):
            part = work / f"s{i}.mp4"
            raw = CLIP * speed
            mci = f"minterpolate=fps={FPS}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,"
            if src == REAL_NAV:
                # 只保留非重复帧，均匀铺满 CLIP 秒，再运动补偿插帧到 30 fps
                keep = unique_frames(src, start, raw)
                sel = "+".join(f"eq(n,{k})" for k in keep)
                retime = f"select='{sel}',setpts=N/({len(keep) / CLIP:.4f}*TB),{mci}"
                fc = (f"[0:v]trim=start={start}:end={start + raw},setpts=PTS-STARTPTS,{retime}fps={FPS},"
                  f"crop={crop},scale={W}:{H}:flags=lanczos,setsar=1,format=yuv420p")
            else:
                interp = mci if speed < 1 else ""
                fc = (f"[0:v]trim=start={start}:end={start + raw},setpts=(PTS-STARTPTS)/{speed},{interp}fps={FPS},"
                      f"crop={crop},scale={W}:{H}:flags=lanczos,setsar=1,format=yuv420p")
            run(["-i", str(src), "-filter_complex", fc, "-t", str(CLIP),
                 "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-an", str(part)])
            parts.append(part)
            print(f"  shot {i + 1}/{len(SHOTS)} {domain} {text}", flush=True)

        # 交叉淡化串联；首尾淡入淡出到背景色，保证循环播放时衔接自然
        inputs, chain, prev, t = [], [], "[0:v]", CLIP
        for i, p in enumerate(parts):
            inputs += ["-i", str(p)]
            if i:
                t -= XF
                chain.append(f"{prev}[{i}:v]xfade=transition=fade:duration={XF}:offset={t:.2f}[x{i}]")
                prev = f"[x{i}]"
                t += CLIP
        total = t
        chain.append(f"{prev}fade=t=in:st=0:d=0.6:c={BG_HEX},fade=t=out:st={total - 0.6:.2f}:d=0.6:c={BG_HEX},format=yuv420p[out]")
        out = OUT / "hero.mp4"
        run([*inputs, "-filter_complex", ";".join(chain), "-map", "[out]",
             "-c:v", "libx264", "-preset", "slow", "-crf", "27", "-pix_fmt", "yuv420p", "-r", str(FPS), "-an",
             "-movflags", "+faststart", str(out)])
        poster(out, 1.5, OUT / "hero.jpg")
        print(f"hero: {total:.1f}s, {out.stat().st_size / 1e6:.1f} MB")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
