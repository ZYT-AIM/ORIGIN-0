"""把各 Benchmark 的评测视频剪成统一风格的展示长视频。

用法：
    python tools/build_videos.py "C:/Users/murphy.zhong/Videos/benchmark视频"            # 全部
    python tools/build_videos.py "C:/Users/murphy.zhong/Videos/benchmark视频" alpasim    # 只做一个

统一规格：1920x1080、30 fps、H.264、无音频；背景色与网页一致（#0b0d17）；
每段开头 3 秒标题卡；片段之间 0.3 秒淡入淡出；右下角统一 ORIGIN-0 水印。
输出：assets/videos/<name>.mp4 与封面 <name>.jpg。
"""

import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

FF = imageio_ffmpeg.get_ffmpeg_exe()
OUT = Path(__file__).resolve().parent.parent / "assets" / "videos"
W, H, FPS = 1920, 1080, 30
BG = (11, 13, 23)
BG_HEX = "0x0b0d17"
ACCENT = (139, 124, 255)
TEAL = (94, 212, 178)
FONT_B = "C:/Windows/Fonts/segoeuib.ttf"
FONT_SB = "C:/Windows/Fonts/seguisb.ttf"
FONT_R = "C:/Windows/Fonts/segoeui.ttf"
FONT_M = "C:/Windows/Fonts/consola.ttf"
X264 = ["-c:v", "libx264", "-preset", "medium", "-crf", "24", "-pix_fmt", "yuv420p", "-r", str(FPS), "-an"]


def font(path, size):
    return ImageFont.truetype(path, size)


def run(args):
    r = subprocess.run([FF, "-hide_banner", "-loglevel", "error", "-y", *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode:
        raise RuntimeError(r.stderr[-2000:])


def duration(p):
    out = subprocess.run([FF, "-hide_banner", "-i", str(p)], capture_output=True, text=True, encoding="utf-8", errors="replace").stderr
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", out)
    return int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3])


# ---------------------------------------------------------------- overlays
def watermark(img):
    d = ImageDraw.Draw(img)
    f = font(FONT_B, 26)
    text_a, text_b = "ORIGIN", "-0"
    wa = d.textlength(text_a, font=f)
    wb = d.textlength(text_b, font=f)
    x, y = W - 48 - wa - wb, H - 58
    d.text((x, y), text_a, font=f, fill=(255, 255, 255, 150))
    d.text((x + wa, y), text_b, font=f, fill=ACCENT + (190,))


def blank():
    return Image.new("RGBA", (W, H), (0, 0, 0, 0))


def title_card(path, kicker, title, subtitle, metric):
    img = Image.new("RGB", (W, H), BG)
    # 柔和的紫色光晕，与网页 hero 一致
    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    for i in range(60, 0, -1):
        a = int(70 * (1 - i / 60) ** 2)
        gd.ellipse((W / 2 - 18 * i, -260 - 6 * i, W / 2 + 18 * i, 140 + 6 * i), fill=ACCENT + (a // 6,))
    img = Image.alpha_composite(img.convert("RGBA"), glow)
    d = ImageDraw.Draw(img)

    def center(text, f, y, fill):
        d.text(((W - d.textlength(text, font=f)) / 2, y), text, font=f, fill=fill)

    center(kicker.upper(), font(FONT_B, 30), 360, ACCENT)
    center(title, font(FONT_B, 104), 410, (255, 255, 255))
    center(subtitle, font(FONT_R, 38), 560, (190, 196, 220))
    f = font(FONT_SB, 40)
    tw = d.textlength(metric, font=f)
    x0, y0 = (W - tw) / 2 - 36, 650
    d.rounded_rectangle((x0, y0, x0 + tw + 72, y0 + 76), radius=38, fill=(27, 33, 56), outline=(60, 68, 110), width=2)
    d.text((x0 + 36, y0 + 12), metric, font=f, fill=(255, 255, 255))
    watermark(img)
    img.convert("RGB").save(path)


def chip(d, xy, text, f, fill=(20, 26, 46, 215), color=(235, 238, 250)):
    x, y = xy
    tw = d.textlength(text, font=f)
    d.rounded_rectangle((x, y, x + tw + 28, y + f.size + 18), radius=8, fill=fill)
    d.text((x + 14, y + 7), text, font=f, fill=color)


# ---------------------------------------------------------------- segments
def encode_card(card_png, out, seconds=3.0):
    run(["-loop", "1", "-t", str(seconds), "-i", str(card_png),
         "-vf", f"fps={FPS},format=yuv420p,fade=t=in:st=0:d=0.5:c={BG_HEX},fade=t=out:st={seconds - 0.4}:d=0.4:c={BG_HEX}", *X264, str(out)])


def encode_clip(src, overlay_png, out, speed=1.0, layout="fit"):
    """layout: fit = 等比缩放居中；alpasim = 拆分 BEV 与相机重新排版。"""
    dur = duration(src) / speed
    fade = f"fade=t=in:st=0:d=0.3:c={BG_HEX},fade=t=out:st={max(0, dur - 0.3):.2f}:d=0.3:c={BG_HEX}"
    if layout == "split2":
        # LIBERO-Plus 原始 512x256：左 256 为第三人称视角，右 256 为腕部视角，各放大成 800x800
        fc = (
            f"color=c={BG_HEX}:s={W}x{H}:r={FPS}:d={dur:.2f}[bg];"
            f"[0:v]setpts=PTS/{speed},fps={FPS},split[a][b];"
            f"[a]crop=256:256:0:0,scale=800:800:flags=lanczos[agent];"
            f"[b]crop=256:256:256:0,scale=800:800:flags=lanczos[wrist];"
            f"[bg][agent]overlay=148:206[t1];[t1][wrist]overlay=972:206[t2];"
            f"[t2][1:v]overlay=0:0,{fade},format=yuv420p"
        )
    elif layout == "alpasim":
        # 原始 900x1000：上半 BEV（x 62-535, y 30-503），下半前视相机（x 30-870, y 517-990）
        fc = (
            f"color=c={BG_HEX}:s={W}x{H}:r={FPS}:d={dur:.2f}[bg];"
            f"[0:v]setpts=PTS/{speed},fps={FPS},split[a][b];"
            f"[a]crop=840:473:30:517,scale=1160:654:flags=lanczos[cam];"
            f"[b]crop=473:473:62:30,scale=654:654:flags=lanczos[bev];"
            f"[bg][cam]overlay=60:206[t1];[t1][bev]overlay=1246:206[t2];"
            f"[t2][1:v]overlay=0:0,{fade},format=yuv420p"
        )
    else:
        fc = (
            f"[0:v]setpts=PTS/{speed},fps={FPS},scale={W}:{H}:force_original_aspect_ratio=decrease:flags=lanczos,"
            f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color={BG_HEX}[v];"
            f"[v][1:v]overlay=0:0,{fade},format=yuv420p"
        )
    run(["-i", str(src), "-loop", "1", "-i", str(overlay_png), "-filter_complex", fc, "-t", f"{dur:.2f}", *X264, str(out)])
    return dur


def encode_dual(srcs, overlay_png, out):
    """真机双视角：srcs = (腕部, 第三人称, s, b)，对齐关系 t_third = s*t_wrist + b。
    只保留两路都有画面的区间；第三人称裁剪后按 s 变速，使两路逐帧对应。"""
    wrist, third, s, b = srcs
    wd, td = duration(wrist), duration(third)
    lo = max(0.0, -b / s)
    hi = min(wd, (td - b) / s)
    dur = hi - lo
    fade = f"fade=t=in:st=0:d=0.3:c={BG_HEX},fade=t=out:st={max(0, dur - 0.3):.2f}:d=0.3:c={BG_HEX}"
    t0, t1 = s * lo + b, s * hi + b
    fc = (
        f"color=c={BG_HEX}:s={W}x{H}:r={FPS}:d={dur:.2f}[bg];"
        f"[0:v]trim=start={lo:.3f}:end={hi:.3f},setpts=PTS-STARTPTS,fps={FPS},scale=-2:590:flags=lanczos[wr];"
        f"[1:v]trim=start={t0:.3f}:end={t1:.3f},setpts=(PTS-STARTPTS)/{s:.4f},fps={FPS},scale=1049:590:flags=lanczos[tp];"
        f"[bg][tp]overlay=59:206[t1];[t1][wr]overlay=1132:206[t2];"
        f"[t2][2:v]overlay=0:0,{fade},format=yuv420p"
    )
    run(["-i", str(wrist), "-i", str(third), "-loop", "1", "-i", str(overlay_png),
         "-filter_complex", fc, "-t", f"{dur:.2f}", *X264, str(out)])
    return dur


def concat(parts, out):
    lst = out.with_suffix(".txt")
    lst.write_text("".join(f"file '{p.as_posix()}'\n" for p in parts), encoding="utf-8")
    run(["-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", "-movflags", "+faststart", str(out)])
    lst.unlink()


def poster(video, at, out):
    run(["-ss", str(at), "-i", str(video), "-frames:v", "1", "-q:v", "3", str(out)])


# ---------------------------------------------------------------- benchmarks
def waymo(src):
    # 用户指定的场景与顺序
    picks = ["01_left_turn", "03_roadwork", "04_cyclists_crossing", "25_bike_down", "29_freeway_debris",
             "08_night_crossing", "11_following_traffic", "13_pedestrian_ahead", "21_tracks_and_cones",
             "22_night_roadwork", "23_downtown_turn"]
    card = dict(kicker="ORIGIN-0 · Open-loop planning", title="Waymo WOD-E2E",
                subtitle="Three front cameras in, 5 s trajectory out · roadwork, cyclists, pedestrians, day and night",
                metric="RFS 8.22  ·  Spotlight 7.50")
    clips = []
    for n, name in enumerate(picks, 1):
        ov = blank(); d = ImageDraw.Draw(ov)
        # 源视频左上角自带原始编号（如 25），用同色块盖住并按成片顺序重新编号
        d.rounded_rectangle((26, 200, 97, 253), radius=8, fill=(24, 62, 66, 255))
        fn = font("C:/Windows/Fonts/consolab.ttf", 32)
        d.text((61.5, 226.5), f"{n:02d}", font=fn, fill=TEAL, anchor="mm")
        watermark(ov)
        clips.append((src / "waymo视频" / f"{name}.mp4", ov, 1.0, "fit"))
    return card, clips


def alpasim(src):
    cats = [("follow", "Car following"), ("interaction", "Interaction"), ("navigation", "Route navigation"),
            ("traffic_light", "Traffic lights"), ("vru", "Vulnerable road users")]
    card = dict(kicker="ORIGIN-0 · Closed-loop driving", title="NVIDIA AlpaSim",
                subtitle="Neural-rendered scenes, zero-shot · shown at 2× speed",
                metric="AlpaSim Score 85.2")
    # 排除有碰撞的片段（2466266e：后车追尾，collision_rear = 1.00）
    exclude = {"2466266e"}
    clips, n = [], 0
    for folder, label in cats:
        files = [f for f in sorted((src / "alpasim视频" / folder).glob("*.mp4")) if f.name[7:15] not in exclude]
        if folder == "follow":  # 9b4cdc78 离参考轨迹最近，放在最前
            files.sort(key=lambda f: f.name[7:15] != "9b4cdc78")
        for f in files[:2]:
            n += 1
            ov = blank(); d = ImageDraw.Draw(ov)
            # 顶部标题栏：编号 + 场景类别，风格与 Waymo / RoboTwin 视频一致
            d.rounded_rectangle((60, 70, 60 + 76, 70 + 64), radius=10, fill=(24, 58, 60, 255))
            d.text((60 + 38 - d.textlength(f"{n:02d}", font=font(FONT_M, 34)) / 2, 82), f"{n:02d}", font=font(FONT_M, 34), fill=TEAL)
            d.text((160, 70), label, font=font(FONT_B, 48), fill=(255, 255, 255))
            right = "ALPASIM  ·  CLOSED-LOOP  ·  2×"
            fm = font(FONT_M, 28)
            d.text((W - 60 - d.textlength(right, font=fm), 86), right, font=fm, fill=TEAL)
            d.line((60, 168, W - 60, 168), fill=(40, 48, 80, 255), width=2)
            chip(d, (76, 222), "Front camera", font(FONT_SB, 24))
            chip(d, (1262, 222), "Bird's-eye view", font(FONT_SB, 24))
            # 图例
            fl, y = font(FONT_R, 26), 892
            d.line((60, y + 16, 104, y + 16), fill=(255, 165, 0, 255), width=6)
            d.text((118, y), "ORIGIN-0 planned trajectory", font=fl, fill=(200, 205, 225))
            d.rounded_rectangle((500, y + 4, 528, y + 30), radius=4, fill=(200, 235, 205, 255), outline=(60, 60, 60, 255), width=2)
            d.text((542, y), "Ego vehicle", font=fl, fill=(200, 205, 225))
            d.rounded_rectangle((740, y + 4, 768, y + 30), radius=4, fill=(215, 215, 215, 255), outline=(60, 60, 60, 255), width=2)
            d.text((782, y), "Other agents", font=fl, fill=(200, 205, 225))
            watermark(ov)
            clips.append((f, ov, 2.0, "alpasim"))
    return card, clips


def robotwin(src):
    picks = ["01_hanging_mug", "03_blocks_ranking_size", "05_handover_block", "08_stamp_seal", "09_turn_switch",
             "10_place_dual_shoes", "12_beat_block_hammer", "14_scan_object", "15_stack_blocks_three", "16_lift_pot",
             "19_stack_bowls_three", "20_place_cans_plasticbox"]
    card = dict(kicker="ORIGIN-0 · Bimanual manipulation", title="RoboTwin 2.0",
                subtitle="Randomized scenes and unseen instructions · trained on clean demos only",
                metric="Avg SR 77.28%  ·  Clean 85.04%  ·  Random 69.52%")
    clips = []
    for name in picks:
        ov = blank(); watermark(ov)
        clips.append((src / "robotwin视频" / "multiepisode" / f"{name}.mp4", ov, 1.0, "fit"))
    return card, clips


def robodojo(src):
    picks = [("泛化", "make_toast", "GENERALIZATION"), ("泛化", "sort_nesting_dolls_by_size", "GENERALIZATION"),
             ("精细操作", "build_tower", "PRECISION"), ("精细操作", "insert_tubes", "PRECISION"),
             ("长程", "organize_table", "LONG-HORIZON"), ("长程", "put_bottles_into_dustbin", "LONG-HORIZON"),
             ("记忆", "cover_blocks", "MEMORY"), ("记忆", "press_by_number", "MEMORY")]
    card = dict(kicker="ORIGIN-0 · Bimanual manipulation", title="RoboDojo",
                subtitle="Generalization · Precision · Long-horizon · Memory",
                metric="SR 23.72%  ·  Score 28.84")
    clips = []
    for cat, task, tag in picks:
        ov = blank(); d = ImageDraw.Draw(ov)
        # 右上角能力维度标签（原视频该位置无文字）
        f = font(FONT_B, 24)
        tw = d.textlength(tag, font=f)
        chip(d, (W - 40 - tw - 28, 24), tag, f, fill=(24, 58, 60, 230), color=TEAL)
        watermark(ov)
        clips.append((src / "robodojo视频" / cat / task / "combined.mp4", ov, 1.0, "fit"))
    return card, clips


REAL_ARM = Path(r"C:\Users\murphy.zhong\Videos\真机部署\操作视频")


# 腕部/第三人称时间对齐 t_third = s*t_wrist + b（由运动曲线拟合，并用成对帧人工核对）
SYNC = {"瓶子": (1.37, -2.9), "奈雪的茶": (1.37, 2.85), "文件夹": (1.37, -5.6)}


def realarm(_src):
    tasks = [("瓶子", "Take the bottle out of the basket", "Take the plastic bottle out of the storage basket and put it on the table."),
             ("奈雪的茶", "Put the tea bag into the basket", "Pick up the tea bag and put it into the storage basket."),
             ("文件夹", "Move the folder from the rack to the basket", "Take the folder out of the file rack and put it into the storage basket.")]
    card = dict(kicker="ORIGIN-0 · Real-world manipulation", title="AgileX PiPER",
                subtitle="Zero-shot · wrist fisheye camera as the only input · no data from this platform",
                metric="3 tasks  ·  6-DoF joint targets + gripper")
    clips = []
    for n, (stem, title, instruction) in enumerate(tasks, 1):
        wrist, third = REAL_ARM / f"{stem}.mp4", REAL_ARM / f"{stem}第三视角.mp4"
        s, off = SYNC[stem]
        k = s
        ov = blank(); d = ImageDraw.Draw(ov)
        fm = font(FONT_M, 34)
        d.rounded_rectangle((60, 70, 136, 134), radius=10, fill=(24, 58, 60, 255))
        d.text((98 - d.textlength(f"{n:02d}", font=fm) / 2, 82), f"{n:02d}", font=fm, fill=TEAL)
        d.text((160, 70), title, font=font(FONT_B, 48), fill=(255, 255, 255))
        right = "REAL ROBOT  ·  ZERO-SHOT"
        fr = font(FONT_M, 28)
        d.text((W - 60 - d.textlength(right, font=fr), 86), right, font=fr, fill=TEAL)
        d.line((60, 168, W - 60, 168), fill=(40, 48, 80, 255), width=2)
        chip(d, (75, 222), f"Third-person view · illustration only · {k:.1f}×" if abs(k - 1) > 0.05 else "Third-person view · illustration only", font(FONT_SB, 24))
        chip(d, (1147, 222), "Wrist camera · model input", font(FONT_SB, 24))
        # 指令栏，与 RoboDojo 视频底部一致
        d.rounded_rectangle((59, 830, W - 59, 910), radius=12, fill=(20, 26, 46, 255))
        d.text((90, 855), "INSTRUCTION", font=font(FONT_B, 22), fill=ACCENT)
        d.line((250, 846, 250, 894), fill=(60, 68, 110, 255), width=2)
        d.text((278, 848), instruction, font=font(FONT_R, 34), fill=(235, 238, 250))
        watermark(ov)
        clips.append(((wrist, third, s, off), ov, 1.0, "dual"))
    return card, clips


def header(d, n, title, right):
    """与 AlpaSim / 真机视频一致的顶部标题栏：编号 + 标题 + 右侧标签 + 分隔线。标题过长时自动缩小字号。"""
    d.rounded_rectangle((60, 70, 136, 134), radius=10, fill=(24, 58, 60, 255))
    fn = font(FONT_M, 34)
    d.text((98 - d.textlength(f"{n:02d}", font=fn) / 2, 82), f"{n:02d}", font=fn, fill=TEAL)
    fm = font(FONT_M, 28)
    right_w = d.textlength(right, font=fm)
    d.text((W - 60 - right_w, 86), right, font=fm, fill=TEAL)
    max_w = W - 60 - right_w - 60 - 160
    size = 48
    while size > 28 and d.textlength(title, font=font(FONT_B, size)) > max_w:
        size -= 2
    d.text((160, 70 + (64 - size * 1.3) / 2), title, font=font(FONT_B, size), fill=(255, 255, 255))
    d.line((60, 168, W - 60, 168), fill=(40, 48, 80, 255), width=2)


LIBERO_PLUS = Path(r"C:\Users\murphy.zhong\Downloads\libero-plus\libero-plus")
# LIBERO-Long（LIBERO-10）任务的完整指令；文件名里是截断版
LIBERO_TASKS = {
    "01": "Pick up the book and place it in the back compartment of the caddy",
    "02": "Put both moka pots on the stove",
    "03": "Put both the alphabet soup and the cream cheese box in the basket",
    "04": "Put both the alphabet soup and the tomato sauce in the basket",
    "05": "Put both the cream cheese box and the butter in the basket",
    "06": "Put the black bowl in the bottom drawer of the cabinet and close it",
    "07": "Put the white mug on the left plate and put the yellow and white mug on the right plate",
    "08": "Put the white mug on the plate and put the chocolate pudding to the right of the plate",
    "09": "Put the yellow and white mug in the microwave and close it",
    "10": "Turn on the stove and put the moka pot on it",
}


def liberoplus(_src):
    card = dict(kicker="ORIGIN-0 · Zero-shot robustness", title="LIBERO-Plus",
                subtitle="Long-horizon LIBERO tasks under perturbations · fine-tuned on standard LIBERO only",
                metric="Overall SR 78.1%")
    clips = []
    for i, f in enumerate(sorted(LIBERO_PLUS.glob("*.mp4")), 1):
        task = LIBERO_TASKS.get(f.name[:2], f.stem[3:].replace("_", " ").capitalize())
        ov = blank(); d = ImageDraw.Draw(ov)
        header(d, i, task, "LIBERO-PLUS  ·  ZERO-SHOT")
        chip(d, (164, 222), "Third-person view", font(FONT_SB, 24))
        chip(d, (988, 222), "Wrist camera", font(FONT_SB, 24))
        watermark(ov)
        clips.append((f, ov, 1.0, "split2"))
    return card, clips


REAL_NAV = Path(r"C:\Users\murphy.zhong\Downloads\室外+室内导航_拼接版_人脸打码.mp4")


def encode_pano(src, overlay_png, out):
    """真机导航：源视频 1920x636（全景相机拆成左/前/右三路），截取 [start, end) 后缩放到 1800x596 放进统一画布。"""
    path, start, end = src
    dur = end - start
    fade = f"fade=t=in:st=0:d=0.3:c={BG_HEX},fade=t=out:st={max(0, dur - 0.3):.2f}:d=0.3:c={BG_HEX}"
    fc = (
        f"color=c={BG_HEX}:s={W}x{H}:r={FPS}:d={dur:.2f}[bg];"
        f"[0:v]trim=start={start:.3f}:end={end:.3f},setpts=PTS-STARTPTS,fps={FPS},scale=1800:596:flags=lanczos[v];"
        f"[bg][v]overlay=60:206[t1];[t1][1:v]overlay=0:0,{fade},format=yuv420p"
    )
    run(["-i", str(path), "-loop", "1", "-i", str(overlay_png), "-filter_complex", fc, "-t", f"{dur:.2f}", *X264, str(out)])
    return dur


def realnav(_src):
    # 源视频 0-73.2 s 为室外、73.2 s 起为室内；各自开头约 3.5 s 有中文标题字幕，与本视频标题栏重复，跳过
    segs = [(4.0, 73.2, "Outdoor: sidewalks, crossings and traffic", "GOAL",
             "Reach a goal point with the route map (top right) · all compute on board, one RTX 5090"),
            (77.0, duration(REAL_NAV), "Indoor: desks, glass rooms and corridors", "TASK",
             "Free roaming: explore the office and avoid desks, glass walls and people")]
    card = dict(kicker="ORIGIN-0 · Real-world navigation", title="Unitree Go2-W",
                subtitle="Panoramic camera split into left, front and right views · goal point plus map",
                metric="Outdoor streets  ·  Indoor office")
    clips = []
    for n, (start, end, title, label, task) in enumerate(segs, 1):
        ov = blank(); d = ImageDraw.Draw(ov)
        header(d, n, title, "REAL ROBOT  ·  SPED UP")
        for i, name in enumerate(("Left view", "Front view", "Right view")):
            chip(d, (60 + 600 * i + 16, 222), name, font(FONT_SB, 24))
        d.rounded_rectangle((59, 830, W - 59, 910), radius=12, fill=(20, 26, 46, 255))
        d.text((90, 855), label, font=font(FONT_B, 22), fill=ACCENT)
        d.line((170, 846, 170, 894), fill=(60, 68, 110, 255), width=2)
        d.text((198, 848), task, font=font(FONT_R, 34), fill=(235, 238, 250))
        watermark(ov)
        clips.append(((REAL_NAV, start, end), ov, 1.0, "pano"))
    return card, clips


BUILDERS = {"waymo": waymo, "alpasim": alpasim, "robotwin": robotwin, "robodojo": robodojo, "realarm": realarm,
            "liberoplus": liberoplus, "realnav": realnav}
SOURCES = {}  # 预留：个别 Benchmark 的素材目录不在命令行根目录下时，在这里指定


def build(name, src):
    card, clips = BUILDERS[name](Path(SOURCES[name]) if name in SOURCES else src)
    work = Path(tempfile.mkdtemp(prefix=f"reel_{name}_"))
    try:
        title_card(work / "card.png", **card)
        parts = [work / "000_card.mp4"]
        encode_card(work / "card.png", parts[0])
        total = 3.0
        for i, (clip, ov, speed, layout) in enumerate(clips, 1):
            ov_path = work / f"ov{i:03d}.png"
            ov.save(ov_path)
            part = work / f"{i:03d}.mp4"
            if layout == "dual":
                total += encode_dual(clip, ov_path, part)
            elif layout == "pano":
                total += encode_pano(clip, ov_path, part)
            else:
                total += encode_clip(clip, ov_path, part, speed, layout)
            parts.append(part)
            print(f"  [{name}] {i}/{len(clips)} {(clip[0] if isinstance(clip, tuple) else clip).name}", flush=True)
        OUT.mkdir(parents=True, exist_ok=True)
        out = OUT / f"{name}.mp4"
        concat(parts, out)
        first = clips[0][0][0] if isinstance(clips[0][0], tuple) else clips[0][0]
        poster(out, 3.0 + min(4.0, duration(first) / clips[0][2] / 2), OUT / f"{name}.jpg")
        print(f"{name}: {total:.0f}s, {out.stat().st_size / 1e6:.1f} MB", flush=True)
        return {"name": name, "seconds": round(total, 1), "clips": len(clips)}
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    src = Path(sys.argv[1])
    names = sys.argv[2:] or list(BUILDERS)
    info = [build(n, src) for n in names]
    print(json.dumps(info, ensure_ascii=False))
