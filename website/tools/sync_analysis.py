"""估计真机腕部相机与第三人称视频之间的时间对应关系。

思路：机械臂一动，腕部画面整体在变，第三人称画面里机械臂区域也在变。
分别算两路视频的"运动强度"曲线，再搜索 时间缩放 s 与 偏移 b，使 t_third = s * t_wrist + b 时两条曲线相关性最高。
用法：python tools/sync_analysis.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np

R = Path(r"C:\Users\murphy.zhong\Videos\真机部署\操作视频")
TASKS = {"bottle": "瓶子", "tea": "奈雪的茶", "folder": "文件夹"}
GRID = 100  # 每秒采样点数


def motion_curve(path, size=(160, 120)):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    prev, ts, vals, i = None, [], [], 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        g = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(fr, size), cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
        if prev is not None:
            vals.append(float(np.abs(g - prev).mean()))
            ts.append(i / fps)
        prev = g
        i += 1
    cap.release()
    return np.array(ts), np.array(vals), fps, i / fps


def smooth(x, k):
    return np.convolve(x, np.ones(k) / k, mode="same")


def to_grid(ts, vals, dur):
    t = np.arange(0, dur, 1 / GRID)
    return t, np.interp(t, ts, vals)


def zscore(x):
    return (x - x.mean()) / (x.std() + 1e-9)


def search(tw, vw, tt, vt, dw, dt):
    """在 (s, b) 上网格搜索 t_third = s * t_wrist + b。"""
    best = (-2, None, None)
    sw = zscore(smooth(vw, GRID // 5))
    st = zscore(smooth(vt, GRID // 5))
    t3 = np.arange(len(st)) / GRID
    for s in np.arange(0.6, 2.4, 0.01):
        for b in np.arange(-6, 6.01, 0.05):
            tq = s * tw[: len(sw)] + b
            m = (tq >= 0) & (tq <= dt)
            if m.sum() < 0.6 * len(sw):
                continue
            c = float(np.corrcoef(sw[m], np.interp(tq[m], t3, st))[0, 1])
            if c > best[0]:
                best = (c, s, b)
    return best


if __name__ == "__main__":
    for en, cn in TASKS.items():
        w_ts, w_v, w_fps, w_dur = motion_curve(R / f"{cn}.mp4")
        t_ts, t_v, t_fps, t_dur = motion_curve(R / f"{cn}第三视角.mp4")
        tw, vw = to_grid(w_ts, w_v, w_dur)
        tt, vt = to_grid(t_ts, t_v, t_dur)
        c, s, b = search(tw, vw, tt, vt, w_dur, t_dur)
        # 对比：只按首尾拉伸（上一版）的相关性
        s0 = t_dur / w_dur
        sw = zscore(smooth(vw, GRID // 5)); st = zscore(smooth(vt, GRID // 5))
        t3 = np.arange(len(st)) / GRID
        tq = s0 * tw[: len(sw)]
        m = tq <= t_dur
        c0 = float(np.corrcoef(sw[m], np.interp(tq[m], t3, st))[0, 1])
        print(f"{en:7s} wrist {w_dur:5.1f}s@{w_fps:.0f}fps  third {t_dur:5.1f}s@{t_fps:.0f}fps | "
              f"old stretch s={s0:.2f} corr={c0:.2f} | best s={s:.2f} b={b:+.2f}s corr={c:.2f}", flush=True)
