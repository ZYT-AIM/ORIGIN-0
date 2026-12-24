"""按 t_third = S * t_wrist + B 取成对的帧，拼成对照图，肉眼检查是否对齐。
用法：python tools/sync_check.py bottle 1.37 -2.9 [输出前缀]"""
import sys
from pathlib import Path

import cv2
import numpy as np

import sync_analysis as S

task, s, b = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
out = Path(sys.argv[4]) if len(sys.argv) > 4 else Path(__file__).resolve().parent
cn = S.TASKS[task]


def frame_at(path, t):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0, t) * 1000)
    ok, fr = cap.read()
    cap.release()
    return fr if ok else np.zeros((360, 640, 3), np.uint8)


w_path, t_path = S.R / f"{cn}.mp4", S.R / f"{cn}第三视角.mp4"
_, _, _, w_dur = S.motion_curve(w_path)
_, _, _, t_dur = S.motion_curve(t_path)
rows = []
n = 6
# 只取第三人称有对应画面的腕部时间段
lo = max(0.0, -b / s)
hi = min(w_dur - 0.2, (t_dur - b) / s - 0.1)
for i in range(n):
    tw = lo + (hi - lo) * i / (n - 1)
    tt = s * tw + b
    a = cv2.resize(frame_at(w_path, tw), (420, 340))
    c = cv2.resize(frame_at(t_path, tt), (600, 340))
    row = np.hstack([a, c])
    cv2.putText(row, f"wrist {tw:5.1f}s  ->  third {tt:5.1f}s", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    rows.append(row)
sheet = np.vstack(rows)
p = out / f"sync_{task}.png"
cv2.imwrite(str(p), sheet)
print(p, "wrist range", round(lo, 1), round(hi, 1), "of", round(w_dur, 1))
