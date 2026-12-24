"""假设腕部视频相对第三人称有一个固定的加速倍数 s（录制/保存帧率不一致造成），每个任务只有各自的偏移 b。
对 s 做一维扫描，看三个任务的总相关性是否在某个 s 处明显最高。"""
import numpy as np
import sync_analysis as S

data = {}
for en, cn in S.TASKS.items():
    w_ts, w_v, _, w_dur = S.motion_curve(S.R / f"{cn}.mp4")
    t_ts, t_v, _, t_dur = S.motion_curve(S.R / f"{cn}第三视角.mp4")
    tw, vw = S.to_grid(w_ts, w_v, w_dur)
    tt, vt = S.to_grid(t_ts, t_v, t_dur)
    data[en] = (S.zscore(S.smooth(vw, S.GRID // 5)), S.zscore(S.smooth(vt, S.GRID // 5)), w_dur, t_dur)


def best_b(sw, st, w_dur, t_dur, s):
    tw = np.arange(len(sw)) / S.GRID
    t3 = np.arange(len(st)) / S.GRID
    best = (-2, 0)
    for b in np.arange(-8, 8.01, 0.05):
        tq = s * tw + b
        m = (tq >= 0) & (tq <= t_dur)
        if m.sum() < 0.55 * len(sw):
            continue
        c = float(np.corrcoef(sw[m], np.interp(tq[m], t3, st))[0, 1])
        best = max(best, (c, b))
    return best


rows = []
for s in np.arange(0.8, 2.01, 0.02):
    res = {en: best_b(*d[:2], d[2], d[3], s) for en, d in data.items()}
    rows.append((np.mean([r[0] for r in res.values()]), s, res))
rows.sort(key=lambda r: -r[0])
print("top shared speed factors (mean corr):")
for mean_c, s, res in rows[:6]:
    print(f"  s={s:.2f} mean={mean_c:.2f} | " + " | ".join(f"{en} c={c:.2f} b={b:+.2f}" for en, (c, b) in res.items()))
