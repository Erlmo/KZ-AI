"""分段取长：两位高手的录像对齐到同一条路线，按路段比较谁更快，每段只模仿更快的那位。

为什么不直接两份一起模仿：两人在同一处的走法不同时，平均误差会把两种动作平均成一个四不像的动作。
参考路线仍用主录像（世界记录）的；另一份录像的帧投影到这条路线上算进度，观测按主路线算。
两份录像的状态都当训练开局，具体怎么跑由强化学习决定。
"""
import numpy as np

from mapenv import Course


def project_s(course, pos, j0=0):
    """一段轨迹（逐帧位置）在 course 路线上的进度（只向前走的局部最近点投影）。
    j0：轨迹开始时所在的路线点序号（轨迹不是从起点开始时要给，否则局部搜索找不到）。"""
    R = course.route[:, :3]
    out, j = np.empty(len(pos), np.float32), int(j0)
    for i, p in enumerate(pos):
        lo, hi = max(0, j - 10), min(len(R), j + 60)
        j = lo + int(np.argmin(np.linalg.norm(R[lo:hi] - p, axis=1)))
        out[i] = course.route[j, 3]
    return np.maximum.accumulate(out)


def segment_durations(s, length, step):
    """进度序列（每帧 0.01 秒）→ 每段（step%）用时。"""
    marks = np.arange(step, 100 + 1e-6, step) / 100 * length
    t = np.array([np.argmax(s >= m - 1e-3) / 100 if (s >= m - 1e-3).any() else np.nan for m in marks])
    t[-1] = len(s) / 100 if np.isnan(t[-1]) else t[-1]  # 最后一段到录像结束
    return np.diff(np.concatenate([[0.0], t]))


def seam_bounds(course, s1, s2, D1, k01, D2, k02, target=5.0, fine=0.25, max_dpos=32.0, max_dv=40.0):
    """选切换点：只在两人状态接近（同一进度处位置差 < max_dpos、水平速度差 < max_dv）的地方切，
    让每一段都是一套完整的动作（固定每 5% 切，可能把一套连跳从中间切断，前后学两个人，接不上）。
    返回路段边界（进度，单位：游戏单位），段长尽量接近 target%。"""
    marks = np.arange(fine, 100, fine) / 100 * course.length
    good = []
    for m in marks:
        i1, i2 = int(np.argmax(s1 >= m)), int(np.argmax(s2 >= m))
        if s1[i1] < m or s2[i2] < m:
            continue
        p1, p2 = D1["org"][k01 + i1], D2["org"][k02 + i2]
        v1, v2 = np.hypot(*D1["vel"][k01 + i1][:2]), np.hypot(*D2["vel"][k02 + i2][:2])
        if np.linalg.norm(p1 - p2) < max_dpos and abs(v1 - v2) < max_dv:
            good.append(m)
    good = np.array(good)
    L, step = course.length, target / 100 * course.length
    bounds, cur = [0.0], 0.0
    while True:
        cand = good[(good > cur + 0.6 * step) & (good < L - 0.6 * step)]
        if not len(cand):
            break
        cur = float(cand[np.argmin(np.abs(cand - (cur + step)))])
        bounds.append(cur)
    bounds.append(L + 1.0)
    return np.array(bounds)


def durations_between(s, bounds):
    t = []
    for b in bounds[1:-1]:
        t.append(np.argmax(s >= b) / 100 if (s >= b).any() else np.nan)
    t = np.array([0.0] + t + [len(s) / 100])
    return np.diff(t)


def best_of(course, other_path, step=5.0):
    """返回 dict：bounds（路段边界）、winner[i] = 0（主录像快）/ 1（另一份快），以及另一份录像的投影进度、开局。"""
    other = Course(demo_path=other_path)
    pos2 = other.D["org"][other.k0:other.k1 + 1]
    s2 = project_s(course, pos2)
    pos1 = course.D["org"][course.k0:course.k1 + 1]
    s1 = project_s(course, pos1)
    bounds = seam_bounds(course, s1, s2, course.D, course.k0, other.D, other.k0, target=step)
    d1 = durations_between(s1, bounds)
    d2 = durations_between(s2, bounds)
    winner = (d2 < d1).astype(int)
    # 另一份录像的开局：路线序号换成在主路线上的
    st2 = other.starts.copy()
    fr = np.array(other.start_frames) - other.k0
    st2[:, 10] = np.clip(s2[fr] // 8.0, 0, len(course.route) - 2)
    keep = np.linalg.norm(st2[:, :3] - course.route[st2[:, 10].astype(int), :3], axis=1) < 150
    return {"other": other, "s2": s2, "winner": winner, "d1": d1, "d2": d2, "step": step, "bounds": bounds,
            "starts2": st2[keep], "start_s2": s2[fr][keep]}


def segment_of(s, bounds):
    """进度 → 路段序号（bounds 来自 best_of）。"""
    return np.clip(np.searchsorted(bounds, s, side="right") - 1, 0, len(bounds) - 2)
