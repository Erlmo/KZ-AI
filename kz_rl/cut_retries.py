"""把录像里"掉下去被传送回来重来"的片段剪掉，只留最后成功的那一遍（路线要一次性跑完，不能有存档）。

按传送事件切段：每次传送落到某个传送目的地（info_teleport_destination）。
  - 这个目的地之前传到过 → 从上次传到那一刻起到这次传送前都是失败的尝试，整段删掉。
    两次传送落地的状态一样（同一点、速度清零），接缝是无缝的。
  - 之前没传到过，但之前走路经过了那个点 → 删到经过时离它最近的那一帧（只发生在每一关第一次掉下去时）。
  - 都没有 → 正常过关传送，保留。
"""
import numpy as np


def teleport_events(org, k0, k1, dests, jump=50.0, snap=48.0):
    ev, k = [], k0 + 1
    while k <= k1:
        if np.linalg.norm(org[k] - org[k - 1]) > jump:
            e = k
            while e + 1 <= k1 and np.linalg.norm(org[e + 1] - org[e]) > jump:
                e += 1  # 录像里传送有时会插值成连续几帧大位移，算一次
            d = np.linalg.norm(dests - org[e], axis=1)
            j = int(d.argmin())
            if d[j] >= snap:  # 插值成很多小步的传送：往后最多 30 帧找真正落到目的地的那一帧
                best = (d[j], e, j)
                for e2 in range(e + 1, min(k1, e + 30) + 1):
                    d2 = np.linalg.norm(dests - org[e2], axis=1)
                    if d2.min() < best[0]:
                        best = (d2.min(), e2, int(d2.argmin()))
                if best[0] < snap:
                    _, e, j = best
                    d = np.linalg.norm(dests - org[e], axis=1)
            ev.append((k, e, j if d[j] < snap else -1))
            k = e + 1
        else:
            k += 1
    return ev


def keep_frames(org, k0, k1, dests, keep_ks=(), near=0.0):
    keep = list(range(k0 + 1))
    arrived = {}           # 目的地编号 → 在 keep 里的位置
    prev = k0 + 1
    for k, e, j in teleport_events(org, k0, k1, dests):
        keep.extend(range(prev, k))        # 传送前的这段
        fell = org[k - 1][2] < dests[j][2] - 10 if j >= 0 else False  # 从比落点低的地方被传走 = 掉下去了
        if any(abs(k - q) <= 3 for q in keep_ks):  # 登记过的正常传送（例如 synergy 出生处按钮后的传送门，入口比落点低）
            fell, j = False, -1
        if j >= 0 and not fell and near > 0 and j not in arrived:
            # 12-17 hfr_unshape：传送触发区比落点高（掉进上方的传送），fell 判不出来；落点离这一关已经走过的地方很近 = 回到存档点重来
            base = max([k0 + 1] + [p for p in arrived.values()])
            K = np.array(keep[base:])
            if len(K) and np.linalg.norm(org[K] - dests[j], axis=1).min() < near:
                fell = True
        if j >= 0 and j in arrived:
            del keep[arrived[j]:]
        elif j >= 0 and fell:
            # 这一关第一次掉：删到这一关里离目的地最近的那一帧（上一次传送落地之后）
            base = max([k0 + 1] + [p for p in arrived.values()])
            K = np.array(keep[base:])
            if len(K):
                del keep[base + int(np.linalg.norm(org[K] - dests[j], axis=1).argmin()):]
        # 失败段删掉后，记录的位置可能已经越界，清理一下
        arrived = {a: p for a, p in arrived.items() if p < len(keep)}
        if j >= 0:
            arrived[j] = len(keep)
        keep.append(e)
        prev = e + 1
    keep.extend(range(prev, len(org)))
    return np.array(keep)


def smooth_joins(D, idx, gap=20.0, back=300, fwd=300):
    """12-17 hfr_unshape：每关第一次掉下去剪到"经过落点最近的一帧"，再接最后一次成功从落点静止起步，接缝位置差可达 65。
    改成：接缝前（第一遍走到这关的路上，落点附近）和接缝后（最后一次成功的前 3 秒）里找位置 + 0.1×速度最接近的一对帧接上。
    接缝后只用最后一次成功的那一遍，失败的尝试一帧都不留。"""
    o, v = D["org"], D["vel"]; idx = list(idx); i = 1
    while i < len(idx):
        a, b = idx[i - 1], idx[i]
        if b != a + 1 and np.linalg.norm(o[b] - o[a]) > gap:
            A = np.arange(max(0, i - back), i); B = np.arange(i, min(len(idx), i + fwd))
            A = A[np.linalg.norm(o[[idx[q] for q in A]] - o[b], axis=1) < 200]
            if len(A):
                oa, va = o[[idx[q] for q in A]], v[[idx[q] for q in A]]; ob, vb = o[[idx[q] for q in B]], v[[idx[q] for q in B]]
                c = np.linalg.norm(oa[:, None] - ob[None], axis=2) + 0.1 * np.linalg.norm(va[:, None] - vb[None], axis=2)
                x, y = np.unravel_index(int(c.argmin()), c.shape)
                print(f"  接缝 {a}->{b}（差 {np.linalg.norm(o[b] - o[a]):.1f}）改成 {idx[A[x]]}->{idx[B[y]]}（差 {np.linalg.norm(oa[x] - ob[y]):.1f}，速度差 {np.linalg.norm(va[x] - vb[y]):.0f}）")
                idx = idx[:A[x] + 1] + idx[B[y]:]; i = A[x] + 1
        i += 1
    return np.array(idx)


def cut_retries(D, k0, k1, dests, keep_ks=(), near=0.0):
    idx = keep_frames(D["org"], k0, k1, np.asarray(dests, np.float64), keep_ks, near)
    if near > 0:
        idx = smooth_joins(D, idx)
    out = {key: (v[idx] if isinstance(v, np.ndarray) and len(v) == len(D["org"]) else v) for key, v in D.items()}
    out["n"] = len(idx)
    return out


def teleport_dests(md):
    """地图里所有传送目的地坐标（玩家原点：目的地实体坐标 + 36）。"""
    return np.array([[*t[6:8], t[8] + 36] for t in md.tele], np.float64) if len(md.tele) else np.zeros((0, 3))


def seam_keep_frames(D, k0, k1, dests, min_skip=20, max_search=2500):
    """每次传送都当失误：在"失误前那一遍"和"重来那一遍"里找状态最接近的一对帧接起来（运动中无缝接上）。
    cut_retries 默认把第一遍剪到经过落点那一帧、再接重来时从静止起步，接缝处速度从 ~250 掉到 0；
    这里用 位置 + 0.1×速度差 + 0.3×视角差 最小的一对帧，一般位置差 < 5、速度差 < 30。
    返回保留的帧号和接缝列表 [(a, b, dpos, dvel, dyaw)]。"""
    o, v, y = D["org"], D["vel"], D["yaw"]
    ev = teleport_events(o, k0, k1, np.asarray(dests, np.float64))
    keep, seams = list(range(k0 + 1)), []
    seg0 = k0 + 1                       # 当前这一遍从哪一帧开始（只在这一遍里找接缝前半）
    for n, (k, e, j) in enumerate(ev):
        nxt = ev[n + 1][0] if n + 1 < len(ev) else k1
        A = np.arange(seg0, k - 1)
        A = A[np.linalg.norm(o[A + 1] - o[A], axis=1) < 50]
        B = np.arange(e + min_skip, min(e + max_search, nxt))
        best = None
        for bb in B:
            dp = np.linalg.norm(o[A] - o[bb], axis=1)
            dv = np.linalg.norm(v[A] - v[bb], axis=1)
            dy = np.abs((y[A] - y[bb] + 180) % 360 - 180)
            c = dp + 0.1 * dv + 0.3 * dy
            i = int(c.argmin())
            if best is None or c[i] < best[0]:
                best = (c[i], int(A[i]), int(bb), dp[i], dv[i], dy[i])
        _, a, b, dp, dv, dy = best
        keep.extend(range(seg0, a + 1))
        seams.append((a, b, float(dp), float(dv), float(dy)))
        seg0 = b
    keep.extend(range(seg0, len(o)))
    return np.array(keep), seams


def cut_retries_seam(D, k0, k1, dests):
    idx, seams = seam_keep_frames(D, k0, k1, dests)
    out = {key: (v[idx] if isinstance(v, np.ndarray) and len(v) == len(D["org"]) else v) for key, v in D.items()}
    out["n"] = len(idx)
    out["seams"] = seams
    return out
