"""剪掉"读档 / 掉下去被传回"的失败片段（适用于带存档点的录像）：
每次瞬移，如果落点在之前已保留的轨迹上到过（R 以内），就把从那次到过之后到瞬移前的帧全删掉，
相当于"那次之后的尝试都失败了"，接上瞬移之后继续。落点没到过的瞬移（正常过关传送）保留。
"""
import numpy as np


def keep_frames(org, k0, k1, jump=40.0, R=96.0):
    keep = list(range(k0 + 1))
    k = k0 + 1
    while k <= k1:
        if np.linalg.norm(org[k] - org[k - 1]) > jump:
            e = k
            while e + 1 <= k1 and np.linalg.norm(org[e + 1] - org[e]) > jump:
                e += 1
            K = np.array(keep[k0:], np.int64)
            d = np.linalg.norm(org[K] - org[e], axis=1)
            exact = np.flatnonzero(d < 2.0)              # 读档：落点就是存档时站的位置
            if len(exact):
                del keep[k0 + int(exact[-1]):]
            elif len(d) and d.min() < R:                # 掉下去被传回这一关起点：删到离起点最近的那一帧
                del keep[k0 + int(d.argmin()):]
            keep.append(e)
            k = e + 1
        else:
            keep.append(k)
            k += 1
    keep.extend(range(k1 + 1, len(org)))
    return np.array(keep)


def teleports(org, k0, k1, jump=40.0):
    ev, k = [], k0 + 1
    while k <= k1:
        if np.linalg.norm(org[k] - org[k - 1]) > jump:
            e = k
            while e + 1 <= k1 and np.linalg.norm(org[e + 1] - org[e]) > jump:
                e += 1
            ev.append((k, e))
            k = e + 1
        else:
            k += 1
    return ev


def keep_frames_last(org, k0, k1, R=96.0):
    """12-16 用户：有存读档的录像，每一处只要"最后一次读档跳过去"的那段。
    从终点往回倒推：当前这段从某次瞬移的落点开始 → 在瞬移之前的所有帧里（包括已经判成失败的）找玩家上次站在落点的那一帧
    （读档 = 存档时站的位置，2 单位内；掉下去被传回 = 96 单位内最近）→ 那一帧就是上一段的终点，继续往回推。
    落点以前没到过 = 正常过关传送，接在传送前一帧。
    旧的 keep_frames 往前推、只在"已保留"的帧里找存档点：先读远处存档又读回近处时，存档点已被剪掉，
    接缝变成瞬移、还把走到存档点的那段剪掉了（mojito 剪多了约 5900 帧，留下 9 处多余瞬移）。"""
    ev = teleports(org, k0, k1)
    segs, end, i = [], k1, len(ev) - 1
    while True:
        s = ev[i][1] if i >= 0 else k0
        segs.append((s, end))
        if i < 0:
            break
        k, e = ev[i]
        C = np.arange(k0, k)
        d = np.linalg.norm(org[C] - org[e], axis=1)
        ex = np.flatnonzero(d < 2.0)
        if len(ex):
            S = int(C[ex[-1]])
        elif len(d) and d.min() < R:
            S = int(C[d.argmin()])
        else:
            S = k - 1
        i = max([q for q, (kk, ee) in enumerate(ev) if ee <= S], default=-1)
        end = S
    keep = list(range(k0))
    for s, e in reversed(segs):
        keep.extend(range(s, e + 1))
    keep.extend(range(k1 + 1, len(org)))
    return np.array(keep)


def drop_idle(org, idx, keep_n=20, eps=0.1):
    """读档后玩家常常站着不动想下一跳：连续不动的帧只留前 keep_n 帧。"""
    out, still = [], 0
    for j, k in enumerate(idx):
        if j and np.linalg.norm(org[k] - org[idx[j - 1]]) < eps:
            still += 1
            if still > keep_n:
                continue
        else:
            still = 0
        out.append(k)
    return np.array(out)


def cut(D, k0, k1, last=False, **kw):
    idx = drop_idle(D["org"], (keep_frames_last if last else keep_frames)(D["org"], k0, k1, **kw))
    out = {key: (v[idx] if isinstance(v, np.ndarray) and len(v) == len(D["org"]) else v) for key, v in D.items()}
    out["n"] = len(idx)
    return out
