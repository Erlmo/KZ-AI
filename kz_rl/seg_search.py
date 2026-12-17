"""难点搜索：在模拟器里从难点前的开局点出发，以"照录像跟着跑"（track.py）为底子加扰动，
分块束搜索出能稳稳过去的操作序列，把成功轨迹的 (观测, 动作) 存成老师示范（ppo.py --teacher-bc 能直接用）。

用法：KZ_MAP=xxx python seg_search.py --lo 2.9 --hi 4.8 --out runs/search/moj_4.npz
  --lo/--hi：开局范围起点 / 要到达的进度（%）
"""
import argparse
import os
import time

import numpy as np

from kzsim import Params, Sim, STATE_FIELDS
from mapenv import Course
from track import Tracker

ap = argparse.ArgumentParser()
ap.add_argument("--lo", type=float, required=True)
ap.add_argument("--hi", type=float, required=True)
ap.add_argument("--n-starts", type=int, default=6, help="在 lo 前后取几个开局点")
ap.add_argument("--spread", type=float, default=0.4, help="开局点分布在 [lo-spread, lo] 内（%%）")
ap.add_argument("--pop", type=int, default=1024)
ap.add_argument("--beam", type=int, default=32)
ap.add_argument("--chunk", type=int, default=40)
ap.add_argument("--look", type=int, default=120, help="评分时每块之后再照录像多跑几帧")
ap.add_argument("--iters", type=int, default=3, help="每块搜几轮")
ap.add_argument("--keep", type=int, default=24, help="每个开局点存几条成功轨迹")
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--policy", default="", help="用这个模型（确定性）当底子，代替照录像跟踪")
a = ap.parse_args()
YI = STATE_FIELDS.index("yaw")
rng = np.random.default_rng(a.seed)

c = Course()
tr = Tracker(c)
AG = None
if a.policy:
    import torch
    from eval_spots import load
    from eval_combo import combo_actions
    torch.set_num_threads(int(os.environ.get("KZ_TORCH_THREADS", "8")))
    AG = load(a.policy)[0]
pct = np.asarray(c.start_s) / c.length * 100
hi_s = a.hi / 100 * c.length
cand = np.flatnonzero((pct >= a.lo - a.spread) & (pct <= a.lo))
if not len(cand):
    raise SystemExit("范围内没有开局点")
sis = cand[np.linspace(0, len(cand) - 1, min(a.n_starts, len(cand))).astype(int)]
P = a.pop
sim = Sim(P, Params(episode_frames=10 ** 6, auto_reset=0))
sim.load_map(c.md)
sim.set_route(c.route, c.starts)
sim.set_offroute(c.route_min_z, 30, 40.0)


def rollout(si, pert, T, record=False):
    """所有候选从开局 si 跑 T 帧：动作 = 跟踪控制器(录像第 k0+t 帧) + pert[:, t]。
    返回 (最远进度, 是否活着, 到达 hi 的帧(没到 = -1), [观测, 动作])。"""
    n = pert.shape[0]
    for i in range(n):
        sim.map_reset_one(i, int(si))
    obs = sim.mobs.copy()
    k0 = c.start_frames[si]
    yaw0 = sim.states()[:, YI].copy()
    prev_yaw, prev_turn = yaw0, np.zeros(P)
    alive = np.ones(P, bool)
    alive[n:] = False
    best = np.zeros(P)
    reach = np.full(P, -1)
    O, A = ([], []) if record else (None, None)
    for t in range(T):
        st = sim.states()
        if AG is not None:
            base = combo_actions([AG], [], obs, np.zeros(P), c.length).astype(np.float32)
        else:
            base = tr.action(np.full(P, k0 + 1 + t), st[:, YI], prev_turn)
        act = base
        if t < pert.shape[1]:
            act = base.copy()
            act[:n] += pert[:, t]
        act = np.clip(act, -1, 1)
        if record:
            O.append(obs[:n].copy())
            A.append(act[:n].copy())
        obs, _, d = sim.map_step(act)
        obs = obs.copy()
        st = sim.states()
        prev_turn = np.degrees((st[:, YI] - prev_yaw + np.pi) % (2 * np.pi) - np.pi)
        prev_yaw = st[:, YI].copy()
        pr = sim.map_progress_all()
        best = np.where(alive, np.maximum(best, pr), best)
        newly = alive & (pr >= hi_s) & (reach < 0)
        reach[newly] = t
        alive &= ~d.astype(bool)
        if not alive[:n].any() and t > 0:
            break
    out = (best[:n], alive[:n] | (reach[:n] >= 0), reach[:n])
    return out + ((np.stack(O, 1), np.stack(A, 1)) if record else ())


def perturb(n, T, scale):
    """n 条扰动 (n, T, 6)：转角平滑随机游走；按键偶尔在一小段里翻转。"""
    p = np.zeros((n, T, 6), np.float32)
    if AG is not None:  # 模型底子：转角加平滑噪声（不累积，模型自己会纠正）
        w = np.ones(8) / 8
        z = rng.normal(0, 0.15 * scale, (n, T + 7))
        yaw = np.stack([np.convolve(r, w, "valid") for r in z])
    else:
        yaw = np.cumsum(rng.normal(0, 0.03 * scale, (n, T)), axis=1)
    p[:, :, 0] = yaw
    for ch, prob in ((1, 0.02), (2, 0.02), (3, 0.05), (4, 0.03)):
        for i in np.flatnonzero(rng.random(n) < prob * scale * T / 10):
            t0 = rng.integers(0, T)
            L = rng.integers(1, 6)
            p[i, t0:t0 + L, ch] = rng.choice([-2.0, 2.0])
    return p


t_start = time.time()
allO, allA, report = [], [], []
for si in sis:
    k0 = c.start_frames[si]
    # 录像从这里到 hi 用了多少帧
    T = int(np.searchsorted(c.demo_s, hi_s) + c.k0 - k0) + 30
    base = np.zeros((1, T, 6), np.float32)
    b, ok, rc = rollout(si, base, T)
    msg = f"开局 {pct[si]:.2f}%（录像第 {k0} 帧）：纯照录像 → {'过了' if rc[0] >= 0 else f'到 {b[0] / c.length * 100:.2f}%'}"
    beam = base.repeat(a.beam, 0)
    for c0 in range(0, T, a.chunk):
        c1 = min(T, c0 + a.chunk)
        for it in range(a.iters):
            par = beam[rng.integers(0, len(beam), P)]
            par = par.copy()
            noise = perturb(P, c1 - c0, 1.0 + it)
            noise[:len(beam)] = 0  # 保留原束
            par[:, c0:c1] += noise
            horizon = min(T, c1 + a.look)
            b, ok, rc = rollout(si, par, horizon)
            score = b + np.where(rc >= 0, 1e5 - rc * 10, 0)  # 到达 hi：越早越好
            top = np.argsort(-score)[:a.beam]
            beam = par[top]
            if rc[top[0]] >= 0 and c1 >= T:
                break
    # 最后整段验证，收集成功的轨迹
    full = np.concatenate([beam, beam[rng.integers(0, len(beam), P - len(beam))] + perturb(P - len(beam), T, 0.3)])
    b, ok, rc, O, A = rollout(si, full, T, record=True)
    succ = np.flatnonzero(rc >= 0)
    msg += f"；搜索后 {len(succ)}/{P} 条能过"
    if len(succ):
        pick = succ[np.argsort(rc[succ])][:a.keep]
        msg += f"，最快 {rc[pick[0]] / 100:.2f}s（录像 {(T - 30) / 100:.2f}s）"
        for i in pick:
            L = rc[i] + 1
            allO.append(O[i, :L])
            allA.append(A[i, :L])
    print(msg + f"  [{time.time() - t_start:.0f}s]", flush=True)
    report.append(len(succ))
sim.close()
if allO:
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez_compressed(a.out, obs=np.concatenate(allO), act=np.concatenate(allA))
    print(f"存了 {len(allO)} 条成功轨迹，{sum(len(x) for x in allO)} 帧 → {a.out}")
else:
    print("没有找到能过的操作")
