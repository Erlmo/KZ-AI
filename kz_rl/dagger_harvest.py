"""失败处纠正（搜索当老师的 DAgger）第 1 步：让模型自己跑，收集它真正会挂的地方。
1. 从接力搜索路线上每个开局状态各跑 --reps 次（带 --noise 噪声），往前 --gain% 算成功；按 0.5% 分段统计成功率，
   输出按失败率加权复制的开局（<prefix>_weighted.npy，弱点多放）；
2. 从起点跑 --from-start 次（第 1 次无噪声），统计能跑多远；
3. 两种跑法里每次挂掉（掉坑/卡住）前 --back 秒的状态 → <prefix>_fail.npy（训练开局）；
   按 0.25% 分组挑失败最多的 --max-fix 处 → <prefix>_fix.npy（给 chain_search.py --from-states 逐个搜纠正）。
用法：KZ_MAP=x python dagger_harvest.py model.pt chain_starts.npy --prefix runs/fix/r1"""
import argparse
import os

import numpy as np
import torch

from eval_spots import load
from kzsim import Params, Sim, STATE_FIELDS
from mapenv import Course

ap = argparse.ArgumentParser()
ap.add_argument("ck"); ap.add_argument("starts")
ap.add_argument("--prefix", required=True)
ap.add_argument("--reps", type=int, default=4)
ap.add_argument("--gain", type=float, default=3.0)
ap.add_argument("--noise", type=float, default=0.3)
ap.add_argument("--from-start", type=int, default=128)
ap.add_argument("--start-frames", type=int, default=40000)
ap.add_argument("--back", type=float, default=1.0)
ap.add_argument("--max-fix", type=int, default=30)
ap.add_argument("--zero-fuser2", action="store_true")
a = ap.parse_args()
torch.set_num_threads(int(os.environ.get("KZ_TORCH_THREADS", "8")))
os.makedirs(os.path.dirname(a.prefix) or ".", exist_ok=True)

c = Course(); L = c.length; rs = np.asarray(c.route)[:, 3]
F = {k: i for i, k in enumerate(STATE_FIELDS)}
ag = load(a.ck)[0]
std = ag.log_std.exp().detach().numpy() * a.noise
rng = np.random.default_rng(0)
EVERY = 10
NB = max(2, int(round(a.back * 100 / EVERY)) + 1)


def to_rows(st, sim=None):
    """sim 状态 (n, STATE_DIM) → 开局行（格式同 Course.starts）；蹲起过程中的状态标 nan 不用。"""
    pr_idx = st[:, -1]   # 占位，下面替换
    rows = np.stack([st[:, F["x"]], st[:, F["y"]], st[:, F["z"]], st[:, F["vx"]], st[:, F["vy"]], st[:, F["vz"]],
                     st[:, F["yaw"]], st[:, F["onground"]], st[:, F["fuser2"]], st[:, F["oldjump"]],
                     pr_idx, st[:, F["usehull"]]], 1).astype(np.float32)
    bad = (st[:, F["induck"]] != 0) | (st[:, F["ducking"]].astype(int) != st[:, F["usehull"]].astype(int))
    if sim is not None and hasattr(sim, "door_rows"):   # 带门状态（28 列）：方块环里开局/搜纠正时门和真跑过来一样
        sim._xy_cache = st[:, [F["x"], F["y"]]]
        rows = np.concatenate([rows, np.stack([sim.door_rows(i) for i in range(len(st))])], 1)
        del sim._xy_cache
    rows[bad] = np.nan
    return rows


def run(sim, n, idx0, max_t, goal=None, noisy=None):
    """跑到全挂（或到 goal）。返回 (最远进度, 是否成功, 失败前状态列表[(row, 失败处进度)])。"""
    obs = np.stack([sim.map_reset_one(i, int(idx0[i])).copy() for i in range(n)])
    if a.zero_fuser2:
        for i in range(n):
            sim.set_state(i, fuser2=0.0)
    hist = np.full((NB, n, 44), np.nan, np.float32); h = 0
    alive = np.ones(n, bool); ok = np.zeros(n, bool)
    far = sim.map_progress_all().copy()
    fails = []
    nz = np.ones(n, bool) if noisy is None else noisy
    for t in range(max_t):
        if t % EVERY == 0:
            r = to_rows(sim.states(), sim)
            r[:, 10] = np.clip(np.searchsorted(rs, sim.map_progress_all(), side="right") - 1, 0, len(rs) - 2)
            hist[h % NB] = r; h += 1
        with torch.no_grad():
            mu = ag.actor(ag.norm(torch.as_tensor(obs))).numpy()
        act = mu + rng.standard_normal(mu.shape).astype(np.float32) * std * nz[:, None]
        obs, _, d = sim.map_step(np.clip(act, -1, 1)); obs = obs.copy()
        pr = sim.map_progress_all()
        far = np.where(alive, np.maximum(far, pr), far)
        if goal is not None:
            ok |= alive & (pr >= goal)
        d = d.astype(bool) & alive
        if d.any():
            reason = sim.ep_info[:, 2]
            ok |= d & (reason == 4)
            for i in np.flatnonzero(d & ((reason == 2) | (reason == 3))):
                # 挂掉前约 back 秒的状态（最老的那个有效记录）
                for k in range(h - NB + 1, h):
                    if k < 0:
                        continue
                    row = hist[k % NB, i]
                    if not np.isnan(row).any():
                        fails.append((row.copy(), float(far[i])))
                        break
        alive &= ~d & ~ok
        if not alive.any():
            break
    return far, ok, fails


# 1. 路线各处
S = np.load(a.starts).astype(np.float32)
sp = rs[S[:, 10].astype(int)] / L * 100
n = len(S) * a.reps
sim = Sim(n, Params(episode_frames=10 ** 7, auto_reset=0)); sim.load_map(c.md); sim.set_route(c.route, S)
sim.set_offroute(c.route_min_z, 30, 40.0)
idx = np.arange(n) % len(S)
sim_p = Sim(len(S), Params(episode_frames=10 ** 7, auto_reset=0)); sim_p.load_map(c.md); sim_p.set_route(c.route, S)
for i in range(len(S)):
    sim_p.map_reset_one(i, i)
p_start = sim_p.map_progress_all().copy()[idx]
far, ok, fails1 = run(sim, n, idx, 3000, goal=p_start + a.gain / 100 * L)
ok = ok | (far >= p_start + a.gain / 100 * L)
succ_bin = {}
print(f"== 路线各处（每个开局 {a.reps} 次，噪声 {a.noise}，往前 {a.gain}% 算成功）")
w = np.ones(len(S))
for lo in np.arange(0, 100, 0.5):
    m = (sp >= lo) & (sp < lo + 0.5)
    if not m.any():
        continue
    mm = np.tile(m, a.reps)
    s_ = ok[mm].mean()
    succ_bin[lo] = s_
    w[m] = 1 + 8 * (1 - s_) ** 1.5
for lo in np.arange(0, 100, 2.0):
    vals = [f"{succ_bin[b] * 100:3.0f}" for b in np.arange(lo, lo + 2, 0.5) if b in succ_bin]
    if vals:
        print(f"  {lo:5.1f}–{lo + 2:5.1f}%：" + " ".join(vals))
weak = sorted(succ_bin.items(), key=lambda x: x[1])[:10]
print("  最弱：" + "，".join(f"{b:.1f}% {v * 100:.0f}%" for b, v in weak))
rep = np.round(w).astype(int)
Wt = np.repeat(S, rep, 0)
np.save(a.prefix + "_weighted.npy", Wt)
print(f"  加权开局 {len(S)} → {len(Wt)} 个 → {a.prefix}_weighted.npy")

# 2. 从起点
fails2 = []
if a.from_start > 0:
    si0 = int(np.argmin(np.asarray(c.start_s)))
    m = a.from_start
    simS = Sim(m, Params(episode_frames=10 ** 7, auto_reset=0)); simS.load_map(c.md); simS.set_route(c.route, c.starts)
    simS.set_offroute(c.route_min_z, 30, 40.0)
    noisy = np.ones(m, bool); noisy[0] = False
    farS, okS, fails2 = run(simS, m, np.full(m, si0), a.start_frames, noisy=noisy)
    q = farS / L * 100
    print(f"== 从起点 {m} 次：无噪声 {q[0]:.2f}%；带噪声 中位 {np.median(q[1:]):.2f}% "
          f"75% 分位 {np.percentile(q[1:], 75):.2f}% 最远 {q[1:].max():.2f}%，到终点 {okS[1:].mean() * 100:.0f}%")
    hist_b = np.histogram(q, bins=np.arange(0, 101, 5))[0]
    print("  挂在哪（每 5% 次数）：" + " ".join(f"{int(b)}" for b in hist_b))

# 3. 失败前状态
allf = fails1 + fails2 * 4   # 从起点跑出来的失败更要紧：权重 ×4
rows = np.array([r for r, _ in allf], np.float32) if allf else np.zeros((0, 44), np.float32)
np.save(a.prefix + "_fail.npy", rows)
print(f"== 失败前状态 {len(rows)} 个 → {a.prefix}_fail.npy")
if len(allf):
    fp = np.array([p for _, p in allf]) / L * 100
    grp = np.floor(fp / 0.25).astype(int)
    u, cnt = np.unique(grp, return_counts=True)
    order = u[np.argsort(-cnt)][:a.max_fix]
    pick = []
    for g in order:
        ii = np.flatnonzero(grp == g)
        pick.append(ii[rng.integers(len(ii))])
    fix = rows[pick]
    np.save(a.prefix + "_fix.npy", fix)
    print(f"  挑 {len(fix)} 处去搜纠正：" + " ".join(f"{g * 0.25:.2f}%×{c_}" for g, c_ in zip(order, cnt[np.argsort(-cnt)][:a.max_fix])))
