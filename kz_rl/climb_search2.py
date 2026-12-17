"""攀岩跳搜索 第 2 版（12-14）：搜 climb_expert.ClimbJump 的参数（打法只看当前状态，模型能学、能边跑边纠正）。
交叉熵法，同一组参数从 --reps 个不同起点试，分数取平均。输出最好参数 + 成功轨迹（obs/act，老师示范）。

用法：KZ_MAP=cd_666 python climb_search2.py --win 9.40-9.87 --out runs/climb/c6_0940e.npz [--starts runs/x.npy] [--init ...]
"""
import argparse
import os
import time

import numpy as np

from kzsim import Params, Sim, STATE_FIELDS
from mapenv import Course
from climb_expert import PDEF, NAMES, PLO, PHI, P_INIT, P_SD, IX, jump_from_demo

ap = argparse.ArgumentParser()
ap.add_argument("--win", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--starts", default="")
ap.add_argument("--start-win", default="")
ap.add_argument("--pop", type=int, default=512)
ap.add_argument("--reps", type=int, default=4)
ap.add_argument("--iters", type=int, default=30)
ap.add_argument("--max-frames", type=int, default=700)
ap.add_argument("--land-r", type=float, default=40.0)
ap.add_argument("--land-dz", type=float, default=8.0)
ap.add_argument("--demos", type=int, default=512)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--init", default="")
ap.add_argument("--debug", default="")
ap.add_argument("--stamina", type=float, default=-1, help="体力门槛：站地 fuser2 大于它就等着不起跑（-1 不管）")
ap.add_argument("--run-dir", type=float, default=None, help="助跑朝向（度）改成这个（录像起跑前先挪了一下，自动读出的朝向不对时用）")
ap.add_argument("--land", default="", help="x,y,z 改落点（录像在这里点地再跳是失误，就落在这儿站稳；12-14 用户指出）")
a = ap.parse_args()
rng = np.random.default_rng(a.seed)
SF = {k: i for i, k in enumerate(STATE_FIELDS)}
LP = float(os.environ.get("KZ_YAW_LP", "0") or 0)

c = Course(); L = c.length
lo, hi = (float(v) for v in a.win.split("-"))
JP, info = jump_from_demo(c, lo, hi, a.land_r, a.land_dz)
if a.land:
    from climb_expert import ClimbJump
    PLn = np.array([float(v) for v in a.land.split(",")])
    W_ = np.asarray(info["WP"]).reshape(-1, 3)
    k_ = int(np.argmin(np.linalg.norm(W_[:, :2] - PLn[None, :2], axis=1))) if len(W_) else 0
    info["WP"] = W_[:k_]; info["RB"] = np.zeros((0, 4))
    JP = ClimbJump(JP.P0, JP.ur, PLn, a.land_r, a.land_dz, info["WP"], None)
    print(f"落点改成 {PLn}（录像路线截到第 {k_} 点，不点地再跳）", flush=True)
if a.run_dir is not None:
    from climb_expert import ClimbJump
    _u = np.array([np.cos(np.radians(a.run_dir)), np.sin(np.radians(a.run_dir))])
    JP = ClimbJump(JP.P0, _u, JP.PL, a.land_r, a.land_dz, info["WP"], info["RB"])
    print(f"助跑朝向改成 {a.run_dir}°", flush=True)
if a.stamina >= 0:
    JP.stamina = a.stamina; print(f"起跑前等体力恢复到 fuser2 ≤ {a.stamina}", flush=True)
print(f"攀岩跳 {a.win}%：停住点 {info['p_s']:.2f}% {JP.P0.round(0)} → 落点 {info['p_l']:.2f}% {JP.PL.round(0)}，"
      f"助跑朝向 {JP.Yrun:.0f}°，录像跑 {info['run']:.0f} 单位起跳，用时 {info['demo_time']:.2f}s", flush=True)

S0 = np.load(a.starts).astype(np.float32) if a.starts else np.asarray(c.starts, np.float32)
rs = np.asarray(c.route)[:, 3]
ps = rs[np.clip(S0[:, 10].astype(int), 0, len(rs) - 1)] / L * 100
w0, w1 = (float(v) for v in a.start_win.split("-")) if a.start_win else (info["p_s"] - 0.15, info["p_s"] + 0.02)
rows = np.flatnonzero((ps >= w0) & (ps <= w1))
# 只从站在地上的状态起：窗口前段常是上一跳还在空中（老师不管上一跳的落地/蹲，会撞台边掉下去，整跳 0%）
g_ = rows[S0[rows, 7] > 0]
if len(g_) >= 4:
    rows = g_
if len(rows) == 0:
    raise SystemExit(f"没有进度在 {w0:.2f}–{w1:.2f}% 的起点状态")
print(f"起点状态 {len(rows)} 个（{w0:.2f}–{w1:.2f}%）", flush=True)

GPU = os.environ.get("KZ_SEARCH_GPU", "1") not in ("", "0")
N = a.pop * a.reps
prm = Params(episode_frames=10 ** 7, auto_reset=0)
prm.stall_frames = 10 ** 7
if GPU:
    from kzsim_gpu import GpuSim
    W = GpuSim(N, prm)
else:
    W = Sim(N, prm)
W.load_map(c.md); W.set_route(c.route, S0); W.set_offroute(c.route_min_z, 30, 40.0)


def np_(x):
    return x.cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)


def rollout(X, srow, record=False, dbg=False):
    n = len(X)
    if GPU:
        o = np_(W.map_reset_some(np.arange(n), np.asarray(srow, np.int32)))
    else:
        o = np.stack([np.asarray(W.map_reset_one(i, int(srow[i]))) for i in range(n)])
    st = np_(W.states()).astype(np.float64)
    yaw_prev = np.degrees(st[:, SF["yaw"]]); turn_prev = np.zeros(n)
    ok = np.zeros(n, bool); dead = np.zeros(n, bool); land_t = np.full(n, -1)
    hold = np.zeros(n, int); best_d = np.full(n, 1e9)
    O, A = [], []
    mem = {}
    for t in range(a.max_frames):
        act, done = JP.act(X, st, turn_prev, LP, SF, mem)
        if dbg and t % 6 == 0:
            s = st[0]
            print(f"  t{t:3d} 位置{s[:3].round(0)} 速{np.hypot(s[3], s[4]):4.0f} vz{s[5]:5.0f} 地{int(s[SF['onground']])} "
                  f"W{act[0, 1]:+.0f} S{act[0, 2]:+.0f} 跳{act[0, 3]:+.0f} 蹲{act[0, 4]:+.0f} 朝{np.degrees(s[SF['yaw']]) % 360:4.0f}")
        if record:
            O.append(o); A.append(act)
        o, _, d = W.map_step(act)
        o = np_(o); d = np_(d).astype(bool)
        st = np_(W.states()).astype(np.float64)
        yaw_n = np.degrees(st[:, SF["yaw"]]); turn_prev = (yaw_n - yaw_prev + 180) % 360 - 180; yaw_prev = yaw_n
        dead |= d & ~ok
        p = st[:, :3]
        dist = np.linalg.norm(p[:, :2] - JP.PL[None, :2], axis=1) + 3 * np.abs(p[:, 2] - JP.PL[2])
        best_d = np.minimum(best_d, np.where(dead, best_d, dist))
        on = st[:, SF["onground"]] > 0
        hold = np.where(JP.on_target(p, on) & ~dead, hold + 1, 0)
        hit = (hold >= 3) & ~ok
        ok |= hit; land_t[hit] = t
        if (ok | dead).all():
            break
    score = np.where(ok, 1000.0 - land_t * 0.2, -best_d) - dead * 50
    if record:
        return score, ok, land_t, np.stack(O, 1), np.stack(A, 1)
    return score, ok, land_t


mu = np.clip(info["init"], PLO, PHI); sd = P_SD.copy()   # 默认照录像读出来的打法起步
print("照录像的初始打法：" + "，".join(f"{k}={v:.2f}" for k, v in zip(NAMES, mu)), flush=True)
if a.init:
    _m = np.array([float(v) for v in a.init.split(",")]); sd = sd * 0.5
    mu = mu.copy(); mu[:min(len(_m), len(mu))] = _m[:len(mu)]   # 旧参数少几维：后面几维用照录像的默认值
if a.debug:
    x = np.array([float(v) for v in a.debug.split(",")])
    sc, ok, lt = rollout(np.repeat(x[None], N, 0), np.full(N, rows[len(rows) // 2]), dbg=True)
    print("成功", ok[0], "全体成功率", ok.mean()); raise SystemExit

t0 = time.time(); best_score, best_x = -1e9, mu.copy()
for it in range(a.iters):
    X = np.clip(mu[None] + sd[None] * rng.standard_normal((a.pop, len(PDEF))), PLO, PHI)
    X[0] = best_x
    sc, ok, lt = rollout(np.repeat(X, a.reps, 0), rng.choice(rows, N))
    sc = sc.reshape(a.pop, a.reps); okr = ok.reshape(a.pop, a.reps).mean(1); ms = sc.mean(1)
    el = np.argsort(-ms)[:max(8, a.pop // 10)]
    if ms[el[0]] > best_score:
        best_score, best_x = ms[el[0]], X[el[0]].copy()
    mu = 0.7 * X[el].mean(0) + 0.3 * mu
    sd = np.maximum(0.7 * X[el].std(0) + 0.3 * sd, (PHI - PLO) * 0.01)
    print(f"[{time.time() - t0:5.0f}s] 第 {it + 1} 轮：最好组 成功 {okr[el[0]] * 100:3.0f}%，全体 {ok.mean() * 100:4.1f}%，"
          f"精英 {okr[el].mean() * 100:4.1f}%，最好分 {ms[el[0]]:7.1f}", flush=True)
    if okr[el].mean() >= 0.98 and it >= 5:
        break

# 最好的单组可能只是在它那几个起点上运气好；精英平均 mu 更稳。两个都在全部起点上测，取成功率高的
cand = {"单组最好": best_x, "精英平均": np.clip(mu, PLO, PHI)}
rates = {}
for k_, x_ in cand.items():
    _, okk, _ = rollout(np.repeat(x_[None], N, 0), np.resize(rows, N))
    rates[k_] = okk.mean()
pick = max(rates, key=rates.get)
best_x = cand[pick]
print("全部起点上：" + "，".join(f"{k} {v * 100:.1f}%" for k, v in rates.items()) + f" → 用{pick}", flush=True)
print("最好参数：" + "，".join(f"{k}={v:.2f}" for k, v in zip(NAMES, best_x)), flush=True)
print("  --init=" + ",".join(f"{v:.2f}" for v in best_x), flush=True)
# 评估 + 录示范：最好参数从所有起点各跑一次
sr = np.resize(rows, N)
sc, ok, lt, O, A = rollout(np.repeat(best_x[None], N, 0), sr, record=True)
nr = min(len(rows), N)
print(f"最好参数从 {nr} 个起点（各一次）：成功 {ok[:nr].mean() * 100:.1f}%", flush=True)
keep = np.flatnonzero(ok)[:a.demos * 4]
Oo = np.concatenate([O[i, :lt[i] + 1] for i in keep]) if len(keep) else np.zeros((0, O.shape[2]), np.float32)
Aa = np.concatenate([A[i, :lt[i] + 1] for i in keep]) if len(keep) else np.zeros((0, 6), np.float32)
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
np.savez_compressed(a.out, obs=Oo, act=Aa, best=best_x, names=np.array(NAMES), ok_rate=ok[:nr].mean(),
                    P0=JP.P0, ur=JP.ur, PL=JP.PL, land_r=a.land_r, land_dz=a.land_dz, win=np.array([lo, hi]), p_s=info["p_s"], p_l=info["p_l"], WP=info["WP"], RB=info["RB"], stamina=a.stamina)
print(f"存 {len(keep)} 条成功轨迹 {len(Aa)} 帧 → {a.out}", flush=True)
