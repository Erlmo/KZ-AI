"""从接力搜索路线上的状态出发（make_chain_starts.py 的 .npy），看模型能不能往前走 --gain%。按开局进度分组统计。
用法：KZ_MAP=x python chain_spot_eval.py model.pt starts.npy --lo 14 --hi 19 [--gain 2] [--noise 0.5]"""
import argparse, numpy as np, torch
from eval_spots import load
from kzsim import Params, Sim
from mapenv import Course
ap = argparse.ArgumentParser(); ap.add_argument("ck"); ap.add_argument("starts"); ap.add_argument("--lo", type=float); ap.add_argument("--hi", type=float)
ap.add_argument("--gain", type=float, default=2.0); ap.add_argument("--noise", type=float, default=0.5); ap.add_argument("--reps", type=int, default=8)
a = ap.parse_args()
torch.set_num_threads(4)
c = Course(); L = c.length; rs = np.asarray(c.route)[:, 3]
S = np.load(a.starts)
sp = rs[S[:, 10].astype(int)] / L * 100
S = S[(sp >= a.lo) & (sp < a.hi)]; sp = sp[(sp >= a.lo) & (sp < a.hi)]
ag = load(a.ck)[0]
n = len(S) * a.reps
sim = Sim(n, Params(episode_frames=10 ** 7, auto_reset=0)); sim.load_map(c.md); sim.set_route(c.route, S); sim.set_offroute(c.route_min_z, 30, 40.0)
obs = np.stack([sim.map_reset_one(i, i % len(S)).copy() for i in range(n)])
p0 = sim.map_progress_all().copy(); goal = p0 + a.gain / 100 * L
alive = np.ones(n, bool); ok = np.zeros(n, bool); far = p0.copy()
std = ag.log_std.exp().detach().numpy() * a.noise; rng = np.random.default_rng(0)
for t in range(1500):
    with torch.no_grad():
        mu = ag.actor(ag.norm(torch.as_tensor(obs))).numpy()
    obs, _, d = sim.map_step(np.clip(mu + rng.standard_normal(mu.shape).astype(np.float32) * std, -1, 1)); obs = obs.copy()
    pr = sim.map_progress_all(); far = np.where(alive, np.maximum(far, pr), far)
    ok |= alive & (pr >= goal); alive &= ~d.astype(bool) & ~ok
    if not alive.any(): break
b = np.repeat(sp[None], a.reps, 0).ravel() if False else np.tile(sp, a.reps)
for lo in np.arange(a.lo, a.hi, 0.5):
    m = (b >= lo) & (b < lo + 0.5)
    if m.any():
        print(f"开局 {lo:.1f}–{lo + 0.5:.1f}%：{m.sum()} 次，往前 {a.gain}% 成功 {ok[m].mean() * 100:.0f}%，最远中位 {np.median(far[m]) / L * 100:.2f}%")
