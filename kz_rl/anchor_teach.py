"""把一个已经达标的模型自己的动作当老师（锚）：从起点跑 N 局（带噪声走、标签用无噪声动作），记下 obs→动作，
避开 --skip 路段（那里要学新走法）。输出 npz(obs, act)，喂给 --teacher-bc，防止新一轮训练把别处忘掉。"""
import argparse, numpy as np, torch
from eval_spots import load
from kzsim import Sim, Params
from mapenv import Course
ap = argparse.ArgumentParser()
ap.add_argument("policy"); ap.add_argument("out")
ap.add_argument("--n", type=int, default=32); ap.add_argument("--noise", type=float, default=0.5)
ap.add_argument("--every", type=int, default=3); ap.add_argument("--skip", default="31.5-33.8")
a = ap.parse_args()
ag = load(a.policy)[0]; c = Course(); L = c.length
skip = [tuple(float(v) for v in r.split("-")) for r in a.skip.split(",") if r]
sig = (ag.log_std.exp() * a.noise).detach().cpu().numpy()
s = Sim(a.n, Params(episode_frames=30000, auto_reset=0)); s.load_map(c.md); s.set_route(c.route, c.starts)
obs = np.stack([s.map_reset_one(i, 0).copy() for i in range(a.n)])
alive = np.ones(a.n, bool); O, A = [], []; t = 0; fin = 0; rng = np.random.default_rng(0)
while alive.any() and t < 30000:
    m = ag.act_deterministic(obs)
    if t % a.every == 0:
        for i in np.flatnonzero(alive):
            p = s.map_progress(i) / L * 100
            if not any(lo <= p <= hi for lo, hi in skip): O.append(obs[i].copy()); A.append(m[i].copy())
    act = np.clip(m + rng.normal(size=m.shape) * sig, -1, 1).astype(np.float32)
    obs, _, d = s.map_step(act); obs = obs.copy(); t += 1
    for i in np.flatnonzero(alive & d.astype(bool)):
        alive[i] = False; fin += int(s.ep_info[i][1] / L > 0.999)
np.savez_compressed(a.out, obs=np.asarray(O, np.float32), act=np.asarray(A, np.float32))
print(f"锚老师 {a.policy}：{a.n} 局（噪声 ×{a.noise}），完赛 {fin}，避开 {a.skip}%，记下 {len(O)} 帧 → {a.out}")
