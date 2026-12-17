"""去掉录像失误段：接力搜索结果（模仿示范 npz）和搜索开局（npy）里，进度落在 --skip 区间（%）的帧/状态都删掉。
用法：KZ_MAP=x python clean_chain.py runs/search/a.npz runs/search/a_starts.npy --skip 9.3-9.8,36.2-36.7 --out runs/search/a_clean"""
import argparse
import numpy as np
from kzsim import Params, Sim
from mapenv import Course
ap = argparse.ArgumentParser(); ap.add_argument("npz"); ap.add_argument("starts"); ap.add_argument("--skip", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--zero-fuser2", action="store_true")
a = ap.parse_args()
c = Course(); L = c.length; rs = np.asarray(c.route)[:, 3]
skip = [tuple(float(v) for v in r.split("-")) for r in a.skip.split(",")]
bad = lambda p: np.any([(p >= lo) & (p < hi) for lo, hi in skip], axis=0)
Z = np.load(a.npz); A = Z["act"]
sim = Sim(1, Params(episode_frames=10 ** 7, auto_reset=0)); sim.load_map(c.md); sim.set_route(c.route, c.starts); sim.set_offroute(c.route_min_z, 30, 40.0)
prog = np.full(len(A), -1.0); off = 0
for si, n in zip(Z["seg_si"], Z["seg_len"]):
    sim.map_reset_one(0, int(si))
    if a.zero_fuser2:
        sim.set_state(0, fuser2=0.0)
    for t in range(int(n)):
        prog[off + t] = sim.map_progress() / L * 100   # 这一帧动作执行前的进度（对应 obs[t]）
        _, _, d = sim.map_step(A[off + t][None])
        if d[0]:
            break
    off += int(n)
keep = ~bad(prog)
out = {k: Z[k][keep] if len(Z[k]) == len(A) else Z[k] for k in Z.files if k not in ("seg_si", "seg_len")}
np.savez(a.out + ".npz", **out)
S = np.load(a.starts); sp = rs[S[:, 10].astype(int)] / L * 100
np.save(a.out + "_starts.npy", S[~bad(sp)])
print(f"示范：{len(A)} → {keep.sum()} 帧；开局：{len(S)} → {(~bad(sp)).sum()} 个；去掉 {a.skip}")
