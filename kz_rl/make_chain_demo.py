"""接力搜索路线 → 录像格式（逐帧 org/vel/yaw/og/btn/fm/sm…），给 mapenv 的 splice_chain 把参考路线的一段换成模拟器里真能跑通的线。
（同 goldbhop 把攀岩段换成世界纪录线路：AI 观测里的"前方路线点"跟着哪条线，它就学哪条线。）
用法：KZ_MAP=x KZ_NO_CHAIN_SPLICE=1 python make_chain_demo.py runs/search/x_chain.npz --out runs/search/x_chain_demo.npz"""
import argparse, os
import numpy as np
os.environ["KZ_NO_CHAIN_SPLICE"] = "1"
from kzsim import Params, Sim
from mapenv import Course
from demo import IN_JUMP, IN_DUCK, IN_FORWARD, IN_BACK, IN_MOVELEFT, IN_MOVERIGHT

ap = argparse.ArgumentParser(); ap.add_argument("npz"); ap.add_argument("--out", required=True)
a = ap.parse_args()
c = Course(); Z = np.load(a.npz); A = Z["act"]
sis = [int(x) for x in Z["seg_si"]] if "seg_si" in Z else [0]
lens = [int(x) for x in Z["seg_len"]] if "seg_len" in Z else [len(A)]
if len(sis) > 1:
    print(f"注意：搜索路线有 {len(sis)} 段（重起过），只用第 1 段 {lens[0]} 帧")
sim = Sim(1, Params(episode_frames=10 ** 7, auto_reset=0)); sim.load_map(c.md); sim.set_route(c.route, c.starts); sim.set_offroute(c.route_min_z, 30, 40.0)
sim.map_reset_one(0, sis[0])
rec = {k: [] for k in ("org", "vel", "yaw", "og", "btn", "fm", "sm", "fuser2")}
for t in range(lens[0]):
    s = sim.state()
    act = A[t]
    rec["org"].append([s["x"], s["y"], s["z"]]); rec["vel"].append([s["vx"], s["vy"], s["vz"]])
    rec["yaw"].append(np.degrees(s["yaw"]) % 360); rec["og"].append(s["onground"] > 0.5); rec["fuser2"].append(s["fuser2"])
    fm = 250.0 * (act[1] > 0.33) - 250.0 * (act[1] < -0.33); sm = 250.0 * (act[2] > 0.33) - 250.0 * (act[2] < -0.33)
    btn = (IN_FORWARD if fm > 0 else 0) | (IN_BACK if fm < 0 else 0) | (IN_MOVERIGHT if sm > 0 else 0) | (IN_MOVELEFT if sm < 0 else 0) \
        | (IN_JUMP if act[3] > 0 else 0) | (IN_DUCK if act[4] > 0 else 0)
    rec["fm"].append(fm); rec["sm"].append(sm); rec["btn"].append(btn)
    _, _, d = sim.map_step(act[None])
    if d[0]:
        print(f"第 {t} 帧结束（{sim.map_progress() / c.length * 100:.2f}%）"); break
out = {k: np.asarray(v) for k, v in rec.items()}
np.savez_compressed(a.out, **out)
print(f"{len(out['org'])} 帧 → {a.out}")
