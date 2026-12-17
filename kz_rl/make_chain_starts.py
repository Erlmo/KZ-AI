"""接力搜索结果 → 训练开局点：把存下的动作逐段重放，每隔 --every 帧记一个状态（格式同 Course.starts），
存成 .npy 给 ppo.py --chain-starts。这些都是模拟器里真能走到的状态，AI 可以从整条路线的每一处直接开始练。
用法：KZ_MAP=x python make_chain_starts.py a.npz [b.npz ...] --out runs/search/x_starts.npy [--zero-fuser2]"""
import argparse
import numpy as np
from kzsim import Params, Sim
from mapenv import Course
ap = argparse.ArgumentParser(); ap.add_argument("npz", nargs="+"); ap.add_argument("--out", required=True)
ap.add_argument("--every", type=int, default=15); ap.add_argument("--zero-fuser2", action="store_true")
ap.add_argument("--start", type=float, default=0.0, help="没有分段信息的老文件：开局进度（%%）")
a = ap.parse_args()
c = Course(); L = c.length
rs = np.asarray(c.route)[:, 3]
pct = np.asarray(c.start_s) / L * 100
sim = Sim(1, Params(episode_frames=10 ** 7, auto_reset=0)); sim.load_map(c.md); sim.set_route(c.route, c.starts); sim.set_offroute(c.route_min_z, 30, 40.0)
rows = []
for f in a.npz:
    Z = np.load(f); A = Z["act"]
    sis = [int(x) for x in Z["seg_si"]] if "seg_si" in Z else [int(np.argmin(np.abs(pct - a.start)))]
    lens = [int(x) for x in Z["seg_len"]] if "seg_len" in Z else [len(A)]
    off = 0
    for si, n in zip(sis, lens):
        sim.map_reset_one(0, si)
        if a.zero_fuser2:
            sim.set_state(0, fuser2=0.0)
        got = 0
        for t in range(n):
            _, _, d = sim.map_step(A[off + t][None])
            if d[0]:
                break
            if t % a.every:
                continue
            s = sim.state()
            if s["induck"] or int(s["ducking"]) != int(s["usehull"]):
                continue
            p = sim.map_progress()
            idx = int(np.clip(np.searchsorted(rs, p, side="right") - 1, 0, len(rs) - 2))
            rows.append([s["x"], s["y"], s["z"], s["vx"], s["vy"], s["vz"], s["yaw"], s["onground"], s["fuser2"],
                         s["oldjump"], idx, float(s["usehull"])])
            got += 1
        print(f"{f}：开局 {pct[si]:.2f}% 的一段 {n} 帧 → {got} 个状态（到 {sim.map_progress() / L * 100:.2f}%）")
        off += n
np.save(a.out, np.array(rows, np.float32))
print(f"共 {len(rows)} 个开局 → {a.out}")
