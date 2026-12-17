"""游戏 vs 模拟器：同一状态下 AI 看到的 51 项观测逐项对比（数据同 compare_ingame.py）。
用法：python obs_compare.py cd_bhop [--from 帧] [--to 帧]"""
import argparse
import numpy as np
from compare_ingame import load, D, C, to_cmd, put
from kzsim import Sim, Params
from mapenv import Course, MAPS

NAMES = (["速度", "vz", "cos", "sin", "着地", "oldjump", "fuser2", "capmargin", "速度方向", "时间"]
         + [f"前瞻{q}_{c}" for q in range(4) for c in "fwz"] + [f"射线{r}" for r in range(8)]
         + [f"探针{d}_{l}" for d in range(5) for l in range(3)] + ["蹲", "induck", "oldduck", "站地时长", "门下沉", "门距离"])

ap = argparse.ArgumentParser(); ap.add_argument("map"); ap.add_argument("--from", dest="a", type=int, default=0)
ap.add_argument("--to", dest="b", type=int, default=10 ** 9); ap.add_argument("--run", type=int, default=0)
a = ap.parse_args()
dump, cmds = load(D, a.run)
m = MAPS[a.map]; c = Course(m["bsp"], m["demo"])
sim = Sim(1, Params()); sim.load_map(c.md); sim.set_route(c.route, c.starts); sim.map_reset_one(0, 0); sim.reset_doors(0)
n0 = len(C)
fr = [f for f in sorted(cmds) if f in dump and f + 1 in dump and a.a <= f <= a.b]
errs, rows = [], []
for f in fr:
    put(sim, dump[f]); fwd, side, btn = to_cmd(cmds[f][1]); sim.cmd(0, cmds[f][2], fwd, side, btn, 10)
    g = dump[f + 1]
    put(sim, g); sim.set_state(0, yaw=g[C["yaw"]])
    o = sim.map_observe(0, int(g[C["route_idx"]]))
    e = o - g[n0:n0 + 51]
    errs.append(np.abs(e)); rows.append((f + 1, o, g[n0:n0 + 51]))
E = np.array(errs)
print(f"{len(fr)} 帧。每项观测的差（平均 / 最大 / 差 > 0.05 的帧数）：")
for k in np.argsort(-E.mean(0))[:20]:
    print(f"  o[{k:2d}] {NAMES[k]:8s} 平均 {E[:, k].mean():.4f}  最大 {E[:, k].max():.3f}  {int((E[:, k] > 0.05).sum())} 帧")

if __name__ == "__main__" and True:
    import sys
    show = [int(x) for x in sys.argv[sys.argv.index("--show") + 1].split(",")] if "--show" in sys.argv else []
