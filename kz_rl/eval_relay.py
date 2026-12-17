"""多段接力评估：主模型 + 若干"专项模型:起%:止%"，从起点跑 N 次全图。
用法：python eval_relay.py 主模型.pt runs/climbB/last.pt:53.44:60.74 runs/boardA/last.pt:78.7:87.5 [--n 100] [--noise 0.5]
"""
import argparse
import os
from collections import Counter

import numpy as np
import torch

from eval_combo import combo_actions
from eval_spots import load
from kzsim import END_REASONS, Params, Sim
from mapenv import Course

ap = argparse.ArgumentParser()
ap.add_argument("main")
ap.add_argument("relays", nargs="*")
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--noise", type=float, default=0.5)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--bin", type=float, default=5.0, help="失败位置统计的格子宽度（%%）")
a = ap.parse_args()
torch.set_num_threads(4)
c = Course()
agents = [load(a.main)[0]]
ranges = []
for r in sorted(a.relays, key=lambda r: float(r.rsplit(":", 2)[1])):  # 按起点排序：重叠处由起点靠后的专项接手（顺序不再取决于列表顺序）
    p, lo, hi = r.rsplit(":", 2)
    agents.append(load(p)[0])
    ranges.append((float(lo), float(hi)))
n = a.n
sim = Sim(n, Params(episode_frames=int((float(os.environ.get("KZ_EVAL_SECONDS", "0")) or max(120.0, (c.k1 - c.k0) / 100 * 1.6)) * 100), auto_reset=0))  # 长图：KZ_EVAL_SECONDS
sim.load_map(c.md)
sim.set_route(c.route, c.starts)
obs = np.stack([sim.map_reset_one(i, 0).copy() for i in range(n)])
std = agents[0].log_std.exp().detach().numpy() * a.noise
rng = np.random.default_rng(a.seed)
alive, res, frames = np.ones(n, bool), [None] * n, 0
while alive.any():
    prog = np.array([sim.map_progress(i) for i in range(n)])
    mu = combo_actions(agents, ranges, obs, prog, c.length)
    obs, _, d = sim.map_step(np.clip(mu + rng.standard_normal(mu.shape).astype(np.float32) * std, -1, 1))
    obs = obs.copy()
    frames += 1
    for i in np.flatnonzero(d & alive):
        alive[i] = False
        res[i] = (float(sim.ep_info[i, 1]) / c.length * 100, int(sim.ep_info[i, 2]), frames / 100)
fin = [r for r in res if r[1] == 4]
segs = "，".join(f"{lo}–{hi}%" for lo, hi in ranges)
print(f"接力（{segs} 用专项模型），从起点 {n} 次（噪声 ×{a.noise}）：完赛 {len(fin)} 次（{len(fin) / n * 100:.0f}%）"
      + (f"，最快 {min(r[2] for r in fin):.2f}s 平均 {np.mean([r[2] for r in fin]):.2f}s" if fin else ""))
inrel = lambda x: any(lo <= x < hi for lo, hi in ranges)  # 死在专项负责段内的，标"·专项"（map_auto 不拿主模型去练这些段）
fails = Counter((round(r[0] // a.bin * a.bin, 2), END_REASONS[r[1]] + ("·专项" if inrel(r[0]) else "")) for r in res if r[1] != 4)
print("  失败位置：" + "，".join(f"{k[0]}–{round(k[0] + a.bin, 2)}% {k[1]} {v}" for k, v in sorted(fails.items())))
