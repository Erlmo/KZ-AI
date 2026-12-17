"""组合策略评估：按路线进度切换两个模型（专项模型只负责某一段），从起点跑 N 次。
用来估计"专项特训 + 主线"合起来的潜力，也是之后蒸馏成一个网络的老师。
用法：python eval_combo.py 主模型.pt 专项模型.pt 起% 止% [N=100] [噪声倍数=0.5]
"""
import sys

import numpy as np
import torch

from eval_spots import load
from kzsim import END_REASONS, Params, Sim
from mapenv import Course


def combo_actions(agents, ranges, obs, prog, length):
    """prog：每个环境当前进度；ranges：[(lo%, hi%)]，第 i+1 个模型负责第 i 段，其余用第 0 个。"""
    with torch.no_grad():
        x = torch.as_tensor(obs)
        mus = [a.actor(a.norm(x)).numpy() for a in agents]
    mu = mus[0].copy()
    for k, (lo, hi) in enumerate(ranges):
        m = (prog >= lo / 100 * length) & (prog < hi / 100 * length)
        mu[m] = mus[k + 1][m]
    return mu


def main():
    torch.set_num_threads(4)
    c = Course()
    a0, ck0 = load(sys.argv[1])
    a1, _ = load(sys.argv[2])
    lo, hi = float(sys.argv[3]), float(sys.argv[4])
    n = int(sys.argv[5]) if len(sys.argv) > 5 else 100
    noise = float(sys.argv[6]) if len(sys.argv) > 6 else 0.5
    sim = Sim(n, Params(episode_frames=12000, auto_reset=0))
    sim.load_map(c.md)
    sim.set_route(c.route, c.starts)
    obs = np.stack([sim.map_reset_one(i, 0).copy() for i in range(n)])
    std0 = a0.log_std.exp().detach().numpy() * noise
    rng = np.random.default_rng(0)
    alive, res, frames = np.ones(n, bool), [None] * n, 0
    while alive.any():
        prog = np.array([sim.map_progress(i) for i in range(n)])
        mu = combo_actions([a0, a1], [(lo, hi)], obs, prog, c.length)
        obs, _, d = sim.map_step(np.clip(mu + rng.standard_normal(mu.shape).astype(np.float32) * std0, -1, 1))
        obs = obs.copy()
        frames += 1
        for i in np.flatnonzero(d & alive):
            alive[i] = False
            res[i] = (float(sim.ep_info[i, 1]) / c.length * 100, int(sim.ep_info[i, 2]), frames / 100)
    fin = [r for r in res if r[1] == 4]
    print(f"组合（{lo}–{hi}% 用专项模型），从起点 {n} 次（噪声 ×{noise}）：完赛 {len(fin)} 次"
          + (f"，最快 {min(r[2] for r in fin):.2f}s 平均 {np.mean([r[2] for r in fin]):.2f}s" if fin else ""))
    from collections import Counter
    fails = Counter((int(r[0] // 5) * 5, END_REASONS[r[1]]) for r in res if r[1] != 4)
    print("  失败位置：" + "，".join(f"{k[0]}–{k[0] + 5}% {k[1]} {v}" for k, v in sorted(fails.items())))


if __name__ == "__main__":
    main()
