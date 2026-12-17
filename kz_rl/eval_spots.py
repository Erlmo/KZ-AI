"""难点测试：对一个检查点，在几个难点各跑多次（动作带少量随机性），统计成功率。

比单次确定性评估可靠：单次评估里一点小差别就会让结果在"0.7 秒掉坑"和"跑过一半"之间跳。
用法：python eval_spots.py runs/ppo1/last.pt [--runs 20] [--noise 0.5]
"""
import argparse
import math

import numpy as np
import torch

from kzsim import ACT_DIM, MAP_OBS_DIM, Params, Sim
from mapenv import Course
from ppo import Agent

# 难点定义（按路线进度百分比，和用哪份录像做路线无关）：开局进度范围、成功进度、最多跑几秒
# 成功 = 进度到了，而且高度 ≥ 高手在那里的高度 - 40（防止在坑底往前蹭也算进度）
SPOTS = {
    "起点起步": {"from": (0.0, 0.0), "pass": 2.9, "seconds": 5},
    "攀爬第一步（蹲跳）": {"from": (52.8, 53.9), "pass": 54.6, "seconds": 6},
    "整段攀爬（53%→66%）": {"from": (52.8, 53.9), "pass": 66.4, "seconds": 25},
    "卡住的那一级（57%→59.7%）": {"from": (56.9, 58.4), "pass": 59.7, "seconds": 8},
}


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    agent = Agent(MAP_OBS_DIM, ACT_DIM, ck.get("args", {}).get("hidden", 256))
    agent.load_compat(ck["agent"])
    agent.eval()
    return agent, ck


def make_policy(agent, noise, rng):
    std = agent.log_std.exp().detach().numpy() * noise

    def pol(obs):
        with torch.no_grad():
            mu = agent.actor(agent.norm(torch.as_tensor(obs, dtype=torch.float32))).numpy()
        return np.clip(mu + rng.standard_normal(mu.shape).astype(np.float32) * std, -1, 1)
    return pol


def run(course, pol, start_index, seconds, s_check=None):
    """跑一局，返回 (最远进度, 结束原因, 到达 s_check 进度之后的最高高度)。"""
    sim = Sim(1, Params(episode_frames=seconds * 100, auto_reset=0))
    sim.load_map(course.md)
    sim.set_route(course.route, course.starts)
    obs = sim.map_reset_one(0, start_index).copy()
    zmax = -1e9
    while True:
        obs, _, done = sim.map_step(pol(obs[None]))
        obs = obs[0].copy()
        if s_check is not None and sim.map_progress(0) >= s_check and not sim.teleported(0):
            zmax = max(zmax, sim.state()["z"])
        if done[0]:
            info = sim.ep_info[0]
            sim.close()
            return float(info[1]), int(info[2]), zmax


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--noise", type=float, default=0.5, help="动作噪声，相对训练时探索噪声的倍数")
    args = ap.parse_args()
    torch.set_num_threads(2)
    course = Course()
    agent, ck = load(args.ckpt)
    rng = np.random.default_rng(0)
    print(f"检查点 {args.ckpt}（{ck.get('steps', 0) / 1e6:.0f}M 步），每项 {args.runs} 次，噪声 ×{args.noise}")
    for name, sp in SPOTS.items():
        lo, hi = (v / 100 * course.length for v in sp["from"])
        cand = np.flatnonzero((course.start_s >= lo) & (course.start_s <= hi)) if hi > lo else np.array([0])
        target = sp["pass"] / 100 * course.length
        kp = int(np.searchsorted(course.demo_s, target))
        z_need = course.D["org"][course.k0 + kp][2] - 40
        ok = 0
        for r in range(args.runs):
            i = int(cand[r % len(cand)])
            prog, _, zmax = run(course, make_policy(agent, args.noise, rng), i, sp["seconds"], s_check=target)
            ok += prog >= target and zmax >= z_need
        print(f"  {name}：{ok}/{args.runs} 成功（{ok / args.runs * 100:.0f}%）")
    progs, fins = [], 0
    for r in range(args.runs):
        prog, reason, _ = run(course, make_policy(agent, args.noise, rng), 0, 120)
        progs.append(prog / course.length * 100)
        fins += reason == 4
    progs = np.array(progs)
    print(f"  全图（从起点）：平均跑到 {progs.mean():.1f}%，中位 {np.median(progs):.1f}%，最远 {progs.max():.1f}%，"
          f"跑过一半 {np.mean(progs > 50) * 100:.0f}%，到终点 {fins} 次")


if __name__ == "__main__":
    main()
