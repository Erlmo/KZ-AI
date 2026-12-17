"""给已有检查点补录快照（存进 viewer/snaps，3D 回放下拉框里能选）。

每个检查点录两局：
  确定性        不加随机性，和直播评估一样
  N 次里最好    带少量随机性跑 N 次，取跑完且最快的一局（都没跑完就取最远的）
用法：python export_snaps.py runs/focus5/last.pt runs/focus6b/last.pt [--runs 20] [--noise 0.5]
"""
import argparse
import os

import numpy as np
import torch

from eval_spots import load
from kzsim import END_REASONS, STATE_FIELDS, Params, Sim
from mapenv import Course, run_from_start
from snaps import add_snapshot

F = {n: i for i, n in enumerate(STATE_FIELDS)}


def run_batch(course, agent, n, noise, seed, max_seconds=300):  # dyd_bhop 全程要 3 分钟多，120 秒会超时
    """n 局同时从起点跑（带噪声），全部记录轨迹（格式同 run_from_start）。"""
    sim = Sim(n, Params(episode_frames=max_seconds * 100, auto_reset=0))
    sim.load_map(course.md)
    sim.set_route(course.route, course.starts)
    obs = np.stack([sim.map_reset_one(i, 0).copy() for i in range(n)])
    std = agent.log_std.exp().detach().numpy() * noise
    rng = np.random.default_rng(seed)
    alive = np.ones(n, bool)
    trajs = [[] for _ in range(n)]
    res = [None] * n
    pitch = np.zeros(n)
    frames = 0
    while alive.any():
        with torch.no_grad():
            x = agent.norm(torch.as_tensor(obs))
            mu = agent.actor(x).numpy()
            pitch = agent.pitch_deg(x).numpy()  # 俯视头本身平滑，不再后期滤波
        obs, _, d = sim.map_step(np.clip(mu + rng.standard_normal(mu.shape).astype(np.float32) * std, -1, 1))
        obs = obs.copy()
        frames += 1
        S = sim.states()
        for i in np.flatnonzero(alive):
            st = S[i]
            row = [round(float(st[F[k]]), 4 if k == "yaw" else 2)
                   for k in ("x", "y", "z", "vx", "vy", "vz", "yaw", "onground", "keys")]
            dp = sim.door_pos(i)
            row.append([[int(k), round(float(dp[k]), 1)] for k in np.flatnonzero(dp > 0)])
            row += [round(float(st[F["view_ofs"]]), 2), int(st[F["usehull"]]), round(float(pitch[i]), 1)]
            trajs[i].append(row)
            if d[i]:
                alive[i] = False
                best = float(sim.ep_info[i][1])
                res[i] = {"progress": best, "frac": best / course.length, "seconds": frames / 100,
                          "reason": END_REASONS.get(int(sim.ep_info[i][2]), "?")}
    sim.close()
    return res, trajs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--noise", type=float, default=0.5)
    args = ap.parse_args()
    torch.set_num_threads(4)
    course = Course()
    for path in args.ckpts:
        agent, ck = load(path)
        run = os.path.basename(os.path.dirname(os.path.abspath(path)))
        tag = os.path.splitext(os.path.basename(path))[0]
        steps_m = ck.get("steps", 0) / 1e6
        res, traj = run_from_start(course, agent.act_deterministic, record=True, pitch_fn=agent.pitch_from_obs)
        add_snapshot(run, f"{tag}-确定性", steps_m, res, traj, note="不加随机性")
        print(f"{run}/{tag}（{steps_m:.0f}M）确定性：{res['reason']} {res['frac'] * 100:.1f}% {res['seconds']:.2f}s")
        rs, trs = run_batch(course, agent, args.runs, args.noise, seed=0)
        fin = [i for i, r in enumerate(rs) if r["reason"] == "到终点"]
        k = min(fin, key=lambda i: rs[i]["seconds"]) if fin else max(range(len(rs)), key=lambda i: rs[i]["progress"])
        add_snapshot(run, f"{tag}-最好", steps_m, rs[k], trs[k],
                     note=f"带随机性跑 {args.runs} 次里最好的一局（{len(fin)} 次跑完）")
        print(f"  带随机性 {args.runs} 次：跑完 {len(fin)} 次，选出的一局 {rs[k]['reason']} "
              f"{rs[k]['frac'] * 100:.1f}% {rs[k]['seconds']:.2f}s")


if __name__ == "__main__":
    main()
