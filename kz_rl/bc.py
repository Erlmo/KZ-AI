"""模仿学习（行为克隆）：让 AI 先照着高手录像学一遍，再交给 PPO 继续练。

1. 把录像每一帧转成 (观测, 动作)：观测由模拟器在高手当时的状态下计算；动作由录像指令换算成
   [转角, 前后, 左右, 跳, 蹲]，和 AI 的动作格式完全一样。
2. 开环检查：把换算后的动作直接在模拟器里从起点回放，看能跑多远（检验换算是否正确）。
3. 训练 PPO 策略网络去拟合这些动作，保存成 PPO 能直接加载的模型。

用法：python bc.py --out runs/bc
"""
import argparse
import math
import os
import time

import numpy as np
import torch
from stable_baselines3 import PPO

from demo import IN_DUCK, IN_JUMP
from kzsim import Params, Sim
from mapenv import Course, KZMapVecEnv, run_from_start
from validate_demo import duck_state_from_view

MAX_YAW_DEG = 10.0


def demo_action(D, k):
    """第 k 帧录像指令 → AI 动作（转角是相对上一帧视角的变化）。"""
    dyaw = (D["yaw"][k] - D["yaw"][k - 1] + 180) % 360 - 180
    return np.array([np.clip(dyaw / MAX_YAW_DEG, -1, 1),
                     np.sign(D["fm"][k]), np.sign(D["sm"][k]),
                     1.0 if D["btn"][k] & IN_JUMP else -1.0,
                     1.0 if D["btn"][k] & IN_DUCK else -1.0,
                     1.0 if D["btn"][k] & 1 else -1.0], np.float32)  # 开枪（IN_ATTACK = 1）


def set_demo_state(sim, D, k, frame=0):
    o, v = D["org"][k], D["vel"][k]
    sim.set_state(x=o[0], y=o[1], z=o[2], vx=v[0], vy=v[1], vz=v[2], yaw=math.radians(D["yaw"][k]),
                  onground=1.0 if D["og"][k] else 0.0, oldjump=1.0 if D["btn"][k] & IN_JUMP else 0.0,
                  fuser2=float(D["fuser2"][k]), frame=float(frame),
                  **duck_state_from_view(D["vh"][k], D["btn"][k] & IN_DUCK))


def build_dataset(course, seed=0, demo=None):
    """录像每帧 → (观测, 动作)。demo=(D, k0, k1, demo_s) 时用另一份录像的动作，但观测按 course 的路线算
    （demo_s 是那份录像每帧在 course 路线上的进度）。"""
    D, k0, k1, demo_s = demo if demo is not None else (course.D, course.k0, course.k1, course.demo_s)
    rng = np.random.default_rng(seed)
    sim = Sim(1, Params(episode_frames=1000, auto_reset=0))
    sim.load_map(course.md)
    sim.set_route(course.route, course.starts)
    sim.map_reset_one(0, 0)
    obs, act = [], []
    for k in range(k0 + 1, k1 + 1):
        set_demo_state(sim, D, k - 1, frame=int(rng.integers(0, 900)))
        sim.reset_doors()
        idx = int(demo_s[k - 1 - k0] // 8.0)
        obs.append(sim.map_observe(0, idx))
        act.append(demo_action(D, k))
    sim.close()
    obs, act = np.array(obs), np.array(act)
    import kzsim as _kz
    if _kz.RESIDUAL is not None and len(_kz.RESIDUAL) > 2 and _kz.RESIDUAL[0] == len(course.route):
        # 按时间跟录像：底子就是录像本身，模仿目标 = 修正量 0（只保留开枪那一维）
        act = act.copy()
        act[:, :5] = 0.0
        return obs, act.astype(np.float32)
    if _kz.RESIDUAL is not None and _kz.RESIDUAL[0] == len(course.route) and demo is None:
        # 录像残差模式：模仿目标 = 录像动作 - 底子（底子按路线点取，和模拟器里一致）
        T = _kz.RESIDUAL[1]
        idx = np.clip((demo_s[:len(act)] // 8.0).astype(int), 0, len(T) - 1)
        tgt = act.copy()
        tgt[:, 0] = act[:, 0] - T[idx, 0]
        for c in (1, 2):
            tgt[:, c] = np.where(np.sign(act[:, c]) == np.sign(T[idx, c] / 0.66), 0.0, np.sign(act[:, c]) - T[idx, c] * 0.75)
        for c in (3, 4):
            tgt[:, c] = np.where((act[:, c] > 0) == (T[idx, c] > 0), 0.0, np.where(act[:, c] > 0, 0.8, -0.8))
        act = np.clip(tgt, -1, 1).astype(np.float32)
    return obs, act


def pitch_targets(course):
    """和 build_dataset 的观测一一对应的高手俯仰角（度，向下为正）。"""
    return course.D["pitch"][course.k0 + 1:course.k1 + 1].astype(np.float32)


def open_loop_check(course):
    """从第一个开局（录像中的某帧）开始，直接回放换算后的动作。"""
    D = course.D
    k_start = course.start_frames[0]
    k = [k_start]

    def policy(_obs):
        k[0] += 1
        return demo_action(D, min(k[0], course.k1))[None]

    return run_from_start(course, policy, max_seconds=int((course.k1 - k_start) / 100) + 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/bc")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--net", type=int, default=256)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)

    course = Course()
    print(course.summary())
    t = time.perf_counter()
    X, Y = build_dataset(course)
    print(f"数据集：{len(X)} 帧（{time.perf_counter() - t:.1f}s）；"
          f"按跳的帧 {np.mean(Y[:, 3] > 0) * 100:.1f}%，按蹲的帧 {np.mean(Y[:, 4] > 0) * 100:.1f}%，"
          f"转角被截断（>10°/帧）的帧 {np.mean(np.abs(Y[:, 0]) >= 1) * 100:.2f}%")

    res = open_loop_check(course)
    print(f"开环回放（不看观测，直接按录像动作）：{res['reason']}，跑到全程 {res['frac'] * 100:.1f}%，用时 {res['seconds']:.1f}s")

    # 和 train_map.py 一样的网络结构，这样 PPO 能直接接着训练
    env = KZMapVecEnv(course, 1)
    model = PPO("MlpPolicy", env, policy_kwargs=dict(net_arch=[args.net, args.net], log_std_init=-0.5), device="cpu")
    pol = model.policy
    opt = torch.optim.Adam([p for n, p in pol.named_parameters() if n != "log_std"], lr=1e-3)
    Xt, Yt = torch.tensor(X), torch.tensor(Y)
    w = torch.tensor([3.0, 1.0, 1.0, 2.0, 2.0])  # 转角、跳、蹲更重要
    n = len(Xt)
    perm = torch.randperm(n)
    val = perm[: n // 10]
    tr = perm[n // 10:]
    best, best_state = math.inf, None
    for ep in range(args.epochs):
        pol.train()
        idx = tr[torch.randperm(len(tr))]
        for b in range(0, len(idx), 512):
            j = idx[b:b + 512]
            mean = pol.get_distribution(Xt[j]).distribution.mean
            loss = ((mean - Yt[j]) ** 2 * w).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if ep % 20 == 0 or ep == args.epochs - 1:
            with torch.no_grad():
                pol.eval()
                m = pol.get_distribution(Xt[val]).distribution.mean
                vl = ((m - Yt[val]) ** 2 * w).mean().item()
                acc_j = ((m[:, 3] > 0) == (Yt[val][:, 3] > 0)).float().mean().item()
                acc_d = ((m[:, 4] > 0) == (Yt[val][:, 4] > 0)).float().mean().item()
                yaw_err = ((m[:, 0] - Yt[val][:, 0]).abs().mean() * MAX_YAW_DEG).item()
            print(f"第 {ep:3d} 轮：验证损失 {vl:.4f}，跳准确率 {acc_j * 100:.1f}%，蹲准确率 {acc_d * 100:.1f}%，"
                  f"转角平均误差 {yaw_err:.2f}°", flush=True)
            if vl < best:
                best = vl
                best_state = {k: v.clone() for k, v in pol.state_dict().items()}
    pol.load_state_dict(best_state)
    with torch.no_grad():
        pol.log_std.fill_(-1.0)  # 交给 PPO 时的探索噪声（约 ±0.37）
    model.save(os.path.join(args.out, "bc_model"))

    det = lambda o: model.predict(o, deterministic=True)[0]
    res = run_from_start(course, det)
    print(f"\n行为克隆 AI 从起点自己跑：{res['reason']}，跑到全程 {res['frac'] * 100:.1f}%，用时 {res['seconds']:.1f}s")
    print("模型保存在", os.path.join(args.out, "bc_model.zip"))


if __name__ == "__main__":
    main()
