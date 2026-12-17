"""手写的对照机器人：用解析公式做空中加速（类似 TAS 的 autostrafe）。

用来检验物理是否正确，也作为 PPO 的成绩参照。
"""
import math

import numpy as np


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def optimal_strafe_angle(speed, airaccelerate=10.0, wishspeed=250.0, dt=0.01):
    """空中加速最优的 wishdir 与速度方向夹角 θ。

    每帧沿 wishdir 最多补到 30，本帧加速量 a = airaccelerate*wishspeed*dt（上限 30）。
    让加速后沿 wishdir 的分量正好是 30：v·cosθ = 30 - a，此时新速度² = v² + 2v(30-a)·… 最大。
    a ≥ 30 时（airaccelerate 很大）θ = 90°。
    """
    a = min(airaccelerate * wishspeed * dt, 30.0)
    if speed <= 1:
        return 0.0
    return math.acos(max(-1.0, min(1.0, (30.0 - a) / speed)))


def scripted_action(st, max_yaw_deg=10.0, cap_speed=299.0, airaccelerate=10.0):
    """输入 Sim.state() 的字典，返回动作 [转角, 前后, 左右, 跳]，目标方向是 +x。"""
    vx, vy = st["vx"], st["vy"]
    speed = math.hypot(vx, vy)
    va = math.atan2(vy, vx) if speed > 1 else 0.0
    max_yaw = math.radians(max_yaw_deg)

    def turn_to(target):
        return float(np.clip(_wrap(target - st["yaw"]) / max_yaw, -1, 1))

    if st["onground"] > 0.5:
        # 地面：按 W 起步，速度够了就起跳（落地帧立刻起跳 = 完美 bhop）
        if speed < 245 and st["frame"] < 100:
            return [turn_to(0.0), 1.0, 0.0, -1.0, -1.0, -1.0]
        return [turn_to(0.0), 1.0 if speed < 245 else 0.0, 0.0, 1.0, -1.0, -1.0]

    # 空中：松开跳；速度低于上限就做最优加速——让 wishdir 垂直于速度
    if speed >= cap_speed:
        return [turn_to(va), 0.0, 0.0, -1.0, -1.0, -1.0]
    # 只按 D 时 wishdir = 视角 - 90°，要等于 速度方向 - θ；只按 A 时 wishdir = 视角 + 90° = 速度方向 + θ
    theta = optimal_strafe_angle(speed, airaccelerate)
    side = 1.0 if va > 0 else -1.0  # 偏左了就往右拐，反之往左
    target = va - theta + math.pi / 2 if side > 0 else va + theta - math.pi / 2
    return [turn_to(target), 0.0, side, -1.0, -1.0, -1.0]


def run_scripted(sim, frames, i=0):
    """在 sim 的第 i 个环境上跑脚本机器人（要求 sim.n == 1），返回每帧状态。"""
    assert sim.n == 1
    sim.reset()
    traj = [sim.state(i)]
    for _ in range(frames):
        a = np.array([scripted_action(traj[-1], sim.params.max_yaw_deg)], np.float32)
        sim.step(a)
        traj.append(sim.state(i))
    return traj
