"""俯视头（俯仰角）平滑重训：只训练模型里的俯视头，动作网络、价值网络、观测归一化一律不动。

问题：俯视头是逐帧从观测算俯仰角的小网络，只用"贴近高手俯仰角"监督，没有任何"相邻两帧别差太多"的约束；
     观测里路线点、地形探测距离会逐帧跳，于是俯仰角每秒来回反向近 30 次，画面上下抖。
做法：损失 = 贴近高手俯仰角（录像逐帧） + λ × 相邻两帧俯仰角差²（在模型自己跑出来的连续帧上算，也在录像连续帧上算）。
     这样模型本身输出就是平滑的，不需要任何后期滤波；跑法完全不变（俯仰角不影响移动）。

用法：python pitch_smooth.py runs/cd_r15/last.pt --map cd_bhop [--lam 30] [--out 同一路径（默认覆盖前先备份 .bak_pitch）]
      --report-only：只量抖动，不训练
"""
import argparse
import os
import shutil

import numpy as np
import torch

HF_WIN = 25  # 0.25 秒窗口：减去滑动平均后剩下的就是"抖"


def jitter_stats(p, done):
    """p: [T, N] 每个环境的逐帧俯仰角；done: [T, N]。返回（每帧平均变化°，0.25 秒内抖动幅度°，每秒反向次数）。"""
    d_all, hf_all, flips, frames = [], [], 0, 0
    for i in range(p.shape[1]):
        cuts = np.flatnonzero(done[:, i]) + 1
        for seg in np.split(p[:, i], cuts):
            if len(seg) < HF_WIN * 3:
                continue
            d = np.diff(seg)
            d_all.append(np.abs(d))
            sm = np.convolve(seg, np.ones(HF_WIN) / HF_WIN, mode="valid")
            hf_all.append(seg[HF_WIN // 2:HF_WIN // 2 + len(sm)] - sm)
            flips += int((np.diff(np.sign(d)) != 0).sum())
            frames += len(seg)
    return float(np.concatenate(d_all).mean()), float(np.concatenate(hf_all).std()), flips / max(1, frames) * 100


def rollouts(agent, course, n=128, T=1500, noise=0.5, seed=0):
    """模型自己跑：随机开局，带一点动作噪声（和评估一样），记录连续帧观测。"""
    from kzsim import Params, Sim
    sim = Sim(n, Params(episode_frames=3000, auto_reset=1), seed=seed)
    sim.load_map(course.md)
    sim.set_route(course.route, course.starts)
    sim.set_offroute(course.route_min_z, 30, 40.0)
    obs = sim.map_reset().copy()
    rng = np.random.default_rng(seed)
    std = agent.log_std.exp().detach().numpy() * noise
    O = np.zeros((T, n, obs.shape[1]), np.float32)
    Dn = np.zeros((T, n), bool)
    for t in range(T):
        O[t] = obs
        with torch.no_grad():
            mu = agent.actor(agent.norm(torch.as_tensor(obs))).numpy()
        obs, _, d = sim.map_step(np.clip(mu + rng.standard_normal(mu.shape).astype(np.float32) * std, -1, 1))
        obs = obs.copy()
        Dn[t] = d
    sim.close()
    return O, Dn


def pitch_of(agent, O):
    with torch.no_grad():
        x = agent.norm(torch.as_tensor(O.reshape(-1, O.shape[-1])))
        return agent.pitch_deg(x).numpy().reshape(O.shape[:-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--map", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--lam", type=float, default=20.0, help="平滑项权重（相邻帧差² 和 贴近高手误差² 都按 度² 算）")
    ap.add_argument("--acc", type=float, default=60.0, help="二阶平滑权重：(后一帧变化 - 前一帧变化)²，压细碎的来回小抖")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    os.environ["KZ_MAP"] = a.map
    from bc import build_dataset, pitch_targets
    from eval_spots import load
    from mapenv import Course
    torch.set_num_threads(8)
    course = Course()
    agent, ck = load(a.ckpt)
    O, Dn = rollouts(agent, course, seed=1)
    Ov, Dv = rollouts(agent, course, n=64, seed=2)  # 另一批，用来量训练后的效果
    before = jitter_stats(pitch_of(agent, Ov), Dv)
    print(f"{a.ckpt}（{a.map}）训练前：每帧平均变化 {before[0]:.2f}°，0.25 秒内抖动 {before[1]:.2f}°，每秒反向 {before[2]:.1f} 次")
    if a.report_only:
        return
    X, _ = build_dataset(course)
    P = torch.as_tensor(pitch_targets(course))
    X = torch.as_tensor(X, dtype=torch.float32)
    with torch.no_grad():
        Xn = agent.norm(X)
        On = agent.norm(torch.as_tensor(O.reshape(-1, O.shape[-1]))).reshape(O.shape)
    # 相邻帧对：t 和 t+1 都在同一局里（t 这帧没结束）
    T, N = Dn.shape
    tt, ii = np.nonzero(~Dn[:-1])
    pa = torch.as_tensor(tt * N + ii)
    pb = torch.as_tensor((tt + 1) * N + ii)
    ok3 = ~Dn[:-2] & ~Dn[1:-1]  # t、t+1、t+2 在同一局
    t3, i3 = np.nonzero(ok3)
    qa, qb, qc = (torch.as_tensor((t3 + d) * N + i3) for d in (0, 1, 2))
    Of = On.reshape(-1, On.shape[-1])
    opt = torch.optim.Adam(agent.pitch.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    for s in range(a.steps):
        k = torch.randint(0, len(Xn) - 1, (2048,))
        fit = ((agent.pitch_deg(Xn[k]) - P[k]) ** 2).mean()
        j = torch.randint(0, len(pa), (4096,))
        sm = ((agent.pitch_deg(Of[pa[j]]) - agent.pitch_deg(Of[pb[j]])) ** 2).mean()
        smd = ((agent.pitch_deg(Xn[k]) - agent.pitch_deg(Xn[k + 1])) ** 2).mean()  # 录像相邻帧也要平滑
        j3 = torch.randint(0, len(qa), (4096,))
        acc = ((agent.pitch_deg(Of[qa[j3]]) - 2 * agent.pitch_deg(Of[qb[j3]]) + agent.pitch_deg(Of[qc[j3]])) ** 2).mean()
        loss = fit + a.lam * (sm + 0.5 * smd) + a.acc * acc
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if (s + 1) % 1000 == 0:
            print(f"  {s + 1}/{a.steps}：贴近高手误差 {fit.item() ** 0.5:.1f}°，相邻帧差 {sm.item() ** 0.5:.2f}°")
    after = jitter_stats(pitch_of(agent, Ov), Dv)
    with torch.no_grad():
        rmse = ((agent.pitch_deg(Xn) - P) ** 2).mean().item() ** 0.5
    print(f"训练后：每帧平均变化 {after[0]:.2f}°，0.25 秒内抖动 {after[1]:.2f}°，每秒反向 {after[2]:.1f} 次；"
          f"贴近高手误差 {rmse:.1f}°")
    out = a.out or a.ckpt
    if out == a.ckpt and not os.path.exists(a.ckpt + ".bak_pitch"):
        shutil.copy(a.ckpt, a.ckpt + ".bak_pitch")
    ck["agent"] = {k: v.cpu() for k, v in agent.state_dict().items()}
    ck["pitch_smooth"] = {"lam": a.lam, "acc": a.acc, "before": before, "after": after, "rmse": rmse}
    torch.save(ck, out)
    print(f"保存到 {out}")


if __name__ == "__main__":
    main()
