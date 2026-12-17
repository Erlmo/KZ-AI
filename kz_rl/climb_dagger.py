"""攀岩跳"边跑边纠正"训练（DAgger，12-14）：老师 = climb_expert 打法（climb_search2 搜出来的参数），学生 = 普通模型（同 ppo 的 Agent，可直接导出/接力）。
每一轮：
  1. 从起点状态跑 N 个环境：每一步以概率 beta 执行老师动作，否则执行学生动作（加一点噪声）；
     不管谁在开，每个状态都记下老师在这里会怎么按（老师只看状态 + 空中计时，所以学生自己跑偏的状态也能标）；
  2. 数据累计（最多 --cap 帧，旧的先丢），学生按均方误差拟合老师动作若干遍；
  3. 学生自己开（不混老师）测成功率。
beta 每轮减半，学生越来越多地在自己的状态上被纠正。不用 PPO，不碰 ppo.py。

用法：KZ_MAP=cd_666 python climb_dagger.py --model runs/c6F_r4/last.pt --jump runs/climb/c6_0940k.npz \
        --starts runs/climb/c6_0940_starts.npy --out runs/climb/c6_dg0940.pt
"""
import argparse
import os
import time

import numpy as np
import torch

from kzsim import Params, STATE_FIELDS
from mapenv import Course
from climb_expert import ClimbJump, pad_params
from eval_spots import load

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--jump", required=True, help="climb_search2 的输出 npz（参数 + 几何）")
ap.add_argument("--starts", required=True)
ap.add_argument("--start-win", default="", help="起点进度窗口（%%）；默认用 starts 全部")
ap.add_argument("--out", required=True)
ap.add_argument("--envs", type=int, default=4096)
ap.add_argument("--iters", type=int, default=12)
ap.add_argument("--max-frames", type=int, default=700)
ap.add_argument("--beta0", type=float, default=1.0)
ap.add_argument("--beta-decay", type=float, default=0.5)
ap.add_argument("--noise", type=float, default=0.3, help="学生开的时候加噪声（乘模型 std）")
ap.add_argument("--cap", type=int, default=8_000_000)   # 12-15：3M 时数据一满（第 5 轮丢掉早期老师数据）学生就崩
ap.add_argument("--epochs", type=int, default=4)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--mb", type=int, default=65536)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--pre-model", default="", help="起点在空中（前一跳还没落地）时，落地前的老师动作 = 这个前一跳专项的动作（12-14 相邻跳衔接）")
ap.add_argument("--renorm", action="store_true", help="第一轮数据收完后，按这跳自己的数据重算输入归一化（放大细微位置差，12-15 竖井要 0.5 单位精度）")
ap.add_argument("--ema", type=float, default=0.0, help="学生权重滑动平均系数（如 0.995）：评估、开车、存档都用平均后的权重，稳一些")
a = ap.parse_args()
rng = np.random.default_rng(a.seed); torch.manual_seed(a.seed)
SF = {k: i for i, k in enumerate(STATE_FIELDS)}
LP = float(os.environ.get("KZ_YAW_LP", "0") or 0)
dev = "cuda"

c = Course(); L = c.length
Z = np.load(a.jump)
JP = ClimbJump(Z["P0"], Z["ur"], Z["PL"], float(Z["land_r"]), float(Z["land_dz"]), Z["WP"] if "WP" in Z.files else None,
                   Z["RB"] if "RB" in Z.files else None)
if "stamina" in Z.files and float(Z["stamina"]) >= 0:
    JP.stamina = float(Z["stamina"])
if "demo_f0" in Z.files:   # 照录像按键的老师（DemoJump）
    from climb_expert import DemoJump
    JP = DemoJump(c.D, int(Z["demo_f0"]), int(Z["demo_f1"]), Z["P0"], Z["PL"], float(Z["land_r"]), float(Z["land_dz"]),
                  via=Z["via"] if "via" in Z.files else None)
XB = pad_params(Z["best"].astype(float))
S0 = np.load(a.starts).astype(np.float32)
rows = np.arange(len(S0))
if a.start_win:
    rs = np.asarray(c.route)[:, 3]
    ps = rs[np.clip(S0[:, 10].astype(int), 0, len(rs) - 1)] / L * 100
    w0, w1 = (float(v) for v in a.start_win.split("-"))
    rows = np.flatnonzero((ps >= w0) & (ps <= w1))
print(f"老师参数：{np.round(XB, 2).tolist()}；起点 {len(rows)} 个；落点 {JP.PL.round(0)}", flush=True)

agent, ck = load(a.model)
agent = agent.to(dev)
for p_ in agent.norm.parameters() if hasattr(agent.norm, "parameters") else []:
    p_.requires_grad_(False)
opt = torch.optim.Adam(agent.actor.parameters(), lr=a.lr)
import copy
ema = copy.deepcopy(agent) if a.ema > 0 else agent   # 开车/评估/存档用这个
std = agent.log_std.exp().detach()
pre = load(a.pre_model)[0].to(dev) if a.pre_model else None

from kzsim_gpu import GpuSim
prm = Params(episode_frames=10 ** 7, auto_reset=0); prm.stall_frames = 10 ** 7
N = a.envs
W = GpuSim(N, prm); W.load_map(c.md); W.set_route(c.route, S0); W.set_offroute(c.route_min_z, 30, 40.0)
X = np.repeat(XB[None], N, 0)


def run(beta, noise, record):
    o = W.map_reset_some(np.arange(N), rng.choice(rows, N).astype(np.int32))
    st = W.states().cpu().numpy().astype(np.float64)
    yaw_prev = np.degrees(st[:, SF["yaw"]]); turn_prev = np.zeros(N)
    mem = {}; alive = np.ones(N, bool); ok = np.zeros(N, bool); hold = np.zeros(N, int)
    landed = st[:, SF["onground"]] > 0
    Ob, Ab = [], []
    for t in range(a.max_frames):
        ea, done = JP.act(X, st, turn_prev, LP, SF, mem)
        if pre is not None and not landed.all():
            with torch.no_grad():
                pa_ = pre.actor(pre.norm(o)).clamp(-1, 1).cpu().numpy()
            ea = ea.copy(); ea[~landed] = pa_[~landed]; done = done & landed
        with torch.no_grad():
            pa = ema.actor(ema.norm(o))
            if noise > 0:
                pa = pa + torch.randn_like(pa) * std * noise
            pa = pa.clamp(-1, 1)
        use_e = rng.random(N) < beta
        act = pa.cpu().numpy()
        act[use_e] = ea[use_e]
        # 12-15：以前落到台子后强制用老师的"松开所有键"，学生自测虚高（10.20% 99% 实际 19%），也从没学过落地站住
        if record:
            m = alive   # 落地后"站住不动"的帧也要学
            if m.any():
                Ob.append(o[torch.as_tensor(np.flatnonzero(m), device=o.device)]); Ab.append(torch.as_tensor(ea[m], device=dev))
        o, _, d = W.map_step(act)
        d = d.cpu().numpy().astype(bool)
        st = W.states().cpu().numpy().astype(np.float64)
        yaw_n = np.degrees(st[:, SF["yaw"]]); turn_prev = (yaw_n - yaw_prev + 180) % 360 - 180; yaw_prev = yaw_n
        on = st[:, SF["onground"]] > 0
        landed |= on
        hold = np.where(JP.on_target(st[:, :3], on) & alive, hold + 1, 0)
        ok |= hold >= 3
        alive &= ~d & ~ok
        if not alive.any():
            break
    return ok.mean(), (torch.cat(Ob) if Ob else None), (torch.cat(Ab) if Ab else None)


DO, DA = None, None
t0 = time.time()
r0, _, _ = run(0.0, 0.0, False)
re, _, _ = run(1.0, 0.0, False)
print(f"开始：学生自己 {r0 * 100:.1f}%，老师 {re * 100:.1f}%", flush=True)
best = -1
for it in range(a.iters):
    beta = a.beta0 * a.beta_decay ** it
    _, O, A = run(beta, a.noise, True)
    if O is None:
        print("这轮没收到数据（开局全在结束状态？）", flush=True); continue
    if a.renorm and DO is None:
        with torch.no_grad():
            for nm in (agent.norm, ema.norm):
                nm.mean.copy_(O.mean(0)); nm.var.copy_(O.var(0, unbiased=False)); nm.count.fill_(float(len(O)))
        print(f"按这跳数据重算归一化（{len(O)} 帧）", flush=True)
    DO = O if DO is None else torch.cat([DO, O])[-a.cap:]
    DA = A if DA is None else torch.cat([DA, A])[-a.cap:]
    n = len(DO); losses = []
    for ep in range(a.epochs):
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, a.mb):
            k = perm[i:i + a.mb]
            m = agent.actor(agent.norm(DO[k]))
            loss = ((m - DA[k].clamp(-1, 1)) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
            if a.ema > 0:
                with torch.no_grad():
                    for pe, pp in zip(ema.actor.parameters(), agent.actor.parameters()):
                        pe.mul_(a.ema).add_(pp, alpha=1 - a.ema)
    rs_, _, _ = run(0.0, 0.0, False)
    rn_, _, _ = run(0.0, 0.5, False)
    print(f"[{time.time() - t0:5.0f}s] 第 {it + 1} 轮 beta {beta:.3f}：数据 {n / 1e6:.2f}M 帧，误差 {np.mean(losses[-20:]):.4f}；"
          f"学生自己 确定性 {rs_ * 100:.1f}%，噪声×0.5 {rn_ * 100:.1f}%", flush=True)
    if rs_ + rn_ > best:
        best = rs_ + rn_
        ck2 = dict(ck); ck2["agent"] = ema.state_dict(); ck2["climb_jump"] = a.jump
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        torch.save(ck2, a.out)
print(f"最好的存在 {a.out}", flush=True)
