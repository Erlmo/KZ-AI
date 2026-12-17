"""平地 LJ / MCJ 专项 PPO。用法：python jump_ppo.py --mode lj --out runs/jump_lj [--steps 200e6] [--resume runs/jump_lj/last.pt]
每 --log-every 次更新打印：最近完成的局里成功率、平均/最好距离（LJ）或起跳速度（MCJ）。最好成绩的模型存 best.pt。"""
import argparse, json, math, os, time

import numpy as np
import torch
import torch.nn as nn

from jumpenv import ACT_DIM, OBS_DIM, JumpEnv


class Policy(nn.Module):
    def __init__(self, hidden=256, obs_dim=OBS_DIM):
        super().__init__()
        OBS_DIM = obs_dim
        self.mu_ = nn.Sequential(nn.Linear(OBS_DIM, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, ACT_DIM))
        self.v_ = nn.Sequential(nn.Linear(OBS_DIM, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.log_std = nn.Parameter(torch.full((ACT_DIM,), -0.5))

    def dist(self, x):
        return torch.distributions.Normal(self.mu_(x), self.log_std.exp())

    def value(self, x):
        return self.v_(x).squeeze(-1)

    @torch.no_grad()
    def act_deterministic(self, obs_np):
        dev = self.log_std.device
        return self.mu_(torch.as_tensor(obs_np, dtype=torch.float32, device=dev)).clamp(-1, 1).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["lj", "mcj", "block"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=float, default=200e6)
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--horizon", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=16384)
    ap.add_argument("--ent", type=float, default=0.0)
    ap.add_argument("--resume", default="")
    ap.add_argument("--teacher", default="", help="老师示范 npz(obs, act)：PPO 之外加一项模仿损失（均值动作 MSE）")
    ap.add_argument("--bc-coef", type=float, default=1.0)
    ap.add_argument("--bc-steps", type=float, default=60e6, help="模仿损失系数在这么多步内线性降到 0")
    ap.add_argument("--log-every", type=int, default=10)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.mode == "block":
        import blockenv
        env = blockenv.BlockEnv(a.envs, seed=int(time.time()) % 100000); OD = blockenv.OBS_DIM
    else:
        env = JumpEnv(a.envs, a.mode, seed=int(time.time()) % 100000); OD = OBS_DIM
    pol = Policy(obs_dim=OD).to(dev)
    steps = 0
    if a.resume:
        ck = torch.load(a.resume, map_location=dev, weights_only=False)
        pol.load_state_dict(ck["model"]); steps = ck.get("steps", 0)
    opt = torch.optim.Adam(pol.parameters(), lr=a.lr)
    obs = torch.as_tensor(env.reset(), device=dev)
    TO = TA = None
    if a.teacher:
        Z = np.load(a.teacher); TO = torch.as_tensor(Z["obs"], device=dev); TA = torch.as_tensor(Z["act"], device=dev)
        print(f"老师示范 {len(TO)} 帧，模仿系数 {a.bc_coef}，{a.bc_steps / 1e6:.0f}M 步内降到 0", flush=True)
    steps0 = steps
    H, N = a.horizon, a.envs
    best = -1e9; upd = 0; t0 = time.time()
    key = "dist" if a.mode in ("lj", "block") else "pre"
    log = open(os.path.join(a.out, "log.txt"), "a", encoding="utf-8")
    while steps < a.steps:
        O = torch.zeros(H, N, OD, device=dev); A = torch.zeros(H, N, ACT_DIM, device=dev)
        LP = torch.zeros(H, N, device=dev); V = torch.zeros(H, N, device=dev)
        R = torch.zeros(H, N, device=dev); D = torch.zeros(H, N, device=dev)
        for h in range(H):
            with torch.no_grad():
                dd = pol.dist(obs); act = dd.sample(); lp = dd.log_prob(act).sum(-1); v = pol.value(obs)
            o2, r, d = env.step(act.cpu().numpy())
            O[h], A[h], LP[h], V[h] = obs, act, lp, v
            R[h] = torch.as_tensor(r, device=dev); D[h] = torch.as_tensor(d.astype(np.float32), device=dev)
            obs = torch.as_tensor(o2, device=dev)
        steps += H * N
        with torch.no_grad():
            nv = pol.value(obs)
        adv = torch.zeros(H, N, device=dev); g = torch.zeros(N, device=dev)
        for h in reversed(range(H)):
            nxt = nv if h == H - 1 else V[h + 1]
            delta = R[h] + a.gamma * nxt * (1 - D[h]) - V[h]
            g = delta + a.gamma * a.lam * (1 - D[h]) * g
            adv[h] = g
        ret = adv + V
        fo, fa, flp, fadv, fret = O.reshape(-1, OD), A.reshape(-1, ACT_DIM), LP.reshape(-1), adv.reshape(-1), ret.reshape(-1)
        fadv = (fadv - fadv.mean()) / (fadv.std() + 1e-8)
        for _ in range(a.epochs):
            idx = torch.randperm(fo.shape[0], device=dev)
            for k in range(0, len(idx), a.minibatch):
                b = idx[k:k + a.minibatch]
                dd = pol.dist(fo[b]); lp = dd.log_prob(fa[b]).sum(-1); ratio = (lp - flp[b]).exp()
                pl = -torch.min(ratio * fadv[b], ratio.clamp(0.8, 1.2) * fadv[b]).mean()
                vl = (pol.value(fo[b]) - fret[b]).pow(2).mean()
                loss = pl + 0.5 * vl - a.ent * dd.entropy().sum(-1).mean()
                bcw = a.bc_coef * max(0.0, 1 - (steps - steps0) / a.bc_steps) if TO is not None else 0.0
                if bcw > 0:
                    tb = torch.randint(0, len(TO), (min(4096, len(TO)),), device=dev)
                    loss = loss + bcw * (pol.mu_(TO[tb]).clamp(-1, 1) - TA[tb]).pow(2).mean()
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(pol.parameters(), 0.5); opt.step()
        upd += 1
        if upd % a.log_every == 0:
            inf = env.info[-4000:]; env.info = env.info[-4000:]
            ok = [x for x in inf if x["ok"]]
            if ok:
                vals = np.array([x[key] for x in ok]); dists = np.array([x["dist"] for x in ok]); pres = np.array([x["pre"] for x in ok])
                msg = (f"{steps / 1e6:.0f}M 步 {time.time() - t0:.0f}s：成功 {len(ok) / max(1, len(inf)) * 100:.0f}%，"
                       f"距离 平均 {dists.mean():.1f} 最好 {dists.max():.1f}，起跳速度 平均 {pres.mean():.1f} 最好 {pres.max():.1f}，"
                       f"蹲跳次数 平均 {np.mean([x['taps'] for x in ok]):.1f}，划 {np.mean([x.get('strafes', 0) for x in ok]):.1f} 下，同步率 {np.mean([x.get('sync', 0) for x in ok]) * 100:.0f}%，std {pol.log_std.exp().mean().item():.3f}")
                score = float(np.mean(vals)) * len(ok) / max(1, len(inf))
                if a.mode == "block":   # 过板子：每个落差的成功率；分数 = 各房间成功率之和（越难的房间过得越多越好）
                    import collections
                    by = collections.defaultdict(list)
                    for x in inf:
                        if not x.get("run"): by[int(x.get("lj", round(x["drop"])))].append(x["ok"])
                    st0 = [x["ok"] for x in inf if not x.get("run")]
                    rk = sorted(by.items(), reverse=True)
                    msg = (f"{steps / 1e6:.0f}M 步 {time.time() - t0:.0f}s：成功 {len(ok) / max(1, len(inf)) * 100:.0f}%，余量 平均 {dists.mean():.1f}，"
                           f"静止开局成功 {np.mean(st0) * 100 if st0 else 0:.0f}%，起跳速度 {pres.mean():.1f}，划 {np.mean([x.get('strafes', 0) for x in ok]):.1f} 下，同步率 {np.mean([x.get('sync', 0) for x in ok]) * 100:.0f}%，std {pol.log_std.exp().mean().item():.3f}\n"
                           "   板子(等效平地LJ)→成功率 " + " ".join(f"{d}:{np.mean(v) * 100:.0f}%" for d, v in sorted(by.items())) +
                           "  失败原因 " + str(dict(collections.Counter(x["why"] for x in inf if not x["ok"]).most_common(4))))
                    score = float(env.room_ok.sum()); msg += f"  终点线放宽 {env.slack:.1f}"
                ck = {"model": pol.state_dict(), "steps": steps, "mode": a.mode, "score": score}
                torch.save(ck, os.path.join(a.out, "last.pt"))
                if score > best:
                    best = score; torch.save(ck, os.path.join(a.out, "best.pt")); msg += "  ★"
            else:
                msg = f"{steps / 1e6:.0f}M 步：还没有成功的局（{len(inf)} 局）"
                if a.mode == "block":
                    import collections
                    mg = [x["margin"] for x in inf if x["why"] in ("short", "near")]
                    msg += (f" 终点线放宽 {env.slack:.1f}，差多少 分位50/90/99 {np.percentile(mg, [50, 90, 99]).round(1).tolist() if mg else '-'}，"
                            f"起跳速度 {np.median([x['pre'] for x in inf if x['pre'] > 0] or [0]):.0f}，" + str(dict(collections.Counter(x["why"] for x in inf).most_common(5))))
                torch.save({"model": pol.state_dict(), "steps": steps, "mode": a.mode, "score": -1}, os.path.join(a.out, "last.pt"))
            print(msg, flush=True); log.write(msg + "\n"); log.flush()


if __name__ == "__main__":
    main()
