"""过 LJ 板子专项 PPO（显卡模拟，ljenv_gpu.LJBlockEnv）。
用法：python ljblock_ppo.py --out runs/ljb1 [--steps 2e9] [--resume runs/ljb1/last.pt]
日志 runs/<out>/log.txt：静止开局成功率、按间距分档的成功率、平均距离 / 余量、起跳速度、失败原因。best.pt = 课程分最高。"""
import argparse, collections, os, time

import numpy as np
import torch
import torch.nn as nn

from ljenv_gpu import ACT_DIM, OBS_DIM, WHY, LJBlockEnv
from jump_ppo import Policy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=float, default=2e9)
    ap.add_argument("--envs", type=int, default=16384)
    ap.add_argument("--horizon", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=65536)
    ap.add_argument("--run-frac", type=float, default=0.3)
    ap.add_argument("--new-cells", type=int, default=50, help="每多少次更新换一批新板子")
    ap.add_argument("--resume", default="")
    ap.add_argument("--reset-std", type=float, default=0.0, help=">0：接着练时把动作标准差重设成这个（重新多探索）")
    ap.add_argument("--ent", type=float, default=0.0)
    ap.add_argument("--teacher", default="", help="平地 LJ 模型（jump_ppo 的 22 维）：空中阶段模仿它的动作")
    ap.add_argument("--bc-coef", type=float, default=1.0)
    ap.add_argument("--bc-steps", type=float, default=600e6, help="模仿系数在这么多步内线性降到 0")
    ap.add_argument("--log-every", type=int, default=10)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    env = LJBlockEnv(a.envs, seed=int(time.time()) % 100000, run_frac=a.run_frac)
    pol = Policy(hidden=a.hidden, obs_dim=OBS_DIM).to(dev)
    steps = 0; best = -1e9
    if a.resume:
        ck = torch.load(a.resume, map_location=dev, weights_only=False)
        pol.load_state_dict(ck["model"]); steps = ck.get("steps", 0)
        if "bin_ok" in ck and len(ck["bin_ok"]) == env.nbin: env.bin_ok = np.asarray(ck["bin_ok"])
        if a.reset_std > 0:
            with torch.no_grad(): pol.log_std.fill_(float(np.log(a.reset_std)))
    opt = torch.optim.Adam(pol.parameters(), lr=a.lr)
    teacher = None
    if a.teacher:
        teacher = Policy(hidden=256, obs_dim=22).to(dev)
        teacher.load_state_dict(torch.load(a.teacher, map_location=dev, weights_only=False)["model"]); teacher.eval()
        print(f"空中模仿 {a.teacher}，系数 {a.bc_coef}，{a.bc_steps / 1e6:.0f}M 步内降到 0", flush=True)
    obs = env.reset()
    H, N = a.horizon, a.envs
    upd = 0; t0 = time.time(); s0 = steps
    log = open(os.path.join(a.out, "log.txt"), "a", encoding="utf-8")
    acc = []
    while steps < a.steps:
        O = torch.zeros(H, N, OBS_DIM, device=dev); A = torch.zeros(H, N, ACT_DIM, device=dev)
        LP = torch.zeros(H, N, device=dev); V = torch.zeros(H, N, device=dev)
        R = torch.zeros(H, N, device=dev); D = torch.zeros(H, N, device=dev)
        TA = torch.zeros(H, N, ACT_DIM, device=dev); TM = torch.zeros(H, N, device=dev)
        for h in range(H):
            with torch.no_grad():
                dd = pol.dist(obs); act = dd.sample(); lp = dd.log_prob(act).sum(-1); v = pol.value(obs)
                if teacher is not None:
                    TA[h] = teacher.mu_(env.flat_obs()).clamp(-1, 1); TM[h] = (env.phase == 1).float()
            o2, r, d = env.step(act)
            O[h], A[h], LP[h], V[h], R[h], D[h] = obs, act, lp, v, r, d.float()
            obs = o2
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
        fo, fa, flp, fadv, fret = O.reshape(-1, OBS_DIM), A.reshape(-1, ACT_DIM), LP.reshape(-1), adv.reshape(-1), ret.reshape(-1)
        fta, ftm = TA.reshape(-1, ACT_DIM), TM.reshape(-1)
        bcw = a.bc_coef * max(0.0, 1 - (steps - s0) / a.bc_steps) if teacher is not None else 0.0
        fadv = (fadv - fadv.mean()) / (fadv.std() + 1e-8)
        for _ in range(a.epochs):
            idx = torch.randperm(fo.shape[0], device=dev)
            for k in range(0, len(idx), a.minibatch):
                b = idx[k:k + a.minibatch]
                dd = pol.dist(fo[b]); lp = dd.log_prob(fa[b]).sum(-1); ratio = (lp - flp[b]).exp()
                pl = -torch.min(ratio * fadv[b], ratio.clamp(0.8, 1.2) * fadv[b]).mean()
                vl = (pol.value(fo[b]) - fret[b]).pow(2).mean()
                loss = pl + 0.5 * vl - a.ent * dd.entropy().sum(-1).mean()
                if bcw > 0:
                    m = ftm[b]
                    loss = loss + bcw * ((pol.mu_(fo[b]).clamp(-1, 1) - fta[b]).pow(2).sum(-1) * m).sum() / m.sum().clamp(min=1)
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(pol.parameters(), 0.5); opt.step()
        upd += 1
        I = env.pop_info()
        if I is not None:
            acc.append(I)
        if upd % a.new_cells == 0:
            env.new_cells(); obs = env.reset()
        if upd % a.log_every:
            continue
        if not acc:
            continue
        I = np.concatenate(acc)[-200000:]; acc = []
        st = I[I[:, 6] < 0.5]; ok = I[I[:, 0] == 0]; sok = st[st[:, 0] == 0]
        by = collections.defaultdict(list)
        for row in st:
            by[int(row[9] // 10 * 10)].append(row[0] == 0)
        why = collections.Counter(WHY[int(w)] for w in I[:, 0] if w != 0)
        score = float(env.bin_ok.sum())
        msg = (f"{steps / 1e6:.0f}M 步 {time.time() - t0:.0f}s（{(steps - s0) / max(1e-9, time.time() - t0) / 1e3:.0f}k 步/秒）：{len(I)} 局，"
               f"静止开局成功 {len(sok) / max(1, len(st)) * 100:.1f}%，全部成功 {len(ok) / len(I) * 100:.1f}%")
        if len(sok):
            msg += (f"，静止成功的 间距 平均 {sok[:, 1].mean():.0f} 最大 {sok[:, 1].max():.0f}，距离 平均 {sok[:, 3].mean():.1f} 最好 {sok[:, 3].max():.1f}，"
                    f"余量 {sok[:, 5].mean():.1f}，起跳速度 {sok[:, 4].mean():.1f}，划 {sok[:, 7].mean():.1f} 下，同步率 {sok[:, 8].mean() * 100:.0f}%")
        msg += ("\n   等效平地间距→静止成功率 " + " ".join(f"{g}:{np.mean(v) * 100:.0f}%" for g, v in sorted(by.items())) +
                f"  失败 {dict(why.most_common(5))}  std {pol.log_std.exp().mean().item():.3f}  课程分 {score:.2f}")
        ck = {"model": pol.state_dict(), "steps": steps, "score": score, "bin_ok": env.bin_ok.tolist(), "obs_dim": OBS_DIM, "hidden": a.hidden}
        torch.save(ck, os.path.join(a.out, "last.pt"))
        if score > best:
            best = score; torch.save(ck, os.path.join(a.out, "best.pt")); msg += "  ★"
        print(msg, flush=True); log.write(msg + "\n"); log.flush()


if __name__ == "__main__":
    main()
