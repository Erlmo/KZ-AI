"""接力（主模型 + 专项模型）从起点跑 n 局 —— GPU 模拟器版（12-15：CPU 版 eval_relay/relay_score/relay_build 的 rollout 一次 20–40 分钟，显卡却空着）。
用法：
  python relay_gpu.py main.pt n 专项:lo:hi ...                 打印失败位置分布 + "SCORE 平均进度 完赛数 最远"
  python relay_gpu.py main.pt n 专项:lo:hi ... --states lo hi out.npy   另外收集进度在 [lo,hi]% 的状态（含空中，Course.starts 行格式）
环境变量：KZ_RELAY_NOISE（默认 0.5）、KZ_RELAY_BIN（失败位置分箱 %，默认 0.5）、KZ_EVAL_SECONDS（单局上限秒，默认 1500）
作为模块：rollout(main, relays, n, noise, ground_rows=False, win=None) → dict
"""
import os
import sys
from collections import Counter

import numpy as np
import torch

from eval_spots import load
from kzsim import END_REASONS, Params, STATE_FIELDS
from kzsim_gpu import GpuSim
from mapenv import Course

F = {k: i for i, k in enumerate(STATE_FIELDS)}
_C = None


def course():
    global _C
    if _C is None:
        _C = Course()
    return _C


def rollout(main, relays, n=256, noise=0.5, ground_rows=False, win=None, seed=None, seconds=None, record=False):
    """返回 dict：deaths [(死点%, 原因, 最后站地进度%)]，fin 完赛数，best (n,) 最远%，
    ground_rows/rp/re（ground_rows=True：每 3 帧所有站地且没在下蹲的状态，同 relay_build），win_rows（win=(lo,hi)：该进度窗口内每 2 帧的状态）"""
    c = course(); L = c.length; rs = np.asarray(c.route)[:, 3]
    dev = "cuda"
    agents = [load(main)[0].to(dev)]; ranges = []
    for r in relays:
        p, lo, hi = r.rsplit(":", 2); agents.append(load(p)[0].to(dev)); ranges.append((float(lo) / 100 * L, float(hi) / 100 * L))
    sec = seconds or float(os.environ.get("KZ_EVAL_SECONDS", "1500"))
    _prm = Params(episode_frames=int(sec * 100), auto_reset=0)
    if os.environ.get("KZ_RELAY_STALL"):   # 卡住判定帧数（攀岩专项起跳前要站着等体力，默认 300 帧可能太短）
        _prm.stall_frames = float(os.environ["KZ_RELAY_STALL"])
    W = GpuSim(n, _prm)
    W.load_map(c.md); W.set_route(c.route, c.starts); W.set_offroute(c.route_min_z, 30, 40.0)
    si0 = int(np.argmin(np.asarray(c.start_s)))
    W.map_reset_some(np.arange(n), np.full(n, si0, np.int32)); o = W.mobs
    std = agents[0].log_std.exp().detach() * noise
    g = torch.Generator(device=dev); g.manual_seed(int(seed if seed is not None else np.random.randint(1 << 30)))
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    gp = torch.zeros(n, device=dev); best = torch.zeros(n, device=dev)
    res = [None] * n
    rows, rp, re_, wrows = [], [], [], []
    rs_t = torch.as_tensor(rs, dtype=torch.float32, device=dev)
    REC = []
    STICKY = os.environ.get("KZ_RELAY_STICKY", "1") == "1"
    LAND_REL = os.environ.get("KZ_RELAY_LANDREL", "chain")   # 专项过了 hi 还要落地才交出（chain = 只对 runs/chain* 的专项）
    GROUND_TAKE = os.environ.get("KZ_RELAY_GROUND", "0") == "1"   # 专项只在站地时接手（专项都是从台上站着的状态练的）
    cur = torch.full((n,), -1, dtype=torch.long, device=dev)
    still = torch.zeros(n, device=dev)
    EARLY = float(os.environ.get("KZ_RELAY_EARLY", "0")) / 100 * L   # 上一个专项站住交出时进度可能差一点 → 下一个专项提前 0.1% 就能接
    lo_t = torch.as_tensor([r[0] for r in ranges] + [0.0], dtype=torch.float32, device=dev)
    hi_t = torch.as_tensor([r[1] for r in ranges] + [0.0], dtype=torch.float32, device=dev)
    landrel_t = torch.as_tensor([(LAND_REL == "1") or (LAND_REL == "chain" and "/chain" in r.rsplit(":", 2)[0]) for r in relays] + [False], device=dev)
    dinfo = [None] * n
    for t in range(int(sec * 100) + 10):
        prog = W.map_progress_all()
        st = W.states()
        pr = prog / L * 100
        best = torch.where(alive, torch.maximum(best, pr), best)
        on = st[:, F["onground"]] > 0
        gp = torch.where(alive & on, pr, gp)
        if ground_rows and t % 3 == 0 or win is not None and t % 2 == 0:
            ok_hull = (st[:, F["induck"]] == 0) & (st[:, F["ducking"]] == st[:, F["usehull"]])
            ridx = (torch.searchsorted(rs_t, prog, right=True) - 1).clamp(0, len(rs) - 2).float()
            row = torch.stack([st[:, F["x"]], st[:, F["y"]], st[:, F["z"]], st[:, F["vx"]], st[:, F["vy"]], st[:, F["vz"]], st[:, F["yaw"]],
                               st[:, F["onground"]], st[:, F["fuser2"]], st[:, F["oldjump"]], ridx, st[:, F["usehull"]]], 1)
            if ground_rows and t % 3 == 0:
                m = alive & on & ok_hull
                if m.any():
                    rows.append(row[m].cpu()); rp.append(pr[m].cpu()); re_.append(torch.nonzero(m)[:, 0].cpu())
            if win is not None and t % 2 == 0:
                m = alive & ok_hull & (pr >= win[0]) & (pr <= win[1])
                if m.any():
                    wrows.append(row[m].cpu())
        with torch.no_grad():
            mu = agents[0].actor(agents[0].norm(o))
            # 12-15：专项接手后一直由它控制，直到进度过了 hi（专项往回退助跑时进度会掉到 lo 以下，以前会被主模型抢回去）
            if STICKY:
                spd_ = torch.hypot(st[:, F["vx"]], st[:, F["vy"]])
                still = torch.where((cur >= 0) & on & (spd_ < 5), still + 1, torch.zeros_like(still))
                hk = hi_t[cur.clamp(min=0)]
                # 专项落到台子站住时进度可能差一点到不了 hi → 站在 hi 前 0.08% 内就交出去；站着不动超过 1.5 秒也交出去（免得卡死）
                done_k = (cur >= 0) & (((prog >= hk) & (on | ~landrel_t[cur.clamp(min=0)])) | (prog < lo_t[cur.clamp(min=0)] - 0.5 / 100 * L)
                                       | (still > 150))
                still = torch.where(done_k, torch.zeros_like(still), still)
                cur = torch.where(done_k, torch.full_like(cur, -1), cur)
                for k, (lo, hi) in enumerate(ranges):
                    cur = torch.where((cur < 0) & (prog >= lo - EARLY) & (prog < hi) & (on | (not GROUND_TAKE)), torch.full_like(cur, k), cur)
                for k in range(len(ranges)):
                    m = cur == k
                    if m.any():
                        mu[m] = agents[k + 1].actor(agents[k + 1].norm(o[m]))
            else:
                for k, (lo, hi) in enumerate(ranges):
                    m = (prog >= lo) & (prog < hi)
                    if m.any():
                        mu[m] = agents[k + 1].actor(agents[k + 1].norm(o[m]))
            a = (mu + torch.randn(mu.shape, generator=g, device=dev) * std).clamp(-1, 1)
        if record:   # 每帧轨迹（给 3D 回放用）：x y z vx vy vz yaw onground keys view_ofs usehull pitch 控制者
            with torch.no_grad():
                pit = agents[0].pitch_deg(agents[0].norm(o)) if hasattr(agents[0], "pitch_deg") else torch.zeros(n, device=dev)
            REC.append(torch.cat([st[:, [F["x"], F["y"], F["z"], F["vx"], F["vy"], F["vz"], F["yaw"], F["onground"], F["keys"], F["view_ofs"], F["usehull"]]],
                                  pit.reshape(n, 1), (cur if STICKY else torch.full((n,), -1, device=dev)).float().reshape(n, 1)], 1).float().cpu())
        o, _, d = W.map_step(a)
        d = d.bool() & alive
        if d.any():
            ei = W.ep_info[d].cpu().numpy(); gpd = gp[d].cpu().numpy()
            for j, i in enumerate(torch.nonzero(d)[:, 0].tolist()):
                res[i] = (float(ei[j, 1]) / L * 100, int(ei[j, 2]), float(gpd[j]))
                if STICKY:
                    dinfo[i] = (int(cur[i]), st[i, :3].cpu().numpy().round(0).tolist())
        alive &= ~d
        if win is not None and not ground_rows:   # 只收窗口状态时：过了窗口的不用再跑
            alive &= ~(pr > win[1] + 0.3)
        if not alive.any():
            break
    fin = sum(1 for r in res if r and r[1] == 4)
    deaths = [r for r in res if r and r[1] != 4]
    deaths += [(float(best[i]), -1, float(gp[i])) for i in range(n) if res[i] is None]   # 超时没结束
    if os.environ.get("KZ_RELAY_WHO") and STICKY:
        cw = Counter((relays[d[0]].rsplit(":", 2)[0].split("/")[-1] if d[0] >= 0 else "主模型") for d in dinfo if d)
        print("死时谁在控制：", dict(cw.most_common(8)))
        for k_, _ in cw.most_common(3):
            ps = [d[1] for d in dinfo if d and ((relays[d[0]].rsplit(":", 2)[0].split("/")[-1] if d[0] >= 0 else "主模型") == k_)][:4]
            print("  ", k_, "死的位置", ps)
    out_rec = torch.stack(REC, 1) if record and REC else None
    out = dict(rec=out_rec, res=res, dinfo=dinfo, relays=relays,
               deaths=deaths, fin=fin, best=np.where([r is not None and r[1] == 4 for r in res], 100.0, best.cpu().numpy()))
    if ground_rows:
        out["rows"] = torch.cat(rows).numpy() if rows else np.zeros((0, 12), np.float32)
        out["rp"] = torch.cat(rp).numpy() if rp else np.zeros(0)
        out["re"] = torch.cat(re_).numpy() if re_ else np.zeros(0, int)
    if win is not None:
        out["win_rows"] = torch.cat(wrows).numpy() if wrows else np.zeros((0, 12), np.float32)
    return out


def summary(out, n, bin_=0.5):
    names = {k: v for k, v in enumerate(END_REASONS)} if isinstance(END_REASONS, (list, tuple)) else dict(END_REASONS)
    cnt = Counter()
    for p, r, _ in out["deaths"]:
        cnt[(round(p // bin_ * bin_, 3), names.get(r, "超时") if r >= 0 else "超时")] += 1
    parts = [f"{k[0]:g}–{k[0] + bin_:g}% {k[1]} {v}" for k, v in sorted(cnt.items())]
    b = out["best"]
    return (f"从起点 {n} 局：完赛 {out['fin']} 次（{out['fin'] / n * 100:.1f}%）\n  失败位置：" + "，".join(parts) +
            f"\nSCORE {b.mean():.3f} {out['fin']} {b.max():.2f}")


if __name__ == "__main__":
    args = sys.argv[1:]
    win = None
    if "--states" in args:
        i = args.index("--states"); win = (float(args[i + 1]), float(args[i + 2])); sout = args[i + 3]; args = args[:i] + args[i + 4:]
    main, n, rel = args[0], int(args[1]), args[2:]
    out = rollout(main, rel, n, float(os.environ.get("KZ_RELAY_NOISE", "0.5")), win=win)
    print(summary(out, n, float(os.environ.get("KZ_RELAY_BIN", "0.5"))))
    if win is not None:
        np.save(sout, out["win_rows"]); print(len(out["win_rows"]), "个状态 →", sout)
