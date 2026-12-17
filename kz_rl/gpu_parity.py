"""CPU（kzsim.cpp）和 GPU（kzsim_gpu.cu）逐帧对拍。

同一组开局（map_reset_one 指定开局，之后自动重置也用同一开局）、同一串动作，两边各推进 --frames 帧，
每一帧比较：玩家完整原始状态（49 个字段逐位）、门状态、活动门列表、观测、奖励、done、ep_info、终止观测。

    python gpu_parity.py --map bkz_goldbhop --envs 256 --frames 20000 [--model runs/fix1/best.pt] [--resync]

CPU 参考库：环境变量 KZSIM_DLL 指向 kzsim_ref（sim/kzsim_ref.cpp = 原样 kzsim.cpp + 读写原始状态的导出函数）。
--resync：某个环境一旦出现任何不一致，记下这次"事件"，然后把 CPU 的状态整个拷到 GPU 继续（统计不一致的频率和大小）；
不加：两边各跑各的，统计每个环境第一次分叉的帧和之后误差的大小。
"""
import argparse
import ctypes
import json
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--map", default="bkz_goldbhop")
ap.add_argument("--envs", type=int, default=256)
ap.add_argument("--frames", type=int, default=20000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--model", default="", help="用训练好的模型出动作（加噪声），默认随机动作")
ap.add_argument("--noise", type=float, default=0.3)
ap.add_argument("--resync", action="store_true")
ap.add_argument("--offroute", default="30,40")
ap.add_argument("--ep-frames", type=int, default=1000)
ap.add_argument("--real-noise", action="store_true", help="打开真实游戏扰动参数（会用随机数：只比较到第一次用随机数为止没有意义，默认关）")
ap.add_argument("--json", default="")
ap.add_argument("--near-ladder", type=float, default=0, help=">0：只用离梯子这么近（单位）的开局（测梯子物理）")
args = ap.parse_args()
os.environ["KZ_MAP"] = args.map
os.environ.setdefault("OMP_NUM_THREADS", "4")
if not os.environ.get("KZSIM_DLL"):
    raise SystemExit("先设置 KZSIM_DLL 指向 kzsim_ref（见 sim/kzsim_ref.cpp 的编译命令），不要直接加载正在用的 kzsim.dll")

import numpy as np
import torch

import kzsim
from kzsim import Params, Sim, MAP_OBS_DIM, ACT_DIM
from kzsim_gpu import GpuSim, CPU_PW, PLAYER_FIELDS
from mapenv import Course

L = kzsim._lib
IP = ctypes.POINTER(ctypes.c_int)
L.sim_raw_nslot.argtypes = [ctypes.c_void_p]
L.sim_raw_ndoors.argtypes = [ctypes.c_void_p]
L.sim_raw_get_all.argtypes = [ctypes.c_void_p, IP, IP, IP, IP]
L.sim_raw_set.argtypes = [ctypes.c_void_p, ctypes.c_int, IP, IP, IP, ctypes.c_int]
assert L.sim_raw_player_words() == CPU_PW


def cpu_raw(sim, n, nslot, nd):
    pl = np.zeros((n, CPU_PW), np.int32)
    dr = np.zeros((n, max(1, nslot), 3), np.int32)
    act = np.zeros((n, max(1, nd)), np.int32)
    na = np.zeros(n, np.int32)
    L.sim_raw_get_all(sim.h, pl.ctypes.data_as(IP), dr.ctypes.data_as(IP), act.ctypes.data_as(IP), na.ctypes.data_as(IP))
    return pl, dr, act, na


def main():
    t0 = time.time()
    course = Course()
    print(course.summary(), f"（{time.time() - t0:.0f}s）", flush=True)
    N, T = args.envs, args.frames
    kw = dict(episode_frames=args.ep_frames)
    if not args.real_noise:
        kw.update(msec_short_prob=0.0, msec_long_prob=0.0, yaw_quant_deg=0.0, jump_delay_prob=0.0)
    params = Params(**kw)
    print("参数：", {k: v for k, v in params.__dict__.items()})
    cpu = Sim(N, params, seed=args.seed)
    gpu = GpuSim(N, params, seed=args.seed)
    for s_ in (cpu, gpu):
        s_.load_map(course.md)
        s_.set_route(course.route, course.starts)
        if args.offroute:
            f_, m_ = args.offroute.split(",")
            s_.set_offroute(course.route_min_z, int(f_), float(m_))
    nslot, nd = L.sim_raw_nslot(cpu.h), L.sim_raw_ndoors(cpu.h)
    assert nslot == gpu.nslot and nd == gpu.n_doors, (nslot, gpu.nslot, nd, gpu.n_doors)
    print(f"门 {nd}，可打碎 {nslot - nd}，梯子 {gpu.nladders}，传送 {gpu.ntele}，路线点 {gpu.nroute}，开局 {gpu.nstarts}，"
          f"碰撞栈 {gpu.stack}，传送门 {0 if gpu._portals is None else len(gpu._portals)}")
    pool = np.arange(len(course.starts))
    if args.near_ladder > 0 and gpu.nladders:
        lad = course.md.ladders
        p = course.starts[:, None, :3]
        d = np.linalg.norm(np.maximum(np.maximum(lad[None, :, 0:3] - p, 0), p - lad[None, :, 3:6]), axis=2).min(1)
        pool = np.flatnonzero(d <= args.near_ladder)
        print(f"梯子附近 {args.near_ladder} 以内的开局：{len(pool)} 个")
    ks = pool[np.linspace(0, len(pool) - 1, N).astype(np.int64)].astype(np.int32)
    for i in range(N):
        cpu.map_reset_one(i, int(ks[i]))
    gpu.map_reset_some(np.arange(N), ks)
    torch.cuda.synchronize()

    agent = None
    if args.model:
        from ppo import Agent
        ck = torch.load(args.model, map_location="cpu", weights_only=False)
        agent = Agent(MAP_OBS_DIM, ACT_DIM, int(ck.get("args", {}).get("hidden", 256)))
        agent.load_compat(ck["agent"])
        agent.eval()
        print("动作来自模型", args.model, f"+ 噪声 {args.noise}")
    rng = np.random.default_rng(args.seed)
    turn = np.zeros(N, np.float32)
    side = np.zeros(N, np.float32)

    def actions(obs):
        nonlocal turn, side
        if agent is not None:
            a = agent.act_deterministic(obs) + args.noise * rng.standard_normal((N, ACT_DIM)).astype(np.float32)
            return np.clip(a, -1.5, 1.5).astype(np.float32)
        turn = 0.9 * turn + 0.35 * rng.standard_normal(N).astype(np.float32)
        ch = rng.random(N) < 0.05
        side = np.where(ch, rng.choice([-1.0, -0.2, 0.0, 0.6, 1.0], N), side).astype(np.float32)
        a = np.zeros((N, ACT_DIM), np.float32)
        a[:, 0] = np.clip(turn, -1.3, 1.3)
        a[:, 1] = rng.choice([1.0, 0.9, 0.5, 0.2, 0.0, -0.6], N, p=[0.5, 0.15, 0.1, 0.1, 0.1, 0.05])
        a[:, 2] = side
        a[:, 3] = rng.uniform(-1, 1, N) + 0.2
        a[:, 4] = rng.uniform(-1, 1, N) - 0.7
        a[:, 5] = rng.uniform(-1, 1, N) - 0.9
        return a

    # 统计
    first_div = np.full(N, -1, np.int64)
    events = []          # (帧, 环境, 类别, 字段, 最大差)
    n_state_ev = n_obs_ev = n_out_ev = 0
    max_pos_err = max_vel_err = 0.0
    finished = np.zeros(N, np.int64)
    reasons = {}
    cov = dict(on_ladder=0, teleported=0, doors_active=0, door_moving=0, ducking=0, induck=0, airborne=0, shots=0, broken=0)
    FI = {k: i for i, k in enumerate(PLAYER_FIELDS)}
    obs_c = cpu.mobs.copy()
    t1 = time.time()
    tg = tc = 0.0
    for f in range(T):
        a = actions(obs_c)
        ta = time.time()
        oc, rc, dc = cpu.map_step(a)
        tc += time.time() - ta
        ta = time.time()
        og, rg, dg = gpu.map_step(torch.from_numpy(a).cuda())
        torch.cuda.synchronize()
        tg += time.time() - ta
        obs_c = oc.copy()
        og, rg, dg = og.cpu().numpy(), rg.cpu().numpy(), dg.cpu().numpy()
        eic, eig = cpu.ep_info.copy(), gpu.ep_info.cpu().numpy()
        pc, drc, acc, nac = cpu_raw(cpu, N, nslot, nd)
        pg, drg, acg = gpu.raw_get()
        nag = pg[:, PLAYER_FIELDS.index("nact")]
        pg = pg[:, :CPU_PW]
        # 状态逐位比较
        st_bad = (pc != pg).any(1) | (drc[:, :max(1, nslot)] != drg[:, :max(1, nslot)]).any((1, 2)) | (nac != nag)
        if nd:
            m = np.arange(max(1, nd))[None, :] < nac[:, None]
            st_bad |= ((acc != acg) & m).any(1)
        obs_bad = (oc.view(np.int32) != og.view(np.int32)).any(1)
        out_bad = (rc.view(np.int32) != rg.view(np.int32)) | (dc != dg) | ~((eic == eig) | (np.isnan(eic) & np.isnan(eig))).all(1)
        dmask = dc.astype(bool)
        if dmask.any():
            tb = (cpu.mterm.view(np.int32) != gpu.mterm.cpu().numpy().view(np.int32)).any(1) & dmask
            out_bad |= tb
            for r_ in eic[dmask, 2].astype(int):
                reasons[r_] = reasons.get(r_, 0) + 1
            finished += dmask
        cov["on_ladder"] += int((pc[:, FI["onladder"]] != 0).sum())
        cov["teleported"] += int((pc[:, FI["teleported"]] != 0).sum())
        cov["doors_active"] += int((nac > 0).sum())
        cov["door_moving"] += int((drc[:, :nd, 0].view(np.float32) != 0).any(1).sum()) if nd else 0
        cov["ducking"] += int((pc[:, FI["ducking"]] != 0).sum())
        cov["induck"] += int((pc[:, FI["induck"]] != 0).sum())
        cov["airborne"] += int((pc[:, FI["groundent"]] == -1).sum())
        cov["shots"] += int((pc[:, FI["shots"]] != 0).sum())
        if nslot > nd:
            cov["broken"] += int((drc[:, nd:nslot, 2].view(np.float32) <= 0).any(1).sum())
        live = first_div < 0 if not args.resync else np.ones(N, bool)
        pcf, pgf = pc.view(np.float32), pg.view(np.float32)
        perr = np.abs(pcf[:, 0:3] - pgf[:, 0:3]).max(1)
        verr = np.abs(pcf[:, 3:6] - pgf[:, 3:6]).max(1)
        for i in np.flatnonzero((st_bad | obs_bad | out_bad) & live):
            if st_bad[i]:
                n_state_ev += 1
                diff = [PLAYER_FIELDS[k] for k in np.flatnonzero(pc[i] != pg[i])]
                if (drc[i] != drg[i]).any():
                    diff.append("doors")
                if nac[i] != nag[i]:
                    diff.append("nact")
                cat = "state"
            elif out_bad[i]:
                n_out_ev += 1
                diff = ["rew/done/info"]
                cat = "output"
            else:
                n_obs_ev += 1
                diff = [f"obs[{k}]" for k in np.flatnonzero(oc[i].view(np.int32) != og[i].view(np.int32))]
                cat = "obs"
            od = float(np.abs(oc[i] - og[i]).max())
            events.append(dict(frame=f, env=int(i), cat=cat, fields=diff[:8], pos_err=float(perr[i]), vel_err=float(verr[i]),
                               obs_err=od))
            if first_div[i] < 0:
                first_div[i] = f
            if args.resync:
                gpu.raw_set(int(i), pc[i], drc[i, :max(1, nslot)], acc[i], int(nac[i]))
                gpu.mobs[int(i)] = torch.from_numpy(oc[i]).cuda()
        if not args.resync:
            dv = first_div >= 0
            if dv.any():
                max_pos_err = max(max_pos_err, float(perr[dv].max()))
                max_vel_err = max(max_vel_err, float(verr[dv].max()))
        if (f + 1) % max(1, T // 10) == 0:
            print(f"  帧 {f + 1}/{T}：出现不一致的环境 {(first_div >= 0).sum()}/{N}，事件 状态 {n_state_ev} 观测 {n_obs_ev} "
                  f"输出 {n_out_ev}；结束局数 {int(finished.sum())}；CPU {tc:.1f}s GPU {tg:.1f}s", flush=True)
    tot = N * T
    res = dict(map=args.map, envs=N, frames=T, env_frames=tot, model=args.model, resync=args.resync,
               episodes=int(finished.sum()), end_reasons={kzsim.END_REASONS.get(k, k): v for k, v in sorted(reasons.items())},
               envs_with_mismatch=int((first_div >= 0).sum()), state_events=n_state_ev, obs_only_events=n_obs_ev,
               output_only_events=n_out_ev, coverage_env_frames=cov,
               first_div_frames=sorted(int(x) for x in first_div[first_div >= 0])[:50],
               max_pos_err_after_div=max_pos_err, max_vel_err_after_div=max_vel_err, events=events[:200],
               seconds=time.time() - t1)
    print(json.dumps({k: v for k, v in res.items() if k != "events"}, ensure_ascii=False, indent=1))
    for e in events[:20]:
        print("  ", e)
    if args.json:
        json.dump(res, open(args.json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
