"""收集"失败前状态"开局：用当前模型自己跑，把每次掉坑前 0.5–2 秒的状态存下来，作为训练开局。

为什么：训练开局都取自高手录像，从那些状态出发 AI 的节奏天然和高手对齐；
可是从起点自己跑过来时，节奏会错开几十个单位，"节奏错了怎么救"它几乎没练过。
这些状态正是 AI 自己真实会遇到、而且接下来会失败的局面。

一半环境从地图起点跑（覆盖从起点跑时真实的失败），一半从全图随机录像帧开局（覆盖后半段）。
输出 .npy：每行一个开局，列同 Course.starts（x y z vx vy vz yaw onground fuser2 oldjump route_idx ducked）。

用法：python make_fail_starts.py runs/focus6b/last.pt runs/fail1/fail_starts.npy [--envs 1024] [--frames 6000]
"""
import argparse

import numpy as np
import torch

from eval_spots import load
from kzsim import STATE_FIELDS, Params, Sim
from mapenv import Course

F = {n: i for i, n in enumerate(STATE_FIELDS)}
EVERY = 5                       # 每隔几帧存一次快照
AGES = range(50, 201, 25)       # 取掉坑前多少帧的状态（0.5–2 秒）
AGES_STUCK = range(175, 351, 25)  # 卡住要 150 帧没进展才判定，所以往前多取（1.75–3.5 秒）
KEEP = max(AGES_STUCK) // EVERY + 1   # 环形缓冲区长度


def to_start(st, course):
    """模拟器状态 → 开局行；下蹲/起身过渡中的状态无法用开局格式还原，返回 None。"""
    if st[F["induck"]] > 0.5:
        return None
    hull, duck = st[F["usehull"]] > 0.5, st[F["ducking"]] > 0.5
    if hull != duck:
        return None
    return None if not np.isfinite(st).all() else st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("out")
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--frames", type=int, default=6000, help="一共模拟多少帧（每帧所有环境一起走）")
    ap.add_argument("--noise", type=float, default=1.0, help="动作噪声，相对训练时探索噪声的倍数（和训练时一样的分布）")
    ap.add_argument("--max", type=int, default=30000, help="最多保留多少个开局")
    ap.add_argument("--stuck", type=int, default=0, help="1 = 卡住的局也收集")
    ap.add_argument("--relay", nargs="*", default=[], help="接力专项模型 路径:起%%:止%%（按接力跑；专项负责段内的状态不保存）")
    args = ap.parse_args()
    torch.set_num_threads(4)
    course = Course()
    agent, ck = load(args.ckpt)
    agents, ranges = [agent], []
    for r in args.relay:
        p, lo, hi = r.rsplit(":", 2)
        agents.append(load(p)[0])
        ranges.append((float(lo), float(hi)))
    from eval_combo import combo_actions
    N = args.envs
    sim = Sim(N, Params(episode_frames=3000, auto_reset=1), seed=11)
    sim.load_map(course.md)
    sim.set_route(course.route, course.starts)
    sim.set_offroute(course.route_min_z, 30, 40.0)  # 掉到下层也算失败
    obs = sim.map_reset().copy()
    for i in range(N // 2):  # 前一半环境：每局都从起点开局
        obs[i] = sim.map_reset_one(i, 0)
    std = agent.log_std.exp().detach().numpy() * args.noise
    rng = np.random.default_rng(0)
    buf = np.zeros((KEEP, N, len(STATE_FIELDS)), np.float32)
    prog = np.zeros((KEEP, N), np.float32)
    age = np.zeros(N, int)       # 本局已经走了多少帧
    out, out_prog, n_fall = [], [], 0
    for t in range(args.frames):
        if t % EVERY == 0:
            slot = (t // EVERY) % KEEP
            buf[slot] = sim.states()
            prog[slot] = [sim.map_progress(i) for i in range(N)]
        if ranges:
            cp = np.array([sim.map_progress(i) for i in range(N)])
            mu = combo_actions(agents, ranges, obs, cp, course.length)
        else:
            with torch.no_grad():
                mu = agent.actor(agent.norm(torch.as_tensor(obs))).numpy()
        obs, _, d = sim.map_step(np.clip(mu + rng.standard_normal(mu.shape).astype(np.float32) * std, -1, 1))
        obs = obs.copy()
        age += 1
        for i in np.flatnonzero(d):
            why = int(sim.ep_info[i, 2])
            if why == 2 or (args.stuck and why == 3):
                n_fall += 1
                cur = t // EVERY
                for a in (AGES if why == 2 else AGES_STUCK):
                    if a > age[i] - EVERY:
                        break
                    s = (cur - a // EVERY) % KEEP
                    st = to_start(buf[s, i], course)
                    if st is not None:
                        out.append(st.copy())  # 必须复制：buf 是环形缓冲区，之后会被覆盖
                        out_prog.append(prog[s, i])
            age[i] = 0
        if (t + 1) % 1000 == 0:
            print(f"  {t + 1}/{args.frames} 帧：掉坑 {n_fall} 次，收集 {len(out)} 个状态", flush=True)
    S = np.array(out)
    P = np.array(out_prog)
    # 去掉卡在实体里的（多半当时踩在下沉中的方块上，重置后方块回到原位）
    probe = Sim(1, Params())
    probe.load_map(course.md)
    ok = np.ones(len(S), bool)
    for j, st in enumerate(S):
        probe.set_state(usehull=float(st[F["usehull"]]))
        ok[j] = not probe.trace(st[:3], st[:3])["startsolid"]
    probe.close()
    print(f"  去掉卡在实体里的 {int((~ok).sum())} 个")
    S, P = S[ok], P[ok]
    # 自检：所记路线点必须就在附近（否则"前方路线点"观测全错，会把观测归一化统计搅乱）
    idx = np.clip(P // 8.0, 0, len(course.route) - 2).astype(int)
    dist = np.linalg.norm(S[:, :3] - course.route[idx, :3], axis=1)
    good = dist < 150
    print(f"  路线点自检：距离中位 {np.median(dist):.0f}，去掉偏离 >150 的 {int((~good).sum())} 个")
    if good.mean() < 0.9:
        raise SystemExit("路线点自检失败：超过 10% 的状态和路线对不上，不保存")
    S, P = S[good], P[good]
    if ranges:  # 专项模型负责的段内状态主模型用不上，去掉
        inz = np.zeros(len(P), bool)
        for lo, hi in ranges:
            inz |= (P >= lo / 100 * course.length) & (P < hi / 100 * course.length)
        print(f"  去掉专项负责段内的 {int(inz.sum())} 个")
        S, P = S[~inz], P[~inz]
    if len(S) > args.max:
        k = rng.choice(len(S), args.max, replace=False)
        S, P = S[k], P[k]
    starts = np.stack([S[:, F["x"]], S[:, F["y"]], S[:, F["z"]], S[:, F["vx"]], S[:, F["vy"]], S[:, F["vz"]],
                       S[:, F["yaw"]], S[:, F["onground"]], S[:, F["fuser2"]], S[:, F["oldjump"]],
                       np.clip(P // 8.0, 0, len(course.route) - 2), S[:, F["usehull"]]], axis=1).astype(np.float32)
    np.save(args.out, starts)
    hist = np.histogram(P / course.length * 100, bins=np.arange(0, 105, 5))[0]
    print(f"保存 {len(starts)} 个失败前状态到 {args.out}（来自 {n_fall} 次掉坑，{ck.get('steps', 0) / 1e6:.0f}M 步模型）")
    print("  按进度分布（每 5%）：" + " ".join(f"{b * 5}%:{h}" for b, h in enumerate(hist) if h))


if __name__ == "__main__":
    main()
