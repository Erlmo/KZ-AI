"""游戏 vs 模拟器逐帧对照：把游戏里某一局的实际输入放进模拟器，找出两边从哪一帧开始不一样。

数据（启动器勾"逐帧记录"后每局一份，在 NextClient 的 cstrike/addons/kzai/ 里）：
  dump_exe.csv     每帧 AI 决定前的状态（位置、速度、蹲、门观测…）
  applied_exe.csv  每条指令实际生效的按键 / 视角
  上一局、上上局… 依次是 dump_exe_1.csv / applied_exe_1.csv … _5

两种对比：
  1. 单步：每帧都把模拟器摆到游戏的状态，执行同一条指令，和游戏下一帧比。哪帧差了，就是那一帧的物理不一样（不累积）。
  2. 自由重放：从开头摆一次，之后模拟器自己往下跑，看偏差从哪帧开始变大（累积效果，看会不会也掉下去）。

用法：python compare_ingame.py cd_bhop [--run 0] [--from 帧] [--dir 目录]
"""
import argparse
import os

import numpy as np

from kzsim import Sim, Params
from mapenv import Course, MAPS

D = os.environ.get("KZAI_CS_DIR", r"D:\Games\Counter-Strike 1.6") + r"\cstrike\addons\kzai"
COLS = ["frame", "msec", "x", "y", "z", "vx", "vy", "vz", "yaw", "onground", "oldjump", "fuser2", "ducking", "induck",
        "ducktime", "oldduck", "view_ofs", "route_idx", "prog"]
C = {k: i for i, k in enumerate(COLS)}


def _segments(rows):
    """按帧号切成一局一局（开了"掉了自动重来"时几局写在同一个文件里，帧号从 0 重新开始）"""
    segs, cur, last = [], {}, None
    for f, v in rows:
        if last is not None and f < last:  # 帧号变小 = 新的一局（助跑阶段帧号一直是 0，取最后一条）
            segs.append(cur); cur = {}
        cur[f] = v; last = f
    if cur:
        segs.append(cur)
    return segs


def load(dirn, run, seg=None):
    suf = "" if run == 0 else f"_{run}"
    drows = []
    for line in open(os.path.join(dirn, f"dump_exe{suf}.csv"), encoding="ascii", errors="ignore"):
        r = line.strip().split(",")
        if len(r) < len(COLS) + 51:   # 游戏被关时最后一行可能只写了一半
            continue
        v = np.array([float(x) for x in r])
        drows.append((int(v[0]), v))
    arows = []
    for line in open(os.path.join(dirn, f"applied_exe{suf}.csv"), encoding="ascii", errors="ignore"):
        r = line.strip().split(",")
        if len(r) != 9:
            continue
        arows.append((int(r[0]), (int(r[1]), int(r[3]), float(r[5]))))  # 帧 → (msec, 实际按键, 实际 yaw)
    ds, cs = _segments(drows), _segments(arows)
    n = min(len(ds), len(cs))
    if n == 0:
        return {}, {}
    print(f"这个文件里有 {len(ds)} 局（" + "，".join(f"第 {k + 1} 局 {len(d)} 帧" for k, d in enumerate(ds)) + "）")
    if seg is None:
        seg = max(range(n), key=lambda k: len(ds[k]))  # 默认最长的一局
    else:
        seg -= 1
    print(f"对比第 {seg + 1} 局")
    return ds[seg], cs[seg]


def to_cmd(got):
    """按键位 → 模拟器指令（插件 ext_pm_move 里移动量已统一成每个键 400，物理时长 10 毫秒）"""
    fwd = (400.0 if got & 1 else 0.0) - (400.0 if got & 2 else 0.0)
    side = (400.0 if got & 8 else 0.0) - (400.0 if got & 4 else 0.0)
    btn = (2 if got & 16 else 0) | (4 if got & 32 else 0)
    return fwd, side, btn


def put(sim, g):
    sim.set_state(0, x=g[C["x"]], y=g[C["y"]], z=g[C["z"]], vx=g[C["vx"]], vy=g[C["vy"]], vz=g[C["vz"]],
                  onground=g[C["onground"]], oldjump=g[C["oldjump"]], fuser2=g[C["fuser2"]], ducking=g[C["ducking"]],
                  induck=g[C["induck"]], ducktime=g[C["ducktime"]], oldduck=g[C["oldduck"]], view_ofs=g[C["view_ofs"]],
                  usehull=1 if g[C["ducking"]] else 0)


def diff(q, g):
    dp = float(np.linalg.norm([q["x"] - g[C["x"]], q["y"] - g[C["y"]], q["z"] - g[C["z"]]]))
    dv = float(np.linalg.norm([q["vx"] - g[C["vx"]], q["vy"] - g[C["vy"]], q["vz"] - g[C["vz"]]]))
    return dp, dv


def fmt(f, g, q):
    return (f"帧 {f}: 进度 {g[C['prog']]:5.1f}%  游戏 ({g[C['x']]:.1f},{g[C['y']]:.1f},{g[C['z']]:.1f}) "
            f"v({g[C['vx']]:.0f},{g[C['vy']]:.0f},{g[C['vz']]:.0f}) 地{int(g[C['onground']])} 蹲{int(g[C['ducking']])}"
            f"  模拟器 ({q['x']:.1f},{q['y']:.1f},{q['z']:.1f}) v({q['vx']:.0f},{q['vy']:.0f},{q['vz']:.0f})"
            f" 地{int(q['onground'])} 蹲{int(q['ducking'])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("map")
    ap.add_argument("--run", type=int, default=0, help="0=最近一局，1=上一局 … 5")
    ap.add_argument("--from", dest="start", type=int, default=0, help="从第几帧开始对比")
    ap.add_argument("--dir", default=D)
    ap.add_argument("--seg", type=int, default=None, help="文件里的第几局（默认最长的一局）")
    a = ap.parse_args()
    dump, cmds = load(a.dir, a.run, a.seg)
    frames = sorted(f for f in cmds if f in dump and f + 1 in dump)
    frames = [f for f in frames if f >= a.start]
    if not frames:
        raise SystemExit("记录里没有能对比的帧（是不是没勾逐帧记录？）")
    f0, f1 = frames[0], frames[-1]
    print(f"{a.map}：对比帧 {f0}–{f1}（共 {len(frames)} 帧），最后进度 {dump[max(dump)][C['prog']]:.1f}")
    ms = np.array([cmds[f][0] for f in frames])
    print(f"指令原始时长：{dict(zip(*np.unique(ms, return_counts=True)))}（插件已统一按 10 毫秒算物理）")

    # 游戏里的掉落 / 传送：位置一帧跳超过 50
    for f in frames:
        g, h = dump[f], dump[f + 1]
        if np.linalg.norm(h[C["x"]:C["z"] + 1] - g[C["x"]:C["z"] + 1]) > 50:
            print(f"游戏里第 {f + 1} 帧被传送（掉了）：进度 {g[C['prog']]:.1f}% 从 ({g[C['x']]:.0f},{g[C['y']]:.0f},{g[C['z']]:.0f})")
            break

    m = MAPS[a.map]
    c = Course(m["bsp"], m["demo"])

    # ---- 1. 单步
    sim = Sim(1, Params()); sim.load_map(c.md); sim.reset_doors(0)
    bad = []
    for f in frames:
        _, got, yaw = cmds[f]
        put(sim, dump[f])
        fwd, side, btn = to_cmd(got)
        sim.cmd(0, yaw, fwd, side, btn, 10)
        q = sim.state(0)
        dp, dv = diff(q, dump[f + 1])
        if dp > 0.05 or dv > 0.5:
            bad.append((f, dp, dv, q))
    print(f"\n== 1. 单步对比：{len(bad)}/{len(frames)} 帧不一致（位置差 > 0.05 或速度差 > 0.5）")
    for f, dp, dv, q in bad[:25]:
        print(f"  位置差 {dp:6.2f} 速度差 {dv:6.1f}  " + fmt(f + 1, dump[f + 1], q))
    if len(bad) > 25:
        print(f"  …还有 {len(bad) - 25} 帧")

    # ---- 2. 自由重放
    sim2 = Sim(1, Params()); sim2.load_map(c.md); sim2.reset_doors(0)
    put(sim2, dump[f0])
    print(f"\n== 2. 自由重放（从第 {f0} 帧摆一次，之后模拟器自己跑）")
    worst, last_print = 0.0, -1000
    for f in frames:
        if f != f0 and f - 1 not in cmds:
            break
        _, got, yaw = cmds[f]
        fwd, side, btn = to_cmd(got)
        sim2.cmd(0, yaw, fwd, side, btn, 10)
        q = sim2.state(0)
        dp, _ = diff(q, dump[f + 1])
        if (dp > worst + 1 and dp > 0.5) or f - last_print >= 500:
            worst = max(worst, dp); last_print = f
            print(f"  差 {dp:7.2f}  " + fmt(f + 1, dump[f + 1], q))
        if dp > 100:
            print("  差距超过 100，停止")
            break


if __name__ == "__main__":
    main()
