"""用录像逐帧验证模拟器：把高手每一帧的指令喂给模拟器，和录像里真实游戏的位置/速度对比。

两种检查：
  单步：每帧都把模拟器状态设成录像上一帧的状态，只推进 1 帧，看误差（不累积，能精确定位哪类帧有问题）
  连续：从某帧开始连续跑 N 帧，看误差怎么累积
用法：python validate_demo.py demos/bkz_goldbhop_david38/bkz_goldbhop_david38_0127.61.dem maps/bkz_goldbhop/bkz_goldbhop.bsp
"""
import math
import sys

import numpy as np

from demo import IN_DUCK, IN_JUMP, parse
from kzsim import Params, Sim
from mapdata import MapData

JUMP_FUSER2 = 1315.789429


def load(demo_path):
    if demo_path.lower().endswith(".npz"):  # 12-17 没有录像的图：路标折线做成的假录像（nt2_wpdemo.py），字段同下
        z = np.load(demo_path, allow_pickle=True)
        return {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}
    if demo_path.lower().endswith(".srb"):  # simen.cn 服务器纪录回放
        import os
        from srb import load as load_srb
        return load_srb(demo_path, os.path.basename(demo_path)[:-4])
    hdr, _, rows, _ = parse(demo_path)
    play = [r for r in rows if r["seg"] != "LOADING"]
    n = len(play)
    org = np.array([r["org"] for r in play], np.float64)
    vel = np.array([r["vel"] for r in play], np.float64)
    og = np.array([r["onground"] for r in play]) > 0
    btn = np.array([r["buttons"] for r in play])
    msec = np.array([r["msec"] for r in play], np.float64)
    yaw = np.array([r["cmd_angles"][1] for r in play], np.float64)
    pitch = np.array([r["cmd_angles"][0] for r in play], np.float64)  # 俯仰（度，向下为正）
    fm = np.array([r["fmove"] for r in play], np.float64)
    sm = np.array([r["smove"] for r in play], np.float64)
    vh = np.array([r["viewheight"] for r in play], np.float64)
    # 估计 fuser2（体力计时器，录像里没有）：检测到起跳就设为 1315.79，之后每帧减去 msec
    fuser2 = np.zeros(n)
    f = 0.0
    for k in range(n):
        f = max(0.0, f - msec[k])
        if k > 0 and og[k - 1] and not og[k] and vel[k, 2] > 150:
            f = JUMP_FUSER2
        fuser2[k] = f
    return dict(n=n, org=org, vel=vel, og=og, btn=btn, msec=msec, yaw=yaw, pitch=pitch, fm=fm, sm=sm, vh=vh, fuser2=fuser2,
                map_name=hdr.map_name)


def mark_door_frames(D, md, window=8):
    """标出"在 bhop 方块上或刚离开方块 window 帧以内"的帧。

    这些帧里，方块的位置来自服务器同步（有网络延迟），录像里还有服务器对客户端预测的纠正，
    所以它们反映的是网络同步，不是纯移动物理，单独统计。
    """
    doors = [(e[5:8], e[8:11]) for e, lab in zip(md.ents, md.ent_info) if lab == "func_door"]
    near = np.zeros(D["n"], bool)
    for k in range(D["n"]):
        x, y, z = D["org"][k]
        feet = z - 36
        for mins, maxs in doors:
            if (x + 16 > mins[0] and x - 16 < maxs[0] and y + 16 > mins[1] and y - 16 < maxs[1]
                    and maxs[2] - 90 < feet < maxs[2] + 3):
                near[k] = True
                break
    out = near.copy()
    for k in np.flatnonzero(near):
        out[k:k + window + 1] = True
    D["door"] = out


def mark_ladder_frames(D, md):
    """标出玩家碰撞盒碰到梯子（func_ladder）包围盒的帧（梯子上的移动单独统计）。"""
    lad = getattr(md, "ladders", np.zeros((0, 10)))
    on = np.zeros(D["n"], bool)
    for L in lad:
        mn, mx = L[0:3], L[3:6]
        o = D["org"]
        on |= ((o[:, 0] + 16 > mn[0]) & (o[:, 0] - 16 < mx[0]) & (o[:, 1] + 16 > mn[1]) & (o[:, 1] - 16 < mx[1])
               & (o[:, 2] + 36 > mn[2]) & (o[:, 2] - 36 < mx[2]))
    D["ladder"] = on


def classify(D, k):
    """给第 k 帧（从 k-1 到 k）贴标签：(基本类型, 是否和蹲有关)。"""
    b, bp = D["btn"][k], D["btn"][k - 1]
    ducky = bool((b | bp) & IN_DUCK) or D["vh"][k] < 16.99 or D["vh"][k - 1] < 16.99
    if np.linalg.norm(D["org"][k] - D["org"][k - 1]) > 50:
        return "传送", ducky
    if "ladder" in D and (D["ladder"][k] or D["ladder"][k - 1]):
        return "梯子", ducky
    if "door" in D and (D["door"][k] or D["door"][k - 1]):
        return "bhop方块", ducky
    a, c = D["og"][k - 1], D["og"][k]
    if a and c:
        return "地面", ducky
    if a and not c:
        return "起跳", ducky
    if not a and c:
        return "落地", ducky
    return "空中", ducky


def label(D, k):
    base, ducky = classify(D, k)
    return ("蹲·" + base) if ducky and base not in ("传送",) else base


def duck_state_from_view(vh, duck_held_prev):
    """从录像的视角高度还原蹲的内部状态（PM_Duck 里 view_ofs 由这些状态唯一决定）。

    17 = 站着；12 = 完全蹲下；之间 = 地面下蹲过程中，用样条曲线反推已经蹲了多久。
    """
    st = {"oldduck": 1.0 if duck_held_prev else 0.0, "view_ofs": float(vh)}
    if abs(vh - 17) < 0.01 and duck_held_prev:
        # 视角还是 17 但按着蹲：这一帧刚按下（下蹲计时刚开始，视角还没动）
        st.update(usehull=0.0, ducking=0.0, induck=1.0, ducktime=1000.0)
    elif abs(vh - 17) < 0.01:
        st.update(usehull=0.0, ducking=0.0, induck=0.0, ducktime=0.0)
    elif abs(vh - 12) < 0.01:
        st.update(usehull=1.0, ducking=1.0, induck=0.0, ducktime=0.0)
    else:
        frac = (17 - vh) / 23.0  # view = (12-18)*frac + 17*(1-frac)
        lo, hi = 0.0, 1.0
        for _ in range(40):  # 解 3x²-2x³ = frac
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if 3 * mid * mid - 2 * mid ** 3 < frac else (lo, mid)
        t = lo * 0.4  # 已经蹲了多少秒
        st.update(usehull=0.0, ducking=0.0, induck=1.0, ducktime=(1 - t) * 1000)
    return st


def set_from_demo(sim, D, k, shift):
    o, v = D["org"][k], D["vel"][k]
    j = k + 1 - shift
    sim.set_state(x=o[0], y=o[1], z=o[2], vx=v[0], vy=v[1], vz=v[2], onground=1.0 if D["og"][k] else 0.0,
                  oldjump=1.0 if D["btn"][j - 1] & IN_JUMP else 0.0, fuser2=float(D["fuser2"][k]),
                  **duck_state_from_view(D["vh"][k], D["btn"][j - 1] & IN_DUCK))


def run_range(D):
    """按开始按钮到按结束按钮（use 键第一次和最后一次）之间的帧；之外有玩家死亡等不相关的画面。"""
    use = np.flatnonzero(D["btn"] & 32)
    return max(2, int(use[0])), int(use[-1])


def one_step(D, sim, shift):
    """shift=0：用第 k 帧的指令从 k-1 推到 k；shift=1：用第 k-1 帧的指令。"""
    errs, vel_errs, labels, view_errs = [], [], [], []
    a, b = run_range(D)
    for k in range(a, b + 1):
        lab = label(D, k)
        if lab == "传送":
            continue
        j = k - shift
        if "bhop方块" in lab:
            sim.reset_doors()  # 方块状态无法从录像复原，每帧复位门，避免影响后续帧
        set_from_demo(sim, D, k - 1, shift)
        sim.set_pitch(D["pitch"][j])  # 只影响梯子
        sim.cmd(0, D["yaw"][j], D["fm"][j], D["sm"][j], int(D["btn"][j]), D["msec"][j])
        st = sim.state()
        errs.append(np.linalg.norm(np.array([st["x"], st["y"], st["z"]]) - D["org"][k]))
        vel_errs.append(np.linalg.norm(np.array([st["vx"], st["vy"], st["vz"]]) - D["vel"][k]))
        view_errs.append(abs(st["view_ofs"] - D["vh"][k]))
        labels.append(lab)
    return np.array(errs), np.array(vel_errs), np.array(labels), np.array(view_errs)


def free_run(D, sim, start, frames, shift):
    set_from_demo(sim, D, start, shift)
    errs = []
    for k in range(start + 1, min(start + 1 + frames, D["n"])):
        j = k - shift
        sim.set_pitch(D["pitch"][j])  # 只影响梯子
        sim.cmd(0, D["yaw"][j], D["fm"][j], D["sm"][j], int(D["btn"][j]), D["msec"][j])
        st = sim.state()
        errs.append(np.linalg.norm(np.array([st["x"], st["y"], st["z"]]) - D["org"][k]))
    return np.array(errs)


def main(demo_path, map_path):
    D = load(demo_path)
    md = MapData(map_path)
    mark_door_frames(D, md)
    mark_ladder_frames(D, md)
    print(f"录像 {D['n']} 帧；地图 {md.summary()}")
    sim = Sim(1, Params(episode_frames=10 ** 9, auto_reset=0))
    sim.load_map(md)
    sim.reset()

    best = None
    for shift in (0, 1):
        e, ve, lab, vw = one_step(D, sim, shift)
        med = np.median(e)
        print(f"\n对齐方式 shift={shift}（{'同帧指令' if shift == 0 else '上一帧指令'}）：位置误差中位数 {med:.4f}，"
              f"<0.01 的比例 {np.mean(e < 0.01) * 100:.1f}%")
        if best is None or med < best[0]:
            best = (med, shift, e, ve, lab, vw)
    _, shift, e, ve, lab, vw = best
    print(f"\n== 采用 shift={shift}，按帧类型统计单步误差（单位：游戏单位）==")
    print(f"{'类型':10s} {'帧数':>6s} {'位置中位数':>10s} {'位置 p99':>10s} {'<0.01':>7s} {'视角高度一致':>10s}")
    for name in ("地面", "起跳", "空中", "落地", "蹲·地面", "蹲·起跳", "蹲·空中", "蹲·落地", "bhop方块", "蹲·bhop方块", "梯子", "蹲·梯子"):
        m = lab == name
        if m.sum() == 0:
            continue
        print(f"{name:10s} {m.sum():6d} {np.median(e[m]):10.4f} {np.percentile(e[m], 99):10.4f} "
              f"{np.mean(e[m] < 0.01) * 100:6.1f}% {np.mean(vw[m] < 0.01) * 100:9.1f}%")
    a, b = run_range(D)
    print(f"（只统计正式跑图的第 {a}–{b} 帧，共 {len(e)} 帧）")

    print("\n== 连续回放：从录像中不同位置开始，连续跑 100 帧（1 秒）的累积误差 ==")
    finals, finals_duck = [], []
    for start in range(a, b - 101, 50):
        labs = [label(D, k) for k in range(start + 1, start + 101)]
        if any(l in ("传送",) or "bhop方块" in l for l in labs):
            continue
        r = free_run(D, sim, start, 100, shift)
        (finals_duck if any(l.startswith("蹲") for l in labs) else finals).append(r[-1])
    for name, arr in (("不含蹲", finals), ("含蹲", finals_duck)):
        arr = np.array(arr)
        if len(arr):
            print(f"{name}：{len(arr)} 段，1 秒后误差中位数 {np.median(arr):.3f}，<1 单位的比例 "
                  f"{np.mean(arr < 1) * 100:.0f}%，最大 {arr.max():.2f}")
    return
    finals = []
    for start in range(100, D["n"] - 120, 50):
        if True:
            continue
        r = free_run(D, sim, start, 100, shift)
        finals.append(r[-1])
    finals = np.array(finals)
    if len(finals) == 0:
        print("没有找到不含蹲/传送/bhop 方块的完整 1 秒片段")
        return
    print(f"共 {len(finals)} 段（不含蹲/传送/bhop 方块）：1 秒后误差中位数 {np.median(finals):.3f}，"
          f"<1 单位的比例 {np.mean(finals < 1) * 100:.0f}%，最大 {finals.max():.2f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
