"""把某张图的专用模型导出给游戏里的 kzai 插件（插件按地图名找 policy_<地图>.bin，找到就不用 policy.bin/接力）。

输出到 <CS>/cstrike/addons/kzai/：
  policy_<地图>.bin   观测归一化 + 策略网络 + 俯视头（格式同 export_kzai.py，"KZP1"）
  route_<地图>.bin    参考路线 + 起点开局状态（"KZR1"）
  doors_<地图>.bin    会沉的方块（func_door，顺序同模拟器）："KZD1" + n + n*(int 模型号, mins3, maxs3, movedir3, movedist)
  limits_<地图>.txt   yaw_jerk / yaw_lp / stall（和训练时一致）
用法：KZ_MAP=kzbr_underground KZ_YAW_JERK=2.0 KZ_YAW_LP=0.4 python export_kzai_map.py runs/ugz_best.pt
      KZ_MAP=cd_bhop ... python export_kzai_map.py runs/cd_r15/last.pt --relay runs/cdA2/last.pt 53 65.5 --relay runs/cdB5/last.pt 93 100.1
      （接力模型写成 policy_<地图>_2.bin + policy_<地图>_2.txt …）
"""
import os
import struct
import sys

import numpy as np

import bsp
from eval_spots import load
from export_kzai import write_policy
from kzsim import Params, STALL_FRAMES
from mapdata import ENT_DOOR
from mapenv import Course, MAPS


def main():
    args = sys.argv[1:]
    relays = []
    while "--relay" in args:
        i = args.index("--relay")
        relays.append((args[i + 1], float(args[i + 2]), float(args[i + 3])))
        del args[i:i + 4]
    ck = args[0]
    cs = args[1] if len(args) > 1 else os.environ.get("KZAI_CS_DIR", r"D:\Games\Counter-Strike 1.6") + r""
    name = os.environ.get("KZ_MAP", "kzbr_underground")
    out = os.path.join(cs, "cstrike", "addons", "kzai")
    os.makedirs(out, exist_ok=True)
    agent, info = load(ck)
    write_policy(os.path.join(out, f"policy_{name}.bin"), agent)
    for k in range(2, 26):   # 插件 MAX_RELAY 12-17 起是 24（12-16 是 12）（kzai.cpp / kzai_brain.h）
        for ext in (".bin", ".txt"):
            q = os.path.join(out, f"policy_{name}_{k}{ext}")
            if os.path.exists(q):
                os.remove(q)
    for k, (path, lo, hi) in enumerate(relays, start=2):
        a2, info2 = load(path)
        write_policy(os.path.join(out, f"policy_{name}_{k}.bin"), a2)
        with open(os.path.join(out, f"policy_{name}_{k}.txt"), "w") as f:
            f.write(f"{lo} {hi}\n")
        print(f"  接力：路线 {lo}%–{hi}% 用 {path} → policy_{name}_{k}.bin")
    with open(os.path.join(out, f"model_{name}.txt"), "w", encoding="utf-8") as f:
        f.write(f"{ck}  {info.get('steps', 0) / 1e6:.0f}M steps" + "".join(f" + {p} {lo}-{hi}%" for p, lo, hi in relays) + "\n")
    m = MAPS[name]
    c = Course(m["bsp"], m["demo"])
    with open(os.path.join(out, f"route_{name}.bin"), "wb") as f:
        f.write(b"KZR1")
        f.write(struct.pack("<i", len(c.route)))
        f.write(c.route.astype(np.float32).tobytes())
        f.write(c.starts[0].astype(np.float32).tobytes())
        P = np.asarray(getattr(c, "portals", np.zeros((0, 4))), np.int32).reshape(-1, 4)
        if len(P):  # 12-13：传送门（插件据此把换关传送和掉坑分开）
            # 落点改成离传送目的地最近的路线点（c.portals 的落点列有时落在来源一侧）
            T = c.md.tele
            P = P.copy()
            for q in range(len(P)):
                dest = T[P[q, 0], 6:9] + np.array([0, 0, 37.0])
                lo = int(P[q, 1]); hi = min(len(c.route) - 1, lo + 300)
                P[q, 3] = lo + int(np.argmin(np.linalg.norm(c.route[lo:hi, :3] - dest, axis=1)))
                print(f"    传送门 {q}: 来源点 {P[q, 1]}–{P[q, 2]} → 落点 {P[q, 3]}，离目的地 {np.linalg.norm(c.route[P[q, 3], :3] - dest):.0f}")
            f.write(b"KZT1")
            f.write(struct.pack("<i", len(P)))
            f.write(P.tobytes())
            print(f"  传送门 {len(P)} 个")
    # 方块：按 mapdata 加实体的顺序，func_door 和 ents 里的 ENT_DOOR 行一一对应
    b = bsp.BSP(m["bsp"])
    from mapdata import OPEN_DOORS   # 12-15：按钮闸门训练里当作已打开、不进 ents（同 mapdata），这里也跳过
    door_models = [e["model"] for e in b.entities if e.get("classname") == "func_door" and b.model_of_entity(e) is not None
                   and e.get("targetname") not in OPEN_DOORS.get(name, ())]
    rows = [r for r in c.md.ents if int(r[0]) == ENT_DOOR]
    assert len(rows) == len(door_models), (len(rows), len(door_models))
    with open(os.path.join(out, f"doors_{name}.bin"), "wb") as f:
        f.write(b"KZD1")
        f.write(struct.pack("<i", len(rows)))
        for mdl, r in zip(door_models, rows):
            f.write(struct.pack("<i", int(mdl.lstrip("*"))))
            f.write(np.concatenate([r[5:8], r[8:11], r[11:14], r[14:15]]).astype(np.float32).tobytes())
    # 梯子俯仰（12-13）：插件在梯子上用训练时每个梯子的俯仰（同 kzsim.Sim.load_map）
    import kzsim as _kz
    lp = os.path.join(out, f"ladders_{name}.bin")
    lad = getattr(c.md, "ladders", None)
    if lad is not None and len(lad) and _kz.ladders_enabled(c.md.name):
        lad = np.asarray(lad, np.float32).reshape(len(lad), -1)
        pe = _kz.ladder_pitches(len(lad), name)
        pit = np.array(pe if pe is not None else [0.0] * len(lad), np.float32)
        pit[pit == 0] = _kz.ladder_pitch_deg(name)
        if True:   # 12-17：俯仰全 0 也要导出（hfr/4floors 训练时梯子上平视；没这个文件插件会用俯视头的俯仰，爬梯子和模拟器不一样）
            with open(lp, "wb") as f:
                f.write(b"KZL1"); f.write(struct.pack("<i", len(lad)))
                for r, q in zip(lad, pit):
                    f.write(np.concatenate([r[0:6], [q]]).astype(np.float32).tobytes())
            print(f"  梯子 {len(lad)} 个，俯仰 {pit.astype(int).tolist()}")
    elif os.path.exists(lp):
        os.remove(lp)
    p = Params()
    with open(os.path.join(out, f"limits_{name}.txt"), "w") as f:
        f.write(f"yaw_jerk {p.yaw_jerk}\nyaw_lp {p.yaw_lp}\nstall {STALL_FRAMES.get(name, 150)}\n")
        if p.door_delay > 0: f.write(f"door_delay {p.door_delay}\n")
        if MAPS.get(name, {}).get("prefix_demo") and os.environ.get("KZ_PLAT_START", "") == "1": f.write("timer_pass 1\n")
        tp_ = MAPS.get(name, {}).get("timer_press")   # 12-16：开跑前先走到这里站着按计时按钮（高手录像按的位置），再去助跑点
        if tp_ and os.environ.get("KZ_PLAT_START", "") != "1": f.write(f"press_x {tp_[0]}\npress_y {tp_[1]}\npress_z {tp_[2]}\n")   # 计时按钮在路线上（synergy 开局：高台跳下去路过计时按钮按 E），插件开跑不按 E、路过时转头按
        if os.environ.get("KZ_ACT_NOISE"): f.write(f"act_noise {float(os.environ['KZ_ACT_NOISE'])}\n")  # 12-13：插件动作加噪声（同评估 log_std×0.3）  # 插件按这个让方块延迟下沉（同模拟器）
    print(f"导出 {ck}（{info.get('steps', 0) / 1e6:.0f}M 步）→ {out}")
    print(f"  路线 {len(c.route)} 点，方块 {len(rows)} 个，yaw_jerk {p.yaw_jerk} yaw_lp {p.yaw_lp} stall {STALL_FRAMES.get(name, 150)}")
    print("  开局：", np.round(c.starts[0], 2).tolist())


if __name__ == "__main__":
    main()
