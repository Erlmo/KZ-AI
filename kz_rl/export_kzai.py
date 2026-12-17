"""把训练好的 AI 导出给游戏里的 Metamod 插件（kzai_plugin）用。

输出到 <CS>/cstrike/addons/kzai/：
  policy.bin            观测归一化 + 策略网络（48→256→256→5，tanh）+ 俯视头（48→64→64→1）
  route_<地图>.bin      参考路线（每 8 单位一个点：x y z s）+ 起点开局状态
格式：小端；policy.bin = "KZP1" + 各层 [rows, cols, W(行优先), b]；route = "KZR1" + n + n*4 float + 12 float 开局
用法：python export_kzai.py runs/rls2/last.pt ["D:\\Games\\Counter-Strike 1.6"]
      python export_kzai.py runs/pas4/last.pt --relay runs/climbB/last.pt 53.44 60.74 --relay runs/boardA/last.pt 78.7 87.5
      （攀岩段、长条板子换专项模型接力；可以给多个 --relay）
注意：路线默认是拼接路线（攀岩段用世界纪录线路，见 mapenv.SPLICES）；导出只在 rls2 等老模型时用 KZ_ROUTE=david。
"""
import os
import struct
import sys

import numpy as np
import torch

from eval_spots import load
from mapenv import Course


def lin(f, layer):
    w = layer.weight.detach().cpu().numpy().astype(np.float32)
    b = layer.bias.detach().cpu().numpy().astype(np.float32)
    f.write(struct.pack("<ii", *w.shape))
    f.write(w.tobytes())
    f.write(b.tobytes())


def write_policy(path, agent):
    with open(path, "wb") as f:
        f.write(b"KZP1")
        mean = agent.norm.mean.cpu().numpy().astype(np.float32)
        std = np.sqrt(agent.norm.var.cpu().numpy() + 1e-8).astype(np.float32)
        f.write(struct.pack("<i", len(mean)))
        f.write(mean.tobytes())
        f.write(std.tobytes())
        for layer in (agent.actor[0], agent.actor[2], agent.actor[4]):
            lin(f, layer)
        for layer in (agent.pitch[0], agent.pitch[2], agent.pitch[4]):
            lin(f, layer)


def main():
    # 可选：--relay 专项模型.pt 起% 止%（如攀岩段 runs/climbB/last.pt 53.5 60.8），插件在这段路线进度内改用专项模型
    args = sys.argv[1:]
    relays = []  # 可以给多个 --relay：依次写成 policy2、policy3 …
    while "--relay" in args:
        i = args.index("--relay")
        relays.append((args[i + 1], float(args[i + 2]), float(args[i + 3])))
        del args[i:i + 4]
    ck = args[0]
    cs = args[1] if len(args) > 1 else os.environ.get("KZAI_CS_DIR", r"D:\Games\Counter-Strike 1.6") + r""
    out = os.path.join(cs, "cstrike", "addons", "kzai")
    os.makedirs(out, exist_ok=True)
    agent, info = load(ck)
    write_policy(os.path.join(out, "policy.bin"), agent)
    for k in range(2, 6):  # 先清掉旧的接力文件
        for ext in (".bin", ".txt"):
            if os.path.exists(os.path.join(out, f"policy{k}{ext}")):
                os.remove(os.path.join(out, f"policy{k}{ext}"))
    for k, (path, lo, hi) in enumerate(relays, start=2):
        a2, info2 = load(path)
        write_policy(os.path.join(out, f"policy{k}.bin"), a2)
        with open(os.path.join(out, f"policy{k}.txt"), "w") as f:
            f.write(f"{lo} {hi}\n")
        print(f"接力：路线 {lo}%–{hi}% 用 {path}（{info2.get('steps', 0) / 1e6:.0f}M 步）→ policy{k}.bin")
    c = Course()
    name = os.path.splitext(os.path.basename(c.md.path if hasattr(c.md, "path") else "bkz_goldbhop"))[0]
    name = "bkz_goldbhop" if not name or name == "bkz_goldbhop" else name
    with open(os.path.join(out, f"route_{name}.bin"), "wb") as f:
        f.write(b"KZR1")
        f.write(struct.pack("<i", len(c.route)))
        f.write(c.route.astype(np.float32).tobytes())
        f.write(c.starts[0].astype(np.float32).tobytes())  # x y z vx vy vz yaw onground fuser2 oldjump route_idx ducked
    # 手的物理限制（和训练时的 KZ_YAW_JERK 一致，插件读 limits.txt）
    from kzsim import Params
    jerk = Params().yaw_jerk
    with open(os.path.join(out, "limits.txt"), "w") as f:
        f.write(f"yaw_jerk {jerk}\n")
    print(f"手的物理限制：每帧转角变化 ≤ {jerk}°" if jerk > 0 else "手的物理限制：关")
    with open(os.path.join(out, "model.txt"), "w", encoding="utf-8") as f:
        f.write(f"{ck}  {info.get('steps', 0) / 1e6:.1f}M steps\n")
        for path, lo, hi in relays:
            f.write(f"relay {path}  {lo}%-{hi}%\n")
        f.write(f"route: {'spliced (climb = world record line)' if c.spliced else 'david38'}\n")
    print(f"导出 {ck}（{info.get('steps', 0) / 1e6:.0f}M 步）→ {out}；路线 {len(c.route)} 点，地图 {name}")
    print("开局：", np.round(c.starts[0], 2).tolist())


if __name__ == "__main__":
    main()
