"""从本机的 CS 1.6 安装目录读取人物和手枪模型，转换成 3D 回放页能用的数据。

只在本机使用：输出放在 viewer/models/（贴图 PNG + cs_models.js），不要发布或分享这些文件。
用法：python export_models.py --cs "D:\\Games\\Counter-Strike 1.6" --player gign
"""
import argparse
import json
import os
import struct
import zlib

import numpy as np

from mdl import Model

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "viewer", "models")
PLAYER_SEQS = ["idle1", "crouch_idle", "walk", "run", "crouchrun", "jump",
               "ref_aim_onehanded", "crouch_aim_onehanded"]


def write_png(path, rgba):
    h, w, _ = rgba.shape
    raw = b"".join(b"\x00" + rgba[y].tobytes() for y in range(h))

    def chunk(t, data):
        c = struct.pack(">I", len(data)) + t + data
        return c + struct.pack(">I", zlib.crc32(t + data) & 0xFFFFFFFF)

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
    open(path, "wb").write(png)


def export_mesh(m, tag):
    """按贴图分组的三角形：顶点在所属骨骼的局部坐标里，网页里每帧用骨骼矩阵变换。"""
    tex_files = []
    for i, t in enumerate(m.textures):
        fn = f"{tag}_{i}.png"
        write_png(os.path.join(OUT_DIR, fn), m.texture_rgba(t))
        tex_files.append({"file": fn, "w": t["w"], "h": t["h"], "masked": bool(t["flags"] & 0x40)})
    groups = {}
    for mesh in m.meshes():
        ti = m.skinref[mesh["skinref"]] if m.skinref else mesh["skinref"]
        t = m.textures[ti]
        g = groups.setdefault(ti, {"tex": ti, "pos": [], "nrm": [], "uv": [], "bone": [], "nbone": []})
        for tri in mesh["tris"]:
            for (vi, ni, s, tt) in tri:
                g["pos"] += [round(float(x), 3) for x in mesh["verts"][vi]]
                g["nrm"] += [round(float(x), 3) for x in mesh["norms"][ni]]
                g["uv"] += [round(s / t["w"], 5), round(tt / t["h"], 5)]
                g["bone"].append(int(mesh["vbone"][vi]))
                g["nbone"].append(int(mesh["nbone"][ni]))
    return {"textures": tex_files, "groups": list(groups.values()),
            "bones": [{"name": b["name"], "parent": b["parent"]} for b in m.bones]}


def export_seq(m, name, all_blends=False):
    si = next(i for i, s in enumerate(m.seqs) if s["name"] == name)
    s = m.seqs[si]
    blends = range(s["numblends"]) if all_blends else [0]
    data = []
    for b in blends:
        frames = m.sequence_frames(si, b)
        data.append([[round(float(v), 4) for bone in fr for v in bone] for fr in frames])
    return {"fps": s["fps"], "numframes": s["numframes"], "blends": data,
            "blendstart": s["blendstart"][0], "blendend": s["blendend"][0],
            "linear": round(float(s["linear"][0]), 3)}  # 一个周期前进多少（用来让脚步和速度对上）


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cs", default=os.environ.get("KZAI_CS_DIR", r"D:\Games\Counter-Strike 1.6") + r"")
    ap.add_argument("--player", default="gign")
    ap.add_argument("--weapon", default="usp")
    args = ap.parse_args()
    md = os.path.join(args.cs, "cstrike", "models")
    os.makedirs(OUT_DIR, exist_ok=True)

    pl = Model(os.path.join(md, "player", args.player, f"{args.player}.mdl"))
    player = export_mesh(pl, f"player_{args.player}")
    player["seqs"] = {n: export_seq(pl, n, all_blends="aim" in n) for n in PLAYER_SEQS}

    pw = Model(os.path.join(md, f"p_{args.weapon}.mdl"))
    pweap = export_mesh(pw, f"p_{args.weapon}")
    pweap["seqs"] = {"idle": export_seq(pw, "idle")}

    vw = Model(os.path.join(md, f"v_{args.weapon}.mdl"))
    vweap = export_mesh(vw, f"v_{args.weapon}")
    idle = "idle_unsil" if any(s["name"] == "idle_unsil" for s in vw.seqs) else "idle"
    vweap["seqs"] = {"idle": export_seq(vw, idle)}

    out = os.path.join(OUT_DIR, "cs_models.js")
    with open(out, "w", encoding="utf-8") as f:
        f.write("// 由 export_models.py 从本机 CS 1.6 安装目录生成，仅供本地查看，不要分发\n")
        f.write("window.CS_MODELS = ")
        json.dump({"player": player, "pweapon": pweap, "vweapon": vweap, "playerName": args.player},
                  f, separators=(",", ":"))
        f.write(";\n")
    print(f"人物 {args.player}：{sum(len(g['bone']) for g in player['groups']) // 3} 个三角形，"
          f"{len(player['textures'])} 张贴图，动作 {list(player['seqs'])}")
    print(f"p_{args.weapon}：{sum(len(g['bone']) for g in pweap['groups']) // 3} 个三角形；"
          f"v_{args.weapon}：{sum(len(g['bone']) for g in vweap['groups']) // 3} 个三角形（动作 {idle}）")
    print(f"→ {out}（{os.path.getsize(out) / 1024:.0f} KB）")


if __name__ == "__main__":
    main()
