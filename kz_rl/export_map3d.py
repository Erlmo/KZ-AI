"""导出 3D 回放需要的数据（每张图一个目录 viewer/maps/<地图名>/）：
  map3d.js     —— 地图三角面（世界 + 每个 bhop 方块单独一块，可以按下沉距离移动）
  demo_run.js  —— 高手录像从开始到结束的逐帧状态（位置、速度、视角、按键）
  maptex/      —— 贴图和光照图集
并更新 viewer/maps/index.json（回放页面的地图下拉框）。

坐标保持 GoldSrc 的 z 向上，网页里再转换。
用法：python export_map3d.py [--map maps/x/x.bsp --demo demos/y/y.dem]（默认 bkz_goldbhop）
"""
import argparse
import json
import os
import re
import struct

import numpy as np

from demo import IN_BACK, IN_DUCK, IN_FORWARD, IN_JUMP, IN_MOVELEFT, IN_MOVERIGHT
from export_models import write_png
from mapdata import MapData
from mapenv import DEFAULT_DEMO, DEFAULT_MAP, find_run, load_route_demo
from validate_demo import load as load_demo

HERE = os.path.dirname(os.path.abspath(__file__))
SKIP = ("sky", "aaatrigger", "clip", "origin", "null", "hint", "skip", "bevel")


def export_textures(b, out_dir):
    """把嵌在 BSP 里的贴图（miptex 第 0 级 + 调色板）存成 PNG，返回 {名字: (文件, 宽, 高)}。"""
    os.makedirs(out_dir, exist_ok=True)
    tex = b.lumps["textures"]
    n = struct.unpack_from("<i", tex, 0)[0]
    out = {}
    for i in range(n):
        ofs = struct.unpack_from("<i", tex, 4 + i * 4)[0]
        if ofs < 0:
            continue
        name = tex[ofs:ofs + 16].split(b"\x00", 1)[0].decode("latin-1").lower()
        w, h = struct.unpack_from("<II", tex, ofs + 16)
        mips = struct.unpack_from("<4I", tex, ofs + 24)
        if mips[0] == 0:
            continue  # 贴图在外部 .wad 里（这张图没有）
        idx = np.frombuffer(tex, np.uint8, w * h, ofs + mips[0])
        pal_ofs = ofs + mips[3] + (w // 8) * (h // 8) + 2
        pal = np.frombuffer(tex, np.uint8, 768, pal_ofs).reshape(256, 3)
        rgba = np.zeros((w * h, 4), np.uint8)
        rgba[:, :3] = pal[idx]
        rgba[:, 3] = 255
        if name.startswith("{"):
            rgba[idx == 255, 3] = 0
        fn = "".join(c if c.isalnum() else "_" for c in name) + ".png"
        write_png(os.path.join(out_dir, fn), rgba.reshape(h, w, 4))
        out[name] = (fn, w, h)
    return out


class LightmapAtlas:
    """把每个面的光照贴图（GoldSrc：每 16 个贴图单位一个光照点，RGB）拼进一张大图集。

    算法与 GoldSrc 的 CalcSurfaceExtents / BuildLightMap 一致：
      s = 点·vecs[0] + 偏移；texturemins = floor(min s / 16) * 16；尺寸 = ceil(max/16) - floor(min/16) + 1
      顶点的光照坐标 = (s - texturemins + 8) / 16 （+8 取光照点中心）
    每块四周留 1 像素，复制边缘像素，避免线性过滤时串色。
    """

    def __init__(self, b, size=2048):
        self.b = b
        self.size = size
        self.img = np.zeros((size, size, 4), np.uint8)
        self.img[..., 3] = 255
        self.x = self.y = self.row_h = 0
        self.light = b.lumps["lighting"]
        self.full = self._alloc(1, 1, np.full((1, 1, 3), 255, np.uint8))  # 没有光照数据的面用纯白（全亮）

    def _alloc(self, w, h, rgb):
        pw, ph = w + 2, h + 2
        if self.x + pw > self.size:
            self.x, self.y, self.row_h = 0, self.y + self.row_h, 0
        if self.y + ph > self.size:
            raise RuntimeError("光照图集放不下，调大 size")
        x0, y0 = self.x + 1, self.y + 1
        block = np.pad(rgb, ((1, 1), (1, 1), (0, 0)), mode="edge")
        self.img[self.y:self.y + ph, self.x:self.x + pw, :3] = block
        self.x += pw
        self.row_h = max(self.row_h, ph)
        return x0, y0

    def face_uv2(self, fi, pts, sv, tv):
        f = self.b.faces[fi]
        ss = pts @ sv[:3] + sv[3]
        ts = pts @ tv[:3] + tv[3]
        if f["lightofs"] < 0 or f["styles"][0] == 255:
            x0, y0 = self.full
            return [((x0 + 0.5) / self.size, (y0 + 0.5) / self.size)] * len(pts)
        smin, tmin = np.floor(ss.min() / 16), np.floor(ts.min() / 16)
        w = int(np.ceil(ss.max() / 16) - smin) + 1
        h = int(np.ceil(ts.max() / 16) - tmin) + 1
        n = w * h * 3
        raw = np.frombuffer(self.light, np.uint8, n, int(f["lightofs"])).reshape(h, w, 3)
        x0, y0 = self._alloc(w, h, raw)
        return [((x0 + (s - smin * 16 + 8) / 16) / self.size, (y0 + (t - tmin * 16 + 8) / 16) / self.size)
                for s, t in zip(ss, ts)]


def mesh_of_model(b, model, textures, atlas):
    """按贴图分组的三角形，带贴图坐标 uv（贴图宽高的倍数）和光照图集坐标 uv2。"""
    groups = {}
    for fi in range(model.firstface, model.firstface + model.numfaces):
        name = b.face_texture(fi)
        if any(name.startswith(s) for s in SKIP):
            continue
        pts, n = b.face_polygon(fi)
        if len(pts) < 3:
            continue
        ti = b.texinfo[b.faces[fi]["texinfo"]]
        sv, tv = ti["vecs"][0], ti["vecs"][1]
        fn, w, h = textures.get(name, (None, 64, 64))
        uv2 = atlas.face_uv2(fi, pts, sv, tv)
        g = groups.setdefault(name, {"tex": fn, "name": name, "pos": [], "nrm": [], "uv": [], "uv2": []})
        for k in range(1, len(pts) - 1):
            for j in (0, k, k + 1):
                p = pts[j]
                g["pos"] += [round(float(v), 2) for v in p]
                g["nrm"] += [round(float(v), 3) for v in n]
                g["uv"] += [round(float((p @ sv[:3] + sv[3]) / w), 4), round(float((p @ tv[:3] + tv[3]) / h), 4)]
                g["uv2"] += [round(float(uv2[j][0]), 6), round(float(uv2[j][1]), 6)]
    return {"groups": list(groups.values())}


def demo_keys(b):
    return ((1 if b & IN_FORWARD else 0) | (2 if b & IN_BACK else 0) | (4 if b & IN_MOVELEFT else 0)
            | (8 if b & IN_MOVERIGHT else 0) | (16 if b & IN_JUMP else 0) | (32 if b & IN_DUCK else 0))


def demo_label(path):
    """录像文件名 → 显示名，如 cg_coldbhop_v2_akkuratist_0054.47.dem → ('akkuratist', '0:54.47')。"""
    m = re.match(r".*_([^_]+)_(\d\d)(\d\d)\.(\d\d)\.dem$", os.path.basename(path))
    if not m:
        return os.path.splitext(os.path.basename(path))[0], ""
    mm, ss, cc = int(m.group(2)), m.group(3), m.group(4)
    return m.group(1), f"{mm}:{ss}.{cc}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default=DEFAULT_MAP)
    ap.add_argument("--demo", default=DEFAULT_DEMO)
    args = ap.parse_args()
    map_name = os.path.splitext(os.path.basename(args.map))[0]
    out_dir = os.path.join(HERE, "viewer", "maps", map_name)
    os.makedirs(out_dir, exist_ok=True)
    md = MapData(args.map)
    b = md.bsp
    textures = export_textures(b, os.path.join(out_dir, "maptex"))
    atlas = LightmapAtlas(b)
    world = mesh_of_model(b, md.ent_models[0], textures, atlas)
    doors, statics, breaks = [], [], []
    for model, label, row in zip(md.ent_models, md.ent_info, md.ents):
        if label == "func_door":
            doors.append({"mesh": mesh_of_model(b, model, textures, atlas), "dir": [float(v) for v in row[11:14]]})
        elif label == "func_breakable":   # 能开枪打碎的玻璃：回放时按每帧的打碎状态显示/隐藏
            breaks.append(mesh_of_model(b, model, textures, atlas))
        elif label != "world":
            statics.append(mesh_of_model(b, model, textures, atlas))
    used_h = atlas.y + atlas.row_h
    write_png(os.path.join(out_dir, "maptex", "_lightmap.png"), atlas.img)
    print(f"光照图集：{atlas.size}×{atlas.size}，用了 {used_h} 行（{used_h / atlas.size * 100:.0f}%）")
    missing = sorted({b.face_texture(fi) for fi in range(len(b.faces))} - set(textures)
                     - {n for n in {b.face_texture(fi) for fi in range(len(b.faces))} if any(n.startswith(s) for s in SKIP)})
    if missing:
        print(f"注意：{len(missing)} 张贴图不在 BSP 里（在外部 .wad），这些面显示为灰色：{missing[:10]}")
    out = os.path.join(out_dir, "map3d.js")
    with open(out, "w", encoding="utf-8") as f:
        f.write("window.MAP3D = ")
        json.dump({"world": world, "statics": statics, "doors": doors, "breaks": breaks}, f, separators=(",", ":"))
        f.write(";\n")
    count = lambda m: sum(len(g["pos"]) // 9 for g in m["groups"])
    tris = count(world) + sum(count(d["mesh"]) for d in doors) + sum(count(s) for s in statics)
    print(f"贴图：{len(textures)} 张 → {out_dir}/maptex/")
    print(f"地图：{tris} 个三角形，{len(doors)} 个 bhop 方块 → {out}（{os.path.getsize(out) / 1024:.0f} KB）")

    if args.demo:
        D = load_route_demo(args.demo, args.map)
        k0, k1 = find_run(D)
        # 用 load_route_demo 的结果（剪掉重来片段的地图，帧号和原始录像不一样）
        frames = []
        for k in range(k0, k1 + 1):
            frames.append([*(round(float(v), 2) for v in D["org"][k]), *(round(float(v), 1) for v in D["vel"][k]),
                           round(float(np.radians(D["yaw"][k])), 4), round(float(D["pitch"][k]), 1),
                           1 if D["og"][k] else 0, demo_keys(int(D["btn"][k])), round(float(D["vh"][k]), 1)])
        player, rec = demo_label(args.demo)
        # 高手打碎每块玻璃的帧（相对开始帧）：逐帧按录像状态重置后用录像指令推进，玻璃血量 <= 0 的第一帧
        break_frames = []
        if md.breaks_info:
            from bc import set_demo_state
            from kzsim import Params, Sim
            sim = Sim(1, Params(episode_frames=1e9, auto_reset=0))
            sim.load_map(md)
            break_frames = [None] * len(md.breaks_info)
            for k in range(k0 + 1, k1 + 1):
                set_demo_state(sim, D, k - 1)
                sim.cmd(0, float(D["yaw"][k]), float(D["fm"][k]), float(D["sm"][k]), int(D["btn"][k]), float(D["msec"][k]))
                for j, hp in enumerate(sim.break_hp()):
                    if hp <= 0 and break_frames[j] is None:
                        break_frames[j] = k - k0
            sim.close()
            print(f"高手打碎玻璃的时刻（秒）：{[None if f is None else f / 100 for f in break_frames]}")
    else:
        break_frames = []
        # 没有录像（练习图）：在出生点站 1 秒，只为了让网页能打开这张图
        sp = next(e for e in b.entities if e.get("classname") == "info_player_start")
        o = [float(v) for v in sp["origin"].split()]
        yaw = float(sp.get("angles", "0 0 0").split()[1])
        frames = [[o[0], o[1], o[2] + 36, 0, 0, 0, round(float(np.radians(yaw)), 4), 0, 1, 0, 17.0]] * 100
        player, rec = "（无录像）", ""
    out = os.path.join(out_dir, "demo_run.js")
    with open(out, "w", encoding="utf-8") as f:
        f.write("window.DEMO_RUN = ")
        json.dump({"name": f"{player} {rec}".strip(), "player": player, "record": rec, "frames": frames, "break_frames": break_frames},
                  f, separators=(",", ":"))
        f.write(";\n")
    print(f"高手录像：{len(frames)} 帧 → {out}（{os.path.getsize(out) / 1024:.0f} KB）")

    # 地图列表（回放页面的地图下拉框）
    idx_path = os.path.join(HERE, "viewer", "maps", "index.json")
    try:
        idx = json.load(open(idx_path, encoding="utf-8"))
    except Exception:
        idx = []
    old_trained = {e["map"]: e.get("trained", False) for e in idx}
    idx = [e for e in idx if e["map"] != map_name]
    idx.append({"map": map_name, "demo": f"{player} {rec}".strip(), "seconds": round(len(frames) / 100, 2),
                "doors": len(doors), "trained": old_trained.get(map_name, False)})
    idx.sort(key=lambda e: e["map"])
    with open(idx_path, "w", encoding="utf-8") as f:
        json.dump(idx, f, ensure_ascii=False, indent=1)
    print(f"地图列表：{[e['map'] for e in idx]} → {idx_path}")


if __name__ == "__main__":
    main()
