"""GoldSrc BSP（版本 30）读取：碰撞用的 planes / clipnodes / models，显示用的 faces，以及实体列表。

参考 Quake / Half-Life 的 bspfile.h。这里只读数据，不执行地图里的任何东西。
用法：python bsp.py maps/bkz_goldbhop/bkz_goldbhop.bsp
"""
import re
import struct
import sys
from dataclasses import dataclass

import numpy as np

LUMPS = ["entities", "planes", "textures", "vertexes", "visibility", "nodes", "texinfo", "faces",
         "lighting", "clipnodes", "leafs", "marksurfaces", "edges", "surfedges", "models"]

# 碰撞盒（hull）：0=点，1=站立 32x32x72，2=大型，3=蹲下 32x32x36
HULL_MINS = [(0, 0, 0), (-16, -16, -36), (-32, -32, -32), (-16, -16, -18)]
HULL_MAXS = [(0, 0, 0), (16, 16, 36), (32, 32, 32), (16, 16, 18)]

CONTENTS = {-1: "empty", -2: "solid", -3: "water", -4: "slime", -5: "lava", -6: "sky", -15: "ladder"}


@dataclass
class Model:
    mins: tuple
    maxs: tuple
    origin: tuple
    headnode: tuple  # [0]=nodes（hull 0），[1..3]=clipnodes
    firstface: int
    numfaces: int


class BSP:
    def __init__(self, path):
        self.path = path
        data = open(path, "rb").read()
        self.version = struct.unpack_from("<i", data, 0)[0]
        if self.version != 30:
            raise ValueError(f"不是 GoldSrc BSP（版本 {self.version}，应为 30）")
        self.lumps = {}
        for i, name in enumerate(LUMPS):
            ofs, ln = struct.unpack_from("<ii", data, 4 + i * 8)
            if ofs < 0 or ln < 0 or ofs + ln > len(data):
                raise ValueError(f"lump {name} 越界")
            self.lumps[name] = data[ofs:ofs + ln]

        self.planes = np.frombuffer(self.lumps["planes"], dtype=np.dtype(
            [("normal", "<f4", 3), ("dist", "<f4"), ("type", "<i4")]))
        self.clipnodes = np.frombuffer(self.lumps["clipnodes"], dtype=np.dtype(
            [("planenum", "<i4"), ("children", "<i2", 2)]))
        # hull 0（点碰撞，子弹用）：nodes 的子节点 < 0 时是叶子 -(c+1)，叶子的 contents 决定是否实心
        self.nodes = np.frombuffer(self.lumps["nodes"], dtype=np.dtype(
            [("planenum", "<i4"), ("children", "<i2", 2), ("mins", "<i2", 3), ("maxs", "<i2", 3),
             ("firstface", "<u2"), ("numfaces", "<u2")]))
        self.leafs = np.frombuffer(self.lumps["leafs"], dtype=np.dtype(
            [("contents", "<i4"), ("visofs", "<i4"), ("mins", "<i2", 3), ("maxs", "<i2", 3),
             ("firstmark", "<u2"), ("nummark", "<u2"), ("ambient", "u1", 4)]))
        self.vertexes = np.frombuffer(self.lumps["vertexes"], dtype="<f4").reshape(-1, 3)
        self.edges = np.frombuffer(self.lumps["edges"], dtype="<u2").reshape(-1, 2)
        self.surfedges = np.frombuffer(self.lumps["surfedges"], dtype="<i4")
        self.faces = np.frombuffer(self.lumps["faces"], dtype=np.dtype(
            [("planenum", "<u2"), ("side", "<u2"), ("firstedge", "<i4"), ("numedges", "<u2"),
             ("texinfo", "<u2"), ("styles", "u1", 4), ("lightofs", "<i4")]))
        m = np.frombuffer(self.lumps["models"], dtype=np.dtype(
            [("mins", "<f4", 3), ("maxs", "<f4", 3), ("origin", "<f4", 3), ("headnode", "<i4", 4),
             ("visleafs", "<i4"), ("firstface", "<i4"), ("numfaces", "<i4")]))
        self.models = [Model(tuple(r["mins"]), tuple(r["maxs"]), tuple(r["origin"]), tuple(r["headnode"]),
                             int(r["firstface"]), int(r["numfaces"])) for r in m]
        self.entities = parse_entities(self.lumps["entities"])
        # 贴图名（贴图数据本身通常在游戏的 .wad 里，这里只用名字决定颜色、过滤天空和触发器）
        tex = self.lumps["textures"]
        names = []
        if len(tex) >= 4:
            n = struct.unpack_from("<i", tex, 0)[0]
            for i in range(n):
                ofs = struct.unpack_from("<i", tex, 4 + i * 4)[0]
                names.append(tex[ofs:ofs + 16].split(b"\x00", 1)[0].decode("latin-1").lower() if ofs >= 0 else "")
        self.texture_names = names
        self.texinfo = np.frombuffer(self.lumps["texinfo"], dtype=np.dtype(
            [("vecs", "<f4", (2, 4)), ("miptex", "<i4"), ("flags", "<i4")]))

    def face_texture(self, fi):
        mt = self.texinfo[self.faces[fi]["texinfo"]]["miptex"]
        return self.texture_names[mt] if 0 <= mt < len(self.texture_names) else ""

    def face_polygon(self, fi):
        f = self.faces[fi]
        pts = []
        for k in range(f["numedges"]):
            se = self.surfedges[f["firstedge"] + k]
            v = self.edges[se][0] if se >= 0 else self.edges[-se][1]
            pts.append(self.vertexes[v])
        normal = self.planes[f["planenum"]]["normal"] * (-1 if f["side"] else 1)
        return np.array(pts), normal

    def model_of_entity(self, ent):
        m = ent.get("model", "")
        return self.models[int(m[1:])] if m.startswith("*") else None


def parse_entities(raw):
    text = raw.decode("latin-1").rstrip("\x00")
    ents = []
    for block in re.findall(r"\{(.*?)\}", text, re.S):
        ents.append(dict(re.findall(r'"([^"]*)"\s*"([^"]*)"', block)))
    return ents


def summary(bsp):
    print(f"文件：{bsp.path}")
    print(f"版本 {bsp.version} | planes {len(bsp.planes)} | clipnodes {len(bsp.clipnodes)} | "
          f"faces {len(bsp.faces)} | models {len(bsp.models)} | 实体 {len(bsp.entities)}")
    w = bsp.models[0]
    print(f"世界范围 mins={tuple(round(x) for x in w.mins)} maxs={tuple(round(x) for x in w.maxs)}")
    counts = {}
    for e in bsp.entities:
        counts[e.get("classname", "?")] = counts.get(e.get("classname", "?"), 0) + 1
    print("实体类型：")
    for k, v in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {v:4d}  {k}")
    return counts


if __name__ == "__main__":
    b = BSP(sys.argv[1])
    summary(b)
    keys_of_interest = ("info_player_start", "info_player_deathmatch", "func_button", "trigger_teleport",
                        "info_teleport_destination", "func_door", "trigger_multiple", "func_ladder", "func_water")
    for e in b.entities:
        if e.get("classname") in keys_of_interest:
            m = b.model_of_entity(e)
            extra = f" 范围 {tuple(round(x) for x in m.mins)}~{tuple(round(x) for x in m.maxs)}" if m else ""
            fields = {k: v for k, v in e.items() if k in ("origin", "target", "targetname", "speed", "wait", "lip",
                                                          "angles", "angle", "spawnflags", "rendermode")}
            print(f"- {e['classname']}: {fields}{extra}")
