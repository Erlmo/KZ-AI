"""vLy_nantu2_d：塔里悬空的 cycler_sprite 灌木（models/nantu2/bush2.mdl，原点 3555 -3604 -24）。
GoldSrc：cycler_sprite 是 SOLID_SLIDEBOX，模型包围盒全 0 → 按"点"算碰撞，玩家原点不能进 原点±(16,16,36)（蹲 ±18）。
等于 -56 层上一根看不见的小柱子，顶面在 -24（比地面高 32），能站。地图编译出来的碰撞树里没有它，这里手工加成静态实体。"""
import numpy as np
from types import SimpleNamespace

BUSHES = {"vLy_nantu2_d": [(3555.0, -3604.0, -23.9998)]}
HULL_HALF = {0: (0, 0, 0), 1: (16, 16, 36), 2: (32, 32, 32), 3: (16, 16, 18)}


def _box_chain(md, mn, mx):
    """在 md.planes / md.clip 末尾追加一个轴对齐盒子的碰撞链，返回根节点下标。"""
    P = list(md.planes); C = list(md.clip); base = len(C)
    specs = []
    for ax in range(3):
        specs.append((ax, mx[ax], True))   # 前面(>=mx) 空
        specs.append((ax, mn[ax], False))  # 后面(<mn) 空
    for j, (ax, d, front_empty) in enumerate(specs):
        n = [0.0, 0.0, 0.0]; n[ax] = 1.0
        P.append([*n, d, ax]); pn = len(P) - 1
        nxt = base + j + 1 if j < len(specs) - 1 else -2
        C.append([pn, -1, nxt] if front_empty else [pn, nxt, -1])
    md.planes = np.array(P, np.float32); md.clip = np.array(C, np.int32)
    return base


def add_bushes(md, name="vLy_nantu2_d"):
    from mapdata import ENT_STATIC
    if getattr(md, "_bushes_added", False): return md
    md._bushes_added = True
    for o in BUSHES.get(name, []):
        o = np.array(o, np.float32)
        heads = []
        for h in range(4):
            hh = np.array(HULL_HALF[h], np.float32)
            heads.append(_box_chain(md, o - hh, o + hh))
        r = np.zeros(22, np.float32); r[0] = ENT_STATIC
        r[1:5] = heads           # hull0 也用自己的盒子（点，大小 0）
        r[5:8] = o - 1; r[8:11] = o + 1
        md.ents = np.vstack([md.ents, r[None]]); md.ent_info.append("cycler_sprite bush2")
        md.ent_models.append(SimpleNamespace(headnode=heads, mins=o - 1, maxs=o + 1))
    return md
