import re
"""从 BSP 构建模拟器需要的碰撞数据：planes、clipnodes、实体（世界/静态墙/bhop 方块）、传送区。"""
import math
import os

import numpy as np

from bsp import BSP

ENT_STATIC, ENT_DOOR, ENT_BREAK = 0, 1, 2
# 按钮控制的闸门：训练里当作已打开（不加碰撞）。键 = bsp 文件名（不含扩展名），值 = 门的 targetname
# kz_synergy_x：出生处先按 but1 按钮才开 doorlol 闸门（12-15）；游戏里要插件开局替 AI 按按钮
OPEN_DOORS = {"kz_synergy_x": ("doorlol",)}
SOLID_STATIC = ("func_wall", "func_button", "func_door_rotating", "button_target")  # 当作不动的实心物体（button_target：kzbr_underground 里玩家要站在上面的柱子）
# func_ladder 单独导出（self.ladders）；func_water 仍然忽略
# 不参与碰撞：func_illusionary（不实心）、func_train（终点处的计时器装饰）、trigger_*（触发区）


def _vec(s):
    return [float(x) for x in s.split()]


def door_movedir(ent):
    """HL CBaseEntity::SetMovedir：angles=(0,-1,0) 向上，(0,-2,0) 向下，否则取 angles 的前方向量。"""
    if "angles" in ent:
        pitch, yaw, roll = _vec(ent["angles"])
    else:
        pitch, yaw, roll = 0.0, float(ent.get("angle", 0)), 0.0
    if (pitch, yaw, roll) == (0, -1, 0):
        return [0.0, 0.0, 1.0]
    if (pitch, yaw, roll) == (0, -2, 0):
        return [0.0, 0.0, -1.0]
    p, y = math.radians(pitch), math.radians(yaw)
    d = [math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), -math.sin(p)]
    return [0.0 if abs(v) < 1e-6 else v for v in d]



def _atof(v, d=0.0):
    """同引擎 atof：只取开头的数字（kzray_rocky-bhop 有 speed "128z" 这种字段）"""
    m = re.match(r"\s*[-+]?(\d+\.?\d*|\.\d+)", str(v)) if v is not None else None
    return float(m.group(0)) if m else d


class MapData:
    def __init__(self, path):
        b = BSP(path)
        self.bsp = b
        self.name = path
        self.planes = np.zeros((len(b.planes), 5), np.float32)
        self.planes[:, 0:3] = b.planes["normal"]
        self.planes[:, 3] = b.planes["dist"]
        self.planes[:, 4] = b.planes["type"]
        # clipnodes（hull 1/3，玩家碰撞）后面接着放 hull 0 的 nodes（子弹用），叶子换成它的 contents；
        # 各模型的 head[0] 改成指向这里（偏移 node_base）
        nc, nn = len(b.clipnodes), len(b.nodes)
        self.node_base = nc
        self.clip = np.zeros((nc + nn, 3), np.int32)
        self.clip[:nc, 0] = b.clipnodes["planenum"]
        self.clip[:nc, 1:3] = b.clipnodes["children"]
        ch = b.nodes["children"].astype(np.int32)
        leaf_c = b.leafs["contents"].astype(np.int32)
        self.clip[nc:, 0] = b.nodes["planenum"]
        self.clip[nc:, 1:3] = np.where(ch >= 0, ch + nc, leaf_c[np.clip(-(ch + 1), 0, len(leaf_c) - 1)])

        rows, self.ent_info, self.ent_models = [], [], []
        self.breaks_info = []  # (血量, 中心)

        def add(kind, model, movedir=(0, 0, 0), movedist=0.0, speed=0.0, wait=0.0, label="world"):
            self.ent_models.append(model)
            r = np.zeros(22, np.float32)
            r[0] = kind
            r[1:5] = model.headnode
            r[1] = model.headnode[0] + self.node_base
            r[5:8] = model.mins
            r[8:11] = model.maxs
            r[11:14] = movedir
            r[14], r[15], r[16] = movedist, speed, wait
            rows.append(r)
            self.ent_info.append(label)

        add(ENT_STATIC, b.models[0])
        for e in b.entities:
            c = e.get("classname", "")
            m = b.model_of_entity(e)
            if m is None:
                continue
            if c == "func_door" and e.get("targetname") in OPEN_DOORS.get(os.path.splitext(os.path.basename(path))[0], ()):
                continue
            if c == "func_door":
                md = door_movedir(e)
                size = [m.maxs[k] - m.mins[k] for k in range(3)]
                # 12-16：引擎 Mod_LoadSubmodels 把子模型 mins/maxs 各外扩 1（"spread by a pixel"），门的 pev->size = 模型尺寸 + 2，
                # 行程 = (size - 2) - lip = 模型尺寸 - lip。以前少算 2：synergy *142 板子缩到 63（游戏 65），AI 站在 1 单位边上，游戏里直接掉下去
                dist = sum(abs(md[k] * size[k]) for k in range(3)) - _atof(e.get("lip", 0))
                add(ENT_DOOR, m, md, dist, (_atof(e.get("speed", 100)) or 100), _atof(e.get("wait", 0)), c)
            elif c in SOLID_STATIC:
                add(ENT_STATIC, m, label=c)
            elif c == "func_breakable":
                # 能开枪打碎的才算实心：只能被触发打碎（1）、碰到就碎（2）、踩上去碎（4）的不挡路（和以前一样当不存在）
                hp = _atof(e.get("health", 0))
                if hp > 0 and not (int(_atof(e.get("spawnflags", 0))) & 7):
                    add(ENT_BREAK, m, movedist=hp, label=c)
                    self.breaks_info.append((hp, [(float(a) + float(b)) / 2 for a, b in zip(m.mins, m.maxs)]))
        self.ents = np.array(rows, np.float32)

        dests = {e.get("targetname"): e for e in b.entities if e.get("classname") == "info_teleport_destination"}
        tele = []
        for e in b.entities:
            if e.get("classname") != "trigger_teleport":
                continue
            m = b.model_of_entity(e)
            d = dests.get(e.get("target"))
            if m is None or d is None:
                continue
            yaw = _vec(d.get("angles", "0 0 0"))[1]
            # 最后 4 个是触发器刷子的碰撞树根节点，用来精确判断"玩家是否在触发器里"
            tele.append([*m.mins, *m.maxs, *_vec(d["origin"]), math.radians(yaw), *m.headnode])
        self.tele = np.array(tele, np.float32).reshape(-1, 14)

        # func_ladder（CS 1.6 PM_Ladder）：包围盒 + 各 hull 碰撞树根节点，n*10。没有梯子的地图为空数组（物理不变）
        lad = []
        for e in b.entities:
            if e.get("classname") != "func_ladder":
                continue
            m = b.model_of_entity(e)
            if m is None:
                continue
            lad.append([*m.mins, *m.maxs, -1, *m.headnode[1:4]])
        self.ladders = np.array(lad, np.float32).reshape(-1, 10)

        st = next(e for e in b.entities if e.get("classname") == "info_player_start")
        self.start = np.array(_vec(st["origin"]), np.float32)
        self.start_yaw = math.radians(_vec(st.get("angles", "0 0 0"))[1])
        # 12-18：悬空 cycler_sprite（点碰撞，能站）手工加进碰撞，见 nt2_bush.py（只对登记过的图）
        try:
            from nt2_bush import add_bushes, BUSHES
            nm = os.path.splitext(os.path.basename(str(path)))[0]
            if nm in BUSHES: add_bushes(self, nm)
        except ImportError:
            pass

    def summary(self):
        kinds = {}
        for k in self.ent_info:
            kinds[k] = kinds.get(k, 0) + 1
        return (f"planes {len(self.planes)}，clipnodes {len(self.clip)}，碰撞实体 {kinds}，"
                f"传送区 {len(self.tele)}，梯子 {len(self.ladders)}，起点 {self.start.tolist()}")
