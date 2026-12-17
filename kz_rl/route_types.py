"""路段分类（12-14）：从录像把整条路线分成 连跳 / 攀岩 / 滑坡 / 爬梯 / 传送 / 平地跑 / 接缝 / 下落，每种类型用自己的搜索和训练方法。

规则（逐帧判断，再合并成路段）：
  传送：相邻两帧位置跳变 > 30，且跳变前在传送触发区里（或跳变后在传送落点附近），前后各 5 帧
  接缝：位置跳变 > 30 但不是地图传送（录像剪掉读档/重试后拼起来的地方：这里的按键不可信），前后各 5 帧
  爬梯：玩家包围盒碰到 func_ladder 包围盒（各边外扩 4）且不在地上
  滑坡：在空中、不在梯子上，竖直速度变化不按重力（每帧 Δvz 和 -800×msec 差 > 2），连续 ≥ 5 帧（贴着陡坡滑，坡面法线 z < 0.7 不算地面）
  攀岩：在地上站 ≥ 10 帧之后离地（起跳 / 蹲点 / 走下台边），从这段地面里停住的帧（或地面起点）到下一次站稳 ≥ 3 帧；
        从梯子上离开、到下一次站稳也算一次攀岩跳（梯跳）；
        细分：退步助跑（停住后往起跳反方向退过 ≥ 24 单位再冲）/ 原地起跳（停住，几乎没退）/ 跑动起跳（地面段里没停住）；
        跳法：LJ（直接跳）/ CJ / DCJ（起跳前蹲点 1/2 次）/ 走下（没跳）/ 梯跳；
        "跳"= 起跳前后按了跳键 或 离地时竖直速度 > 200（滚轮跳在 10 毫秒一帧的录像里常常丢跳键）；
        中间落地 ≤ 2 帧又起跳 → 算这一跳的连跳次数；超过 2 次 = 起跳接连跳，攀岩只到第一次落地
  连跳：起跳后在空中、或者落地 ≤ 9 帧就又起跳；整段只有 0–1 次起跳的改叫"单跳"（12-15）
        和 jump_types 的口径：这里"连跳"= 地上 ≤ 9 帧接着跳（含 jump_types 的 BJ（≤ 2 帧）和"慢跳"（3–9 帧））
        细分（12-15）：方块（踩下沉方块 func_door，必须按方块沉 / 不沉两种规则都练）/ 上坡 / 下坡 / 转弯（相邻两跳方向差 > 45° 或总转角 > 120°）
                     / 起步（≥ 2 跳速度不到段最高 85%）/ 刹车（段后 0.6 s 内停到 < 60）/ 蹲跳（SBJ）/ 设施（弹射 电梯 传送带 重力区 水 按钮门）
  攀岩补充（12-15）：水平距离、难度（距离 / 高度占顶尖水平极限的比例，≥ 75% 难，≥ 90% 极限）、落点台子前后左右可站范围（原点可站 < 32 = 窄台）、
        必须蹲落（站着够不着）、落地刹（落地速 > 150 且前面 < 64，不接连跳）、空中转向角、撞顶 / 贴墙、落在方块上、起跑减速（fuser2 > 0）
  爬梯补充（12-15，照攀岩）：上梯 / 下梯 / 横爬、爬过高度（≥ 256 长梯）、怎么上梯（走上 / 跳上 / 掉上）、怎么下梯（顶出 / 下到底 / 跳出 / 松手 / 接传送）、
        梯上停顿、横移、过顶回落；梯子跳也算难度：梯跳按离梯真实速度算能飞多远，跳上梯量到第一次碰到梯子
  类型交接（12-15）：相邻两段类型不同的地方记下交接状态（速度、朝向、在不在地上、蹲没蹲、位置），接力模型要能从这附近接手
  下落：没起跳就离地（走下台边 / 掉下去）、又不属于攀岩跳的空中帧
  平地跑：其余在地上的帧
不到 0.2 秒的路段并进前一段（传送、接缝除外）。

每个攀岩跳另外记：助跑距离（起跳前地面段里离起跳点、沿起跳方向往后最远多少）、离上次落地多久起跳、起跳时 fuser2
（录像服务器地上没有跳后减速，标准 CS 有：fuser2 > 0 时起跑加速变慢，游戏里这类跳要多等一会儿 / 退更远）、
落点位置和落脚台子的大致范围（落地后站稳那几帧的位置范围外扩 16，按步训练的目标）。

用法：KZ_MAP=cd_666 python route_types.py [--out runs/types/cd_666.npz] [--list]
"""
import argparse
import os
import sys

import numpy as np

from mapenv import Course

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="")
ap.add_argument("--list", action="store_true", help="逐段列出")
ap.add_argument("--stop-speed", type=float, default=60.0)
ap.add_argument("--runup", type=float, default=24.0, help="停住后往后退超过这么多单位再起跳 = 退步助跑")
ap.add_argument("--jump-vz", type=float, default=200.0, help="离地时竖直速度超过这个就算起跳（没记到跳键的滚轮跳）")
ap.add_argument("--min-seg", type=float, default=0.2, help="短于这么多秒的路段并进前一段")
a = ap.parse_args()

TYPES = ["平地跑", "连跳", "攀岩", "滑坡", "爬梯", "传送", "接缝", "下落", "单跳"]
RUN, BHOP, CLIMB, SURF, LADDER, TELE, SEAM, FALL, SINGLE = range(9)
WAYS = ["LJ", "CJ", "DCJ", "走下", "梯跳"]
STARTS = ["退步助跑", "原地起跳", "跑动起跳"]

c = Course(); D = c.D; L = c.length; k0 = c.k0
ds = np.asarray(c.demo_s); n = len(ds)
F = np.arange(k0, k0 + n)
og = D["og"][F].astype(bool) if D["og"].dtype == bool else (D["og"][F] > 0)
pos = D["org"][F].astype(np.float64); vel = D["vel"][F].astype(np.float64)
sp = np.hypot(vel[:, 0], vel[:, 1])
J = (D["btn"][F] & 2) > 0; U = (D["btn"][F] & 4) > 0
fu2 = D["fuser2"][F].astype(np.float64) if "fuser2" in D else np.zeros(n)
msec = D["msec"][F].astype(np.float64) if "msec" in D else np.full(n, 10.0)
pct = ds / L * 100

# 地面抖动：没起跳、离地 ≤ 4 帧、高度几乎没变（台阶边 / 斜面上 og 闪一下）→ 当作一直在地上，不算一次离地
_j = 1
while _j < n:
    if og[_j - 1] and not og[_j]:
        _e = _j
        while _e < n and not og[_e]:
            _e += 1
        if _e < n and _e - _j <= 4 and not (J[max(0, _j - 3):_j + 1].any() or vel[_j, 2] > a.jump_vz) and abs(pos[_e, 2] - pos[_j - 1, 2]) < 4:
            og[_j:_e] = True
        _j = _e
    _j += 1
lab = np.full(n, RUN, np.int8)


def jumped(j):
    """第 j 帧离地：是不是起跳（跳键或者离地竖直速度够大）"""
    return bool(J[max(0, j - 3):j + 1].any() or vel[j, 2] > a.jump_vz)


# ---------- 空中帧：起跳后算连跳，没起跳就离地算下落（攀岩跳后面会覆盖） ----------
j = 0
while j < n:
    if not og[j]:
        e = j
        while e < n and not og[e]:
            e += 1
        lab[j:e] = BHOP if (j == 0 or jumped(j)) else FALL
        j = e
    else:
        j += 1

# ---------- 爬梯（先算出来，攀岩里要用梯跳） ----------
lad = np.asarray(getattr(c.md, "ladders", np.zeros((0, 10))), np.float64)
onlad = np.zeros(n, bool)
for b in lad:
    mn, mx = b[0:3] - 4, b[3:6] + 4
    hit = ((pos[:, 0] + 16 > mn[0]) & (pos[:, 0] - 16 < mx[0]) & (pos[:, 1] + 16 > mn[1]) & (pos[:, 1] - 16 < mx[1])
           & (pos[:, 2] + 36 > mn[2]) & (pos[:, 2] - 36 < mx[2]))
    onlad |= hit
onlad &= ~og

# ---------- 攀岩 ----------
stand = np.zeros(n, bool); r = 0
for j in range(n):
    r = r + 1 if og[j] else 0
    if r >= 3:
        stand[j - r + 1:j + 1] = True


def landing_info(l):
    """落点帧 l：落脚位置 + 落地后站稳那几帧的位置范围（外扩 16）+ 站了多久"""
    e = l
    while e < n and og[e]:
        e += 1
    p = pos[l:max(e, l + 1)]
    return pos[l], np.r_[p[:, :2].min(0) - 16, p[:, :2].max(0) + 16], (e - l) / 100


climbs = []   # dict：起点帧 js、离地帧 j、落点帧 l、起法、跳法、连跳次数、高差、起跳速、助跑距离、地面时长、fuser2、落点…


def add_climb(js, j, l, start, way, reb, glen):
    if reb > 2:   # 起跳后接一串连跳：攀岩只算到第一次落地，后面归连跳
        l1 = j
        while l1 < l and not og[l1]:
            l1 += 1
        l, reb = l1, 0
    lp, box, st = landing_info(l)
    climbs.append(dict(js=js, j=j, l=l, start=start, way=way, reb=reb, dz=pos[l, 2] - pos[j - 1, 2], v0=sp[j - 1],
                       runup=runup_of(js, j), ground=glen / 100, fuser2=fu2[j - 1], land=lp, box=box, stand=st))
    lab[js:l + 1] = CLIMB
    return l


def runup_of(g0, j):
    """起跳前地面段里，沿起跳方向往后离起跳点最远多少单位（= 退了几步助跑）"""
    d = vel[j - 1, :2]; nd = np.linalg.norm(d)
    if nd < 50 or j - g0 < 2:
        return 0.0
    proj = (pos[g0:j, :2] - pos[j - 1, :2]) @ (d / nd)
    return float(max(0.0, -proj.min()))


j = 1
while j < n - 1:
    if og[j - 1] and not og[j]:
        g0 = j - 1
        while g0 > 0 and og[g0 - 1]:
            g0 -= 1
        glen = j - g0
        l = j
        while l < n and not stand[l]:
            l += 1
        if glen >= 10 and l < n:
            stop = sp[g0:j].min() < a.stop_speed
            js = g0 + int(np.argmin(sp[g0:j])) if stop else g0
            ru = runup_of(js, j)
            start = ("退步助跑" if ru >= a.runup else "原地起跳") if stop else "跑动起跳"
            taps = int(np.sum(np.diff(U[max(g0, j - 25):j + 3].astype(int)) == 1))
            reb = int(np.sum(og[j + 1:l] & ~og[j:l - 1]))
            way = "DCJ" if taps >= 2 else "CJ" if taps == 1 else "LJ" if jumped(j) else "走下"
            j = add_climb(js, j, l, start, way, reb, glen)
    j += 1

# 梯跳：从梯子上离开（不是落到地上）到下一次站稳
for j in np.flatnonzero(onlad[:-1] & ~onlad[1:] & ~og[1:]) + 1:
    if lab[j] == CLIMB:
        continue
    l = j
    while l < n and not stand[l]:
        l += 1
    if l < n:
        g0 = j
        while g0 > 0 and onlad[g0 - 1]:
            g0 -= 1
        reb = int(np.sum(og[j + 1:l] & ~og[j:l - 1]))
        add_climb(j, j, l, "跑动起跳", "梯跳", reb, 0)
climbs.sort(key=lambda x: x["js"])

# ---------- 滑坡（覆盖连跳/攀岩的空中帧） ----------
dvz = np.diff(vel[:, 2], prepend=vel[0, 2])
grav = -800.0 * msec / 1000.0
odd = (~og) & (np.abs(dvz - grav) > 2) & np.r_[False, ~og[:-1]] & np.r_[~og[1:], False]
odd &= ~J  # 起跳那帧不算
r = 0; surf = np.zeros(n, bool)
for j in range(n):
    r = r + 1 if odd[j] else 0
    if r >= 5:
        surf[j - r + 1:j + 1] = True
surf &= ~onlad
lab[surf] = SURF
lab[onlad] = LADDER

# ---------- 传送 / 接缝 ----------
tele = np.asarray(getattr(c.md, "tele", np.zeros((0, 14))), np.float64)


def is_portal(j):
    """位置在第 j-1 → j 帧之间跳变：跳变前在某个传送触发区里，或者跳变后在它的落点附近 = 地图传送"""
    p0, p1 = pos[j - 1], pos[j]
    for t in tele:
        mn, mx, dst = t[0:3] - 24, t[3:6] + 24, t[6:9]
        if np.all(p0 > mn) and np.all(p0 < mx):
            return True
        if np.linalg.norm(p1[:2] - dst[:2]) < 64 and abs(p1[2] - dst[2]) < 96:
            return True
    return False


jump_ = np.r_[False, np.linalg.norm(np.diff(pos, axis=0), axis=1) > 30]
n_tele = n_seam = 0
for j in np.flatnonzero(jump_):
    if is_portal(j):
        lab[max(0, j - 5):j + 5] = TELE; n_tele += 1
    else:
        lab[max(0, j - 5):j + 5] = SEAM; n_seam += 1

# ---------- 合并成路段 ----------
def runs_of(x):
    b = np.flatnonzero(np.diff(x) != 0) + 1
    st = np.r_[0, b]; en = np.r_[b, len(x)]
    return [(int(s), int(e), int(x[s])) for s, e in zip(st, en)]


def merge(lab_):
    segs = runs_of(lab_)
    minf = int(a.min_seg * 100)
    mg = []
    for s, e, t in segs:
        if mg and (e - s < minf and t not in (TELE, SEAM) and mg[-1][2] not in (TELE, SEAM) or mg[-1][2] == t):
            mg[-1] = (mg[-1][0], e, mg[-1][2])
        else:
            mg.append((s, e, t))
    o = []
    for s, e, t in mg:   # 合并后相邻同类再并一次
        if o and o[-1][2] == t:
            o[-1] = (o[-1][0], e, t)
        else:
            o.append((s, e, t))
    return o


def takeoffs(s, e):
    """[s, e) 里的起跳帧（上一帧在地上、这一帧离地且是起跳）"""
    return [j for j in range(max(1, s), e) if og[j - 1] and not og[j] and jumped(j)]


out = merge(lab)
# 12-15：只有 0–1 次起跳的"连跳"段其实是单跳（以前会报"约 0 跳"）→ 单跳；再合并一次
for s, e, t in out:
    if t == BHOP and len(takeoffs(s, e)) + (1 if s == 0 else 0) <= 1:
        lab[s:e] = SINGLE
out = merge(lab)

# ---------- 12-15 细分要用的：碰撞探针 + 地图设施 ----------
from kzsim import Params, Sim
from mapdata import ENT_DOOR

probe = Sim(1, Params()); probe.load_map(c.md); probe.set_state(usehull=0.0)
VH = D["vh"][F].astype(np.float64) if "vh" in D else np.full(n, 28.0)
ENTS = c.md.ents


_hull = [0.0]


def use_hull(h):
    if _hull[0] != h:
        probe.set_state(usehull=h); _hull[0] = h


def fit(p):
    """站立碰撞盒放得下就用站立的，否则用下蹲的（录像里蹲着、半蹲的帧）；都放不下返回 None"""
    for h in (0.0, 1.0):
        use_hull(h)
        if not probe.trace(p, p)["startsolid"]:
            return h
    return None


def under(p, depth=6.0):
    """脚下是什么：返回 (实体行号, 是不是下沉方块)；悬空或卡住返回 (-1, False)"""
    if fit(p) is None:
        return -1, False
    tr = probe.trace(p, p - np.array([0, 0, depth]))
    if tr["fraction"] >= 1.0:
        return -1, False
    e = tr["ent"]
    return e, bool(0 <= e < len(ENTS) and ENTS[e][0] == ENT_DOOR)


FAC_CLASSES = {"trigger_push": "弹射", "func_train": "电梯", "func_tracktrain": "电梯", "func_plat": "电梯",
               "func_conveyor": "传送带", "trigger_gravity": "重力区", "func_water": "水"}
fac_boxes = []
for e in c.md.bsp.entities:
    k = FAC_CLASSES.get(e.get("classname", ""))
    m = c.md.bsp.model_of_entity(e) if k else None
    if m is not None:
        fac_boxes.append((k, np.array(m.mins, np.float64) - 8, np.array(m.maxs, np.float64) + 8))
# 需要按按钮才开的门（func_door 有 targetname 且被 func_button 指着）
btn_targets = {e.get("target") for e in c.md.bsp.entities if e.get("classname") == "func_button" and e.get("target")}
for e in c.md.bsp.entities:
    if e.get("classname") == "func_door" and e.get("targetname") in btn_targets:
        m = c.md.bsp.model_of_entity(e)
        if m is not None:
            fac_boxes.append(("按钮门", np.array(m.mins, np.float64) - 24, np.array(m.maxs, np.float64) + 24))


def facilities(s, e):
    """[s, e) 里玩家碰到过的设施种类"""
    got = set()
    P = pos[s:e]
    for k, mn, mx in fac_boxes:
        hit = ((P[:, 0] + 16 > mn[0]) & (P[:, 0] - 16 < mx[0]) & (P[:, 1] + 16 > mn[1]) & (P[:, 1] - 16 < mx[1])
               & (P[:, 2] + 36 > mn[2]) & (P[:, 2] - 36 < mx[2]))
        if hit.any():
            got.add(k)
    return sorted(got)


def hdir(v):
    return np.degrees(np.arctan2(v[1], v[0]))


def angdiff(a_, b_):
    return abs((a_ - b_ + 180) % 360 - 180)


# ---------- 12-15 连跳细分 ----------
bhops = []
for s, e, t in out:
    if t != BHOP:
        continue
    tk = takeoffs(s, e)
    lands = [j for j in range(max(1, s), e) if og[j] and not og[j - 1]]
    # 方块连跳：起跳 / 落地踩在下沉方块（func_door）上的次数
    door_at = sorted({round(float(pct[j - 1]), 2) for j in tk if under(pos[j - 1])[1]} | {round(float(pct[j]), 2) for j in lands if under(pos[j])[1]})
    door_hits = len(door_at)
    dzs = [pos[l, 2] - pos[j - 1, 2] for j, l in zip(tk, lands[1:] if lands and lands[0] < tk[0] else lands)]
    mdz = float(np.mean(dzs)) if dzs else 0.0
    slope = "上坡" if mdz > 8 else "下坡" if mdz < -8 else "平"
    # 转弯：每一跳起跳速度方向的变化，取最大的和总和
    dirs = [hdir(vel[j]) for j in tk if sp[j] > 50]
    turns = [angdiff(dirs[i + 1], dirs[i]) for i in range(len(dirs) - 1)]
    max_turn = max(turns) if turns else 0.0
    tot_turn = float(np.sum(turns)) if turns else 0.0
    # 起步：段首速度 < 段最大的 85% 的那几跳；刹车：段尾后 0.6 s 内速度降到 < 60
    vmax = sp[s:e].max()
    tsp = np.array([sp[j] for j in tk]) if tk else np.zeros(1)
    ref = np.percentile(tsp, 75)
    start_jumps = 0
    if sp[s] < 200:
        for v_ in tsp:
            if v_ >= 0.9 * ref:
                break
            start_jumps += 1
    brake = bool(e < n and sp[e:min(n, e + 60)].min() < 60) if e < n else False
    # 蹲着连跳（SBJ）：空中按过蹲、落地前松开
    sbj = 0
    for j0, j1 in zip(tk, tk[1:]):
        l = next((x for x in range(j0, j1) if og[x]), j1)
        if U[j0:l].any() and not U[max(j0, l - 2):l + 1].any():
            sbj += 1
    sub = []
    if door_hits:
        sub.append("方块")
    if slope != "平":
        sub.append(slope)
    if max_turn > 45 or tot_turn > 120:
        sub.append("转弯")
    if start_jumps >= 2:
        sub.append("起步")
    if brake:
        sub.append("刹车")
    if sbj >= 2:
        sub.append("蹲跳")
    fac = facilities(s, e)
    bhops.append(dict(s=s, e=e, jumps=len(tk), door=door_hits, door_at=door_at, dz=mdz, slope=slope, max_turn=max_turn, tot_turn=tot_turn,
                      start=start_jumps, brake=brake, sbj=sbj, vmax=float(vmax), vavg=float(sp[s:e].mean()), fac=fac,
                      sub=sub + fac))

# ---------- 12-15 攀岩补充：难度余量 / 落点台子 / 落地 / 空中转向 / 撞顶贴墙 ----------
# V_AIR：空中平均水平速度，按顶尖 LJ 标定（jumpstats 约 265 = 原点水平位移约 233，平地起跳空中 0.67 s）
G = 800.0; VZ_JUMP = 268.3; DUCK_LIFT = 18.0; V_AIR = 345.0


def reach_max(dz):
    """标准 KZ 一次起跳（离地竖直速 268）落到高差 dz 处的最远水平距离（按空中平均水平速 290 估）"""
    disc = VZ_JUMP ** 2 - 2 * G * dz
    if disc < 0:
        return 0.0
    return V_AIR * (VZ_JUMP + np.sqrt(disc)) / G


def platform(lp, d):
    """落点台子沿跳的方向往前/往后、往左/往右还能站多远（玩家原点每 8 单位往下探一次，高度差 > 2 或换了实体就停）。
    落点底下探不到地（站在模拟器里没有的实体上）→ 返回 None（不判窄台）"""
    e0, _ = under(lp)
    if e0 < 0:
        return None
    d = d / (np.linalg.norm(d) + 1e-9); q = np.array([-d[1], d[0]])
    ext = []
    for v in (d, -d, q, -q):
        k = 0
        while k < 32:
            p = lp + np.r_[v * 8 * (k + 1), 0.0]
            tr = probe.trace(p + [0, 0, 2], p - [0, 0, 6])
            if tr["fraction"] >= 1.0 or tr["startsolid"] or tr["ent"] != e0 or abs(tr["endpos"][2] - lp[2]) > 2:
                break
            k += 1
        ext.append(8.0 * k)
    return ext  # 前 后 左 右（玩家原点能站的范围，碰撞盒本身还宽 ±16）


def near_ceiling_wall(j, l):
    """空中中段（去掉起跳后、落地前各 8 帧）：头顶 12 单位内有东西 / 侧面 6 单位内有墙，至少碰到 2 次才算"""
    nc = nw = 0
    for k in range(j + 8, l - 8, 3):
        p = pos[k]
        if fit(p) is None:
            continue
        if probe.trace(p, p + [0, 0, 12])["fraction"] < 1.0:
            nc += 1
        v = vel[k, :2]; nv = np.linalg.norm(v)
        if nv > 1:
            sd = np.array([-v[1], v[0]]) / nv * 6
            if probe.trace(p, p + np.r_[sd, 0])["fraction"] < 1.0 or probe.trace(p, p - np.r_[sd, 0])["fraction"] < 1.0:
                nw += 1
    return nc >= 2, nw >= 2


for x in climbs:
    j = x["j"]
    l = j                                   # 这一跳的第一次落地（后面接的连跳不算进距离）
    while l < x["l"] and not og[l]:
        l += 1
    via_ladder = bool(onlad[j:l].any() or (l < n and abs(pos[l, 2] - pos[j - 1, 2]) > 120 and x["way"] != "走下" and pos[l, 2] > pos[j - 1, 2]))
    a0, a1 = pos[j - 1], pos[l]
    # 高差按脚底算（蹲着的原点比站着低 18）
    dz1 = float((a1[2] - (18 if VH[l] < 16 else 36)) - (a0[2] - (18 if VH[j - 1] < 16 else 36)))
    d = a1[:2] - a0[:2]; dist = float(np.linalg.norm(d))
    duck_land = bool(VH[l] < 16)
    R0, R1 = reach_max(dz1), reach_max(dz1 - DUCK_LIFT)
    need_duck = bool(dz1 > 45.0 or dist > R0)             # 站着落不上去、蹲着才够
    R = R1 if need_duck else R0
    x["dist"] = dist; x["dz1"] = dz1
    x["need_h"] = float(dz1 / (45.0 + DUCK_LIFT))           # 高度占极限（蹲着落地最高约 63）
    x["need_d"] = float(dist / R) if R > 0 else 9.9         # 距离占极限
    x["hard"] = float(max(x["need_h"], x["need_d"])) if not via_ladder else float("nan")
    lad_kind = ""
    if via_ladder or x["way"] == "梯跳":
        # 12-15 梯子跳的难度：梯跳 = 从梯子离开时的真实速度算能飞多远；跳上梯 = 量到第一次碰到梯子
        m = next((k for k in range(j, l) if onlad[k]), -1)
        vzj = VZ_JUMP if jumped(j) else float(vel[j - 1, 2])   # 地上起跳：离地竖直速按标准 268 算（第 j 帧已经减过一帧重力）
        if x["way"] == "梯跳":
            m2 = next((k for k in range(j + 1, l) if onlad[k]), -1)   # 从一个梯子跳到另一个梯子：量到碰到下一个梯子
            lad_kind, vz0, hv, tgt = ("梯到梯", float(vel[j, 2]), float(sp[j]), m2) if m2 >= 0 else ("梯跳", float(vel[j, 2]), float(sp[j]), l)
        elif m >= 0 and (onlad[j - 1] or m == j):
            lad_kind = "贴梯起跳"   # 起跳时身体还碰着梯子（梯子顶上下来再跳）：当普通攀岩跳算难度
            via_ladder = False
            x["hard"] = float(max(x["need_h"], x["need_d"]))
        elif m >= 0:
            lad_kind, vz0, hv, tgt = "跳上梯", vzj, float(sp[j]), m
        if lad_kind in ("梯跳", "梯到梯", "跳上梯"):
            b0, b1 = pos[j - 1], pos[tgt]
            dzl = float(b1[2] - b0[2]) if lad_kind != "梯跳" else dz1   # 抓梯子用原点高差（身体碰到就抓住）
            dl = float(np.linalg.norm(b1[:2] - b0[:2]))
            vv = max(V_AIR, hv)

            def reach_l(dz_):
                disc = vz0 ** 2 - 2 * G * dz_
                return 0.0 if disc < 0 else vv * (vz0 + np.sqrt(disc)) / G
            Ra, Rb = reach_l(dzl), reach_l(dzl - DUCK_LIFT)
            nd = bool(lad_kind == "梯跳" and (dl > Ra))
            Rl = Rb if nd else Ra
            x["need_h"] = float(dzl / (45.0 + DUCK_LIFT)) if dzl > 0 else 0.0
            x["need_d"] = float(dl / Rl) if Rl > 0 else 9.9
            x["hard"] = float(max(x["need_d"], x["need_h"] if lad_kind == "梯跳" else 0.0))
            x["dist"], x["dz1"] = dl, dzl
            if lad_kind == "梯跳":
                need_duck = need_duck or nd
    x["lad_kind"] = lad_kind
    x["via_ladder"] = via_ladder
    x["duck_land"] = duck_land; x["need_duck"] = need_duck
    ext = platform(a1, d if dist > 1 else vel[j, :2])
    x["plat"] = ext if ext is not None else [np.nan] * 4
    # 玩家原点能站的范围 < 32（台子本身 < 64 宽）算窄台
    x["narrow"] = bool(ext is not None and min(ext[0] + ext[1], ext[2] + ext[3]) < 32)
    x["brake"] = bool(sp[l] > 150 and ext is not None and ext[0] < 64 and x["reb"] == 0)
    x["air_turn"] = float(angdiff(hdir(vel[j]), hdir(d))) if dist > 16 and sp[j] > 50 else 0.0
    x["ceil"], x["wall"] = near_ceiling_wall(j, l)
    x["door_land"] = under(a1)[1]
    tags = (["经梯子"] + ([lad_kind] if lad_kind else [])) if via_ladder else ([lad_kind] if lad_kind else [])
    if x["hard"] >= 0.9:
        tags.append("极限")
    elif x["hard"] >= 0.75:
        tags.append("难")
    if x["narrow"]:
        tags.append("窄台")
    if need_duck:
        tags.append("必须蹲落")
    if x["brake"]:
        tags.append("落地刹")
    if x["air_turn"] > 30:
        tags.append("空中转%.0f°" % x["air_turn"])
    if x["ceil"]:
        tags.append("顶")
    if x["wall"]:
        tags.append("贴墙")
    if x["door_land"]:
        tags.append("方块")
    if x["fuser2"] > 0:
        tags.append("起跑减速")
    x["tags"] = tags

# ---------- 12-15 爬梯细分（照攀岩）：方向 / 高度 / 怎么上梯 / 怎么下梯 / 梯上停顿 / 横移 ----------
LAD_IN = ["走上", "跳上", "掉上"]
LAD_OUT = ["顶出", "下到底", "跳出", "松手", "接传送"]
ladders_ = []
for s_, e_, t in out:
    if t != LADDER:
        continue
    fr = np.arange(s_, e_)[onlad[s_:e_]]
    if len(fr) == 0:
        continue
    f0, f1 = int(fr[0]), int(fr[-1])
    z = pos[fr, 2]
    dz = float(pos[f1, 2] - pos[f0, 2]); hgt = float(z.max() - z.min())
    horiz = float(np.linalg.norm(pos[f1, :2] - pos[f0, :2]))
    v3 = np.sqrt(sp[fr] ** 2 + vel[fr, 2] ** 2)
    # 上梯：前一帧在地上 = 走上；在空中且之前按过跳 = 跳上；否则掉上（从上面掉下来抓住）
    pf = max(0, f0 - 1)
    lin = "走上" if og[pf] else ("跳上" if J[max(0, f0 - 60):f0].any() or vel[pf, 2] > 0 else "掉上")
    # 下梯：之后 3 帧内在地上 = 顶出（往上爬的）/ 下到底；按了跳 = 跳出；位置跳变 = 接传送；否则松手掉下
    nx = f1 + 1
    if nx >= n:
        lout = "下到底"
    elif np.linalg.norm(pos[min(n - 1, nx)] - pos[f1]) > 30:
        lout = "接传送"
    elif og[nx:min(n, nx + 4)].any():
        lout = "顶出" if dz > 0 else "下到底"
    elif J[max(0, f1 - 3):min(n, nx + 2)].any() or sp[min(n - 1, nx)] > 200:
        lout = "跳出"
    else:
        lout = "松手"
    # 梯上停顿：三维速度 < 20 连续 ≥ 10 帧（等时机 / 调视角）
    slow = v3 < 20; run_ = best = 0
    for v_ in slow:
        run_ = run_ + 1 if v_ else 0; best = max(best, run_)
    # 哪个梯子（包围盒和这段位置重合最多的）
    li = -1; bh_ = 0
    for k, b in enumerate(lad):
        mn, mx = b[0:3] - 4, b[3:6] + 4
        h_ = int(((pos[fr, 0] + 16 > mn[0]) & (pos[fr, 0] - 16 < mx[0]) & (pos[fr, 1] + 16 > mn[1]) & (pos[fr, 1] - 16 < mx[1])
                  & (pos[fr, 2] + 36 > mn[2]) & (pos[fr, 2] - 36 < mx[2])).sum())
        if h_ > bh_:
            li, bh_ = k, h_
    tags = ["上梯" if dz > 16 else "下梯" if dz < -16 else "横爬"]
    if hgt >= 256:
        tags.append("长梯")
    if lin != "走上":
        tags.append(lin + "梯")
    tags.append(lout)
    if best >= 10:
        tags.append("梯上停%.1fs" % (best / 100))
    if horiz > 64:
        tags.append("横移")
    if lout == "顶出" and ((pos[f0:f1 + 1, 2] > pos[f1, 2] + 8).any()):
        tags.append("过顶回落")
    ladders_.append(dict(s=s_, e=e_, f0=f0, f1=f1, dz=dz, hgt=hgt, dur=(f1 - f0 + 1) / 100, vz=float(np.median(np.abs(vel[fr, 2]))),
                         vmax=float(v3.max()), lin=lin, lout=lout, exit_z=float(pos[f1, 2]), exit_sp=float(sp[min(n - 1, nx)]),
                         pause=best / 100, horiz=horiz, li=li, tags=tags))

# ---------- 12-15 类型交接点 ----------
handoffs = []
for (s0, e0, t0), (s1, e1, t1) in zip(out, out[1:]):
    if t0 == t1 or TYPES[t0] in ("传送", "接缝") or TYPES[t1] in ("传送", "接缝"):
        continue
    k = s1
    handoffs.append(dict(k=k, frm=TYPES[t0], to=TYPES[t1], speed=float(sp[k]), yaw=float(D["yaw"][F][k]),
                         vdir=float(hdir(vel[k])) if sp[k] > 20 else float("nan"), og=bool(og[k]), duck=bool(VH[k] < 16),
                         pos=pos[k].copy()))
probe.close()

# ---------- 报告 ----------
tot = n / 100
print(f"{os.environ.get('KZ_MAP', '?')}：录像 {tot:.1f}s，{len(out)} 段；位置跳变 {n_tele + n_seam} 处（地图传送 {n_tele}，录像接缝 {n_seam}）")
for t in range(len(TYPES)):
    m = lab == t
    if m.any():
        k = sum(1 for s, e, tt in out if tt == t)
        print(f"  {TYPES[t]:4s} {m.sum() / 100:6.1f}s（{m.mean() * 100:4.1f}%），{k} 段")
if bhops:
    from collections import Counter
    cnt = Counter(tag for b in bhops for tag in b["sub"])
    print(f"  连跳段 {len(bhops)} 个：" + ("，".join(f"{k} {v}" for k, v in cnt.most_common()) or "全是平地直线")
          + f"；方块连跳 {sum(1 for b in bhops if b['door'])} 段（必须按方块沉 / 不沉两种规则都练）")
if len(climbs):
    from collections import Counter
    ru = np.array([x["runup"] for x in climbs]); fz = np.array([x["fuser2"] for x in climbs])
    print("  攀岩跳 %d 个：" % len(climbs) + "，".join(f"{k} {v}" for k, v in Counter(x["way"] for x in climbs).most_common())
          + "；" + "，".join(f"{k} {v}" for k, v in Counter(x["start"] for x in climbs).most_common())
          + f"；往上跳 {sum(1 for x in climbs if x['dz'] > 16)} 个；带连跳 {sum(1 for x in climbs if x['reb'] > 0)} 个")
    print(f"  助跑距离 中位 {np.median(ru):.0f}、≥48 的 {int((ru >= 48).sum())} 个；起跳时 fuser2 > 0（标准 CS 起跑会变慢）{int((fz > 0).sum())} 个")
    ct = Counter(tag if not tag.startswith("空中转") else "空中转向" for x in climbs for tag in x["tags"])
    print("  攀岩标签：" + "，".join(f"{k} {v}" for k, v in ct.most_common()))
if ladders_:
    from collections import Counter
    lt = Counter(tag if not tag.startswith("梯上停") else "梯上停" for L_ in ladders_ for tag in L_["tags"])
    print(f"  爬梯 {len(ladders_)} 段（{len(set(L_['li'] for L_ in ladders_))} 个梯子），总高 {sum(L_['hgt'] for L_ in ladders_):.0f}："
          + "，".join(f"{k} {v}" for k, v in lt.most_common()))
    lj = [x for x in climbs if x.get("lad_kind") in ("梯跳", "梯到梯", "跳上梯")]
    if lj:
        print(f"  梯子跳 {len(lj)} 个：梯跳 {sum(1 for x in lj if x['lad_kind'] == '梯跳')}，梯到梯 {sum(1 for x in lj if x['lad_kind'] == '梯到梯')}，"
              f"跳上梯 {sum(1 for x in lj if x['lad_kind'] == '跳上梯')}；贴梯起跳 {sum(1 for x in climbs if x.get('lad_kind') == '贴梯起跳')}；"
              f"难 / 极限 {sum(1 for x in lj if x['hard'] >= 0.75)} 个")
print(f"  类型交接 {len(handoffs)} 处：" + "，".join(f"{k} {v}" for k, v in
      __import__("collections").Counter(f"{h['frm']}→{h['to']}" for h in handoffs).most_common(6)))
if a.list:
    for s, e, t in out:
        extra = ""
        if t == CLIMB:
            xs = [x for x in climbs if s <= x["js"] < e]
            extra = "  " + "；".join(
                f"{x['start']} {x['way']}{'+连跳' + str(x['reb']) if x['reb'] else ''} 高差{x['dz1']:+.0f} 距{x['dist']:.0f}"
                f" 起跳速{x['v0']:.0f} 助跑{x['runup']:.0f}" + (f" 难度{x['hard'] * 100:.0f}%" if np.isfinite(x['hard']) else "")
                + (" [" + " ".join(x["tags"]) + "]" if x["tags"] else "") for x in xs)
        elif t == LADDER:
            L_ = next((L_ for L_ in ladders_ if L_["s"] == s), None)
            if L_:
                extra = (f"  梯子{L_['li']} 高差{L_['dz']:+.0f}（爬过 {L_['hgt']:.0f}） {L_['dur']:.2f}s 爬速{L_['vz']:.0f}"
                         f" 出梯速{L_['exit_sp']:.0f} [{' '.join(L_['tags'])}]")
        elif t == BHOP:
            b = next(b for b in bhops if b["s"] == s)
            extra = f"  {b['jumps']} 跳，均速 {b['vavg']:.0f} 最高 {b['vmax']:.0f}" + (f" [{' '.join(b['sub'])}]" if b["sub"] else "")
            if b["door_at"]:
                da = b["door_at"]
                extra += "  方块处 " + (" ".join(f"{v:.1f}" for v in da) if len(da) <= 12 else
                                        " ".join(f"{v:.1f}" for v in da[:6]) + f" …（共 {len(da)} 处）… " + " ".join(f"{v:.1f}" for v in da[-3:]))
        print(f"  {pct[s]:6.2f}–{pct[min(e, n - 1)]:6.2f}%  {TYPES[t]:4s} {(e - s) / 100:5.2f}s{extra}")
if a.out:
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    # climbs 每行：起点% 离地% 落点% 高差 起跳速 连跳次数 跳法(WAYS 下标) 是否停住 | 助跑距离 地面秒数 起跳fuser2 起法(STARTS 下标)
    #             落点 x y z  落脚台子范围 xmin ymin xmax ymax  站稳秒数  起点帧 离地帧 落点帧（录像帧号，已加 k0）
    # climbs2（12-15）每行（按第一次落地算）：水平距离 难度 高度占比 距离占比 必须蹲落 台子前 后 左 右 窄台 落地刹 空中转角 撞顶 贴墙 落方块
    # bhops（12-15）每行：起% 止% 跳数 方块次数 平均高差 最大转角 总转角 起步跳数 刹车 蹲跳数 均速 最高速 ；bhop_tags 同序
    # handoffs（12-15）每行：帧号(已加k0) 进度% 速度 yaw 速度方向 在地上 蹲着 x y z ；handoff_kind "连跳→攀岩" 等
    np.savez_compressed(
        a.out, frame_type=lab, frame_pct=pct, types=np.array(TYPES), ways=np.array(WAYS), starts=np.array(STARTS),
        seg=np.array([(pct[s], pct[min(e, n - 1)], t) for s, e, t in out]),
        climbs=np.array([(pct[x["js"]], pct[x["j"]], pct[x["l"]], x["dz"], x["v0"], x["reb"], WAYS.index(x["way"]),
                          x["start"] != "跑动起跳", x["runup"], x["ground"], x["fuser2"], STARTS.index(x["start"]),
                          *x["land"], *x["box"], x["stand"], x["js"] + k0, x["j"] + k0, x["l"] + k0)
                         for x in climbs]).reshape(-1, 23),
        climbs2=np.array([(x["dist"], x["hard"], x["need_h"], x["need_d"], x["need_duck"], *x["plat"], x["narrow"], x["brake"],
                           x["air_turn"], x["ceil"], x["wall"], x["door_land"]) for x in climbs], np.float64).reshape(-1, 15),
        climb_tags=np.array([" ".join(x["tags"]) for x in climbs]),
        bhops=np.array([(pct[b["s"]], pct[min(b["e"], n - 1)], b["jumps"], b["door"], b["dz"], b["max_turn"], b["tot_turn"],
                         b["start"], b["brake"], b["sbj"], b["vavg"], b["vmax"]) for b in bhops], np.float64).reshape(-1, 12),
        bhop_tags=np.array([" ".join(b["sub"]) for b in bhops]),
        handoffs=np.array([(h["k"] + k0, pct[h["k"]], h["speed"], h["yaw"], h["vdir"], h["og"], h["duck"], *h["pos"])
                           for h in handoffs], np.float64).reshape(-1, 10),
        handoff_kind=np.array([f"{h['frm']}→{h['to']}" for h in handoffs]),
        # ladders（12-15）每行：起% 止% 高差 爬过高度 秒数 竖直均速 三维最高速 上梯法(LAD_IN) 下梯法(LAD_OUT) 出梯高度z 出梯速 梯上停秒 横移 梯子号
        ladders=np.array([(pct[L_["s"]], pct[min(L_["e"], n - 1)], L_["dz"], L_["hgt"], L_["dur"], L_["vz"], L_["vmax"],
                           LAD_IN.index(L_["lin"]), LAD_OUT.index(L_["lout"]), L_["exit_z"], L_["exit_sp"], L_["pause"], L_["horiz"], L_["li"])
                          for L_ in ladders_], np.float64).reshape(-1, 14),
        ladder_tags=np.array([" ".join(L_["tags"]) for L_ in ladders_]), lad_in=np.array(LAD_IN), lad_out=np.array(LAD_OUT))
    print(f"→ {a.out}")
