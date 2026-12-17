"""跳法细分（12-14）：把录像里每一次离地按 KZ 跳跃统计插件（uq_jumpstats / kz-rush ljstats）的分法归类。
和 route_types.py 分开：route_types 管路段（连跳/攀岩/滑坡…），这里管每一跳是哪种跳法，给攀岩跳搜索选打法、给训练分组用。

跳法（离地那一刻判断，看起跳前的地面段和上一段空中）：
  LJ        长跳：地上 ≥ 10 帧后按跳起跳，没蹲点；落点比起点高 > 8 = HJ（高跳/上台），低 > 8 = Drop LJ（落差跳）
  CJ/DCJ/MCJ 蹲跳：起跳前蹲点（蹲一下又松开，人被弹离地）1 / 2 / ≥3 次，落地马上起跳
  SCJ…      起立蹲跳：蹲点后在空中蹲着，落地前松开（起立）再起跳
  BJ        连跳：落地 ≤ 2 帧又起跳（第一跳是 BJ，后面连着的算 Multi BJ）；落点高/低 → Up BJ / Drop BJ
  SBJ       起立连跳：上一段空中蹲过、落地前松开蹲，落地马上起跳
  WJ        怪跳：没按跳走下台边，落地马上起跳；之前蹲点两次 = DD WJ
  LadderJump 梯跳：从梯子上起跳
  Ladder BJ  梯子连跳：从梯子下来落地马上起跳
  蹲点      蹲一下把人弹离地（没按跳），不是独立的跳，记进下一跳
  走下      没按跳也没蹲点就离地（走下台边 / 掉下去）
  慢跳      地上 3–9 帧后起跳（不够 LJ、也不是连跳）

和 route_types 的口径（12-15 统一）：route_types 的"连跳"路段 = 地上 ≤ 9 帧就接着跳，包含这里的 BJ 系（≤ 2 帧）和"慢跳"（3–9 帧）；
  整段只有一跳的在 route_types 里叫"单跳"。两边阈值不同是有意的：这里按 jumpstats 标准分跳法，那里按"能不能当成一串连跳来练"分路段。

用法：KZ_MAP=cd_666 python jump_types.py [--out runs/types/cd_666_jumps.npz] [--list]
"""
import argparse
import os
from collections import Counter

import numpy as np

from mapenv import Course

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="")
ap.add_argument("--list", action="store_true")
ap.add_argument("--jump-vz", type=float, default=200.0, help="离地竖直速度超过这个算起跳（滚轮跳常常丢跳键）")
ap.add_argument("--dz", type=float, default=8.0, help="落点高/低于起跳点超过这个算上台/落差")
a = ap.parse_args()

c = Course(); D = c.D; L = c.length; k0 = c.k0
ds = np.asarray(c.demo_s); n = len(ds)
F = np.arange(k0, k0 + n)
og = D["og"][F].astype(bool) if D["og"].dtype == bool else (D["og"][F] > 0)
pos = D["org"][F].astype(np.float64); vel = D["vel"][F].astype(np.float64)
sp = np.hypot(vel[:, 0], vel[:, 1])
J = (D["btn"][F] & 2) > 0; U = (D["btn"][F] & 4) > 0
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

lad = np.asarray(getattr(c.md, "ladders", np.zeros((0, 10))), np.float64)
onlad = np.zeros(n, bool)
for b in lad:
    mn, mx = b[0:3] - 4, b[3:6] + 4
    onlad |= ((pos[:, 0] + 16 > mn[0]) & (pos[:, 0] - 16 < mx[0]) & (pos[:, 1] + 16 > mn[1]) & (pos[:, 1] - 16 < mx[1])
              & (pos[:, 2] + 36 > mn[2]) & (pos[:, 2] - 36 < mx[2]))
onlad &= ~og
jump_ = np.r_[False, np.linalg.norm(np.diff(pos, axis=0), axis=1) > 30]   # 传送 / 录像接缝

# 每次离地：j = 第一帧在空中；同时找这段空中的落地帧
offs = [j for j in range(1, n) if (og[j - 1] or onlad[j - 1]) and not og[j] and not onlad[j]]
air_end = {}
for j in offs:
    e = j
    while e < n and not og[e] and not onlad[e]:
        e += 1
    air_end[j] = e


def jumped(j):
    return bool(J[max(0, j - 3):j + 1].any() or vel[j, 2] > a.jump_vz)


def ducktap(j):
    """没按跳、蹲键刚松开（或刚按下又松开），人被弹离地：离地时竖直速度不大、位置往上抬"""
    return (not jumped(j)) and U[max(0, j - 4):j + 1].any() and not U[min(n - 1, j + 2)] and pos[j, 2] - pos[j - 1, 2] > 4


rows = []
prev = None   # 上一次离地的记录
for j in offs:
    e = air_end[j]
    g0 = j - 1
    while g0 > 0 and og[g0 - 1]:
        g0 -= 1
    glen = j - g0 if og[j - 1] else 0
    land_dz = (pos[min(e, n - 1), 2] - pos[j - 1, 2]) if e < n else 0.0
    if jump_[j - 1:e + 1].any():   # 只看这一跳的空中（之前看整段地面，站久了碰上一个接缝就整跳作废）
        kind = "传送/接缝"
    elif onlad[j - 1]:
        kind = "LadderJump" if J[max(0, j - 3):j + 1].any() else "离梯"   # 梯子上爬速 276 > 200，不能用竖直速度判断起跳
    elif ducktap(j):
        kind = "蹲点"
    elif not jumped(j):
        kind = "走下"
    elif glen >= 10:
        kind = "LJ"
    elif glen >= 3:
        kind = "慢跳"
    else:
        # 落地 ≤ 2 帧就起跳：看上一段空中是怎么来的
        taps, p = 0, prev
        while p is not None and p["kind"] == "蹲点" and p["e"] >= g0 - 3:
            taps += 1; p = p["prev"]
        stand_up = prev is not None and U[prev["j"]:prev["e"]].any() and not U[max(0, prev["e"] - 2):prev["e"]].any()
        if taps:
            kind = ("S" if stand_up else "") + ("CJ" if taps == 1 else "DCJ" if taps == 2 else "MCJ")
        elif prev is not None and prev["kind"] in ("走下",):
            kind = "WJ"
        elif prev is not None and prev["kind"] in ("离梯", "LadderJump"):
            kind = "Ladder BJ"
        elif prev is not None and prev["kind"] in ("BJ", "SBJ", "Multi BJ", "Up BJ", "Drop BJ"):
            kind = "Multi BJ"
        else:
            kind = "SBJ" if stand_up else "BJ"
        # 蹲点两次后走下再连跳 = DD WJ
        if kind == "WJ" and prev is not None and prev["prev"] is not None and prev["prev"]["kind"] == "蹲点":
            kind = "DD WJ"
    if kind == "LJ" and land_dz > a.dz:
        kind = "HJ"
    elif kind == "LJ" and land_dz < -a.dz:
        kind = "Drop LJ"
    elif kind in ("BJ", "SBJ") and land_dz > a.dz:
        kind = "Up " + kind
    elif kind in ("BJ", "SBJ", "CJ", "DCJ", "MCJ") and land_dz < -a.dz:
        kind = "Drop " + kind
    rec = dict(j=j, e=e, kind=kind, glen=glen, v0=sp[j - 1], dz=land_dz, prev=prev)
    rows.append(rec)
    prev = rec

cnt = Counter(r["kind"] for r in rows)
real = [r for r in rows if r["kind"] not in ("蹲点", "走下", "离梯", "传送/接缝")]
print(f"{os.environ.get('KZ_MAP', '?')}：离地 {len(rows)} 次，其中真正的跳 {len(real)} 次")
order = ["LJ", "HJ", "Drop LJ", "慢跳", "BJ", "Up BJ", "Drop BJ", "Multi BJ", "SBJ", "Up SBJ", "Drop SBJ",
         "CJ", "DCJ", "MCJ", "SCJ", "SDCJ", "SMCJ", "Drop CJ", "Drop DCJ", "Drop MCJ", "WJ", "DD WJ",
         "LadderJump", "Ladder BJ", "蹲点", "走下", "离梯", "传送/接缝"]
for k in order + sorted(set(cnt) - set(order)):
    if cnt.get(k):
        vs = [r["v0"] for r in rows if r["kind"] == k]
        print(f"  {k:10s} {cnt[k]:4d}   起跳速 中位 {np.median(vs):4.0f}")
if a.list:
    for r in rows:
        print(f"  {pct[r['j']]:6.2f}%  {r['kind']:10s} 地上{r['glen']:3d}帧 起跳速{r['v0']:4.0f} 落差{r['dz']:+5.0f}")
if a.out:
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez_compressed(a.out, pct=np.array([pct[r["j"]] for r in rows]), kind=np.array([r["kind"] for r in rows]),
                        frame=np.array([r["j"] + k0 for r in rows]), land_frame=np.array([r["e"] + k0 for r in rows]),
                        ground=np.array([r["glen"] for r in rows]), v0=np.array([r["v0"] for r in rows]),
                        dz=np.array([r["dz"] for r in rows]))
    print(f"→ {a.out}")
