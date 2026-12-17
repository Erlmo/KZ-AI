"""物理正确性检查：平地上和 GoldSrc 公式的理论值对比；地图上检查碰撞、台阶、bhop 方块和传送。

注意：玩家 z 是碰撞盒中心，站立时脚底 = z - 36。
"""
import math
import os
import time

import numpy as np

from bots import run_scripted
from kzsim import Params, Sim, ACT_DIM

FAILS = []
FEET = 36.0


def check(name, got, want, tol):
    ok = abs(got - want) <= tol
    print(f"[{'OK ' if ok else 'FAIL'}] {name}: {got:.4f}（期望 {want:.4f} ± {tol}）")
    if not ok:
        FAILS.append(name)


def check_true(name, cond, detail=""):
    print(f"[{'OK ' if cond else 'FAIL'}] {name} {detail}")
    if not cond:
        FAILS.append(name)


def act(turn=0.0, fwd=0.0, side=0.0, jump=-1.0, duck=-1.0, shoot=-1.0):
    return np.array([[turn, fwd, side, jump, duck, shoot]], np.float32)   # ACT_DIM 6：最后一维是开枪


def speed2d(st):
    return math.hypot(st["vx"], st["vy"])


def big_params():
    return Params(episode_frames=100000)


print("== 平地 ==")
# 1. 地面按住 W：稳态速度 = maxspeed
sim = Sim(1, big_params()); sim.reset()
for _ in range(200):
    sim.step(act(fwd=1))
check("地面按 W 2 秒后的速度", speed2d(sim.state()), 250.0, 1e-3)

# 2. 原地跳：高度 45，滞空约 67 帧
sim = Sim(1, big_params()); sim.reset()
sim.step(act(jump=1))
peak, frames = 0.0, 1
while sim.state()["onground"] < 0.5:
    sim.step(act(jump=-1))
    peak = max(peak, sim.state()["z"] - FEET)
    frames += 1
check("原地跳最高点", peak, 45.0, 0.2)
check("原地跳滞空帧数", frames, 67, 1)

# 3. 体力：落地立刻再跳更低
sim.step(act(jump=1))
peak2 = 0.0
while sim.state()["onground"] < 0.5:
    sim.step(act(jump=-1))
    peak2 = max(peak2, sim.state()["z"] - FEET)
check_true("连续第二跳更低（体力机制）", peak2 < 40, f"高度 {peak2:.2f}")

# 4. 按住跳不放不会自动连跳
sim = Sim(1, big_params()); sim.reset()
for _ in range(150):
    sim.step(act(jump=1))
check_true("按住跳不放，落地后停在地面", sim.state()["onground"] > 0.5)

# 5. bhop 上限：320 起跳 → 240
sim = Sim(1, big_params()); sim.reset()
sim.set_state(vx=320.0, onground=1.0)
sim.step(act(jump=1))
check("320 速起跳后的水平速度", speed2d(sim.state()), 240.0, 0.1)

# 6. 空中加速一帧（airaccelerate 10）：wishdir ⟂ 速度时加速量 = 10*250*0.01 = 25
sim = Sim(1, big_params()); sim.reset()
sim.set_state(z=FEET + 30.0, vx=250.0, vz=100.0, onground=0.0, oldjump=1.0, yaw=0.0)
sim.step(act(side=1))
check("空中按 D 一帧（v=250，airaccelerate 10）", speed2d(sim.state()), math.hypot(250, 25), 1e-2)

# 7. 脚本机器人
sim = Sim(1, Params(auto_reset=0))
traj = run_scripted(sim, 400)
dist, top = traj[-1]["x"], max(speed2d(s) for s in traj)
print(f"[INFO] 脚本机器人 4 秒跑了 {dist:.1f} 单位，最高速度 {top:.1f}")
check_true("脚本机器人速度不超过上限且能跑起来", top < 300.5 and dist > 900)

print("\n== 蹲 ==")
# 9. 地面按住蹲：0.4 秒后完全蹲下，中心下移 18（脚还在地上），视角高 12
sim = Sim(1, big_params()); sim.reset()
for _ in range(39):
    sim.step(act(duck=1))
mid = sim.state()
for _ in range(10):
    sim.step(act(duck=1))
st = sim.state()
check_true("下蹲过程中碰撞盒还是站立的", mid["usehull"] == 0 and mid["induck"] == 1, f"view_ofs {mid['view_ofs']:.2f}")
check_true("0.4 秒后完全蹲下", st["ducking"] == 1 and st["usehull"] == 1)
check("蹲下后中心高度（脚底仍在 0）", st["z"], 18.0, 0.05)
check("蹲下后视角高度", st["view_ofs"], 12.0, 1e-4)

# 10. 蹲着走：速度 = 250 × 0.333
for _ in range(200):
    sim.step(act(fwd=1, duck=1))
check("蹲着按 W 的速度", speed2d(sim.state()), 250 * 0.333, 0.05)

# 11. 松开蹲：站起来，中心回到 36
for _ in range(3):
    sim.step(act())
st = sim.state()
check_true("松开蹲后站起", st["ducking"] == 0 and st["usehull"] == 0 and abs(st["z"] - 36) < 0.05, f"z={st['z']:.3f}")

# 12. 空中蹲：立刻换成蹲的碰撞盒，中心不动 → 脚抬高 18
sim = Sim(1, big_params()); sim.reset()
sim.step(act(jump=1))
for _ in range(20):
    sim.step(act())
before = sim.state()
sim.step(act(duck=1))
after = sim.state()
feet_before = before["z"] - 36
feet_after = after["z"] - 18
check_true("空中按蹲立刻蹲下", after["ducking"] == 1 and after["usehull"] == 1)
check("空中蹲脚抬高的距离（扣除这一帧本身的上升）", feet_after - feet_before - (after["z"] - before["z"]), 18.0, 0.01)

# 13. 空中一直蹲着，下落到脚离地不足 18 时才松开：站立碰撞盒会插进地面，起不来，继续蹲着
for _ in range(200):
    st = sim.state()
    if st["vz"] < 0 and st["z"] - 18 < 10:
        break
    sim.step(act(duck=1))
sim.step(act())  # 松开蹲
st = sim.state()
check_true("离地不到 18 单位时起身被挡住", st["ducking"] == 1 and st["usehull"] == 1,
           f"脚底高度 {st['z'] - 18:.2f}，ducking={st['ducking']:.0f}")

# 14. ducktap：地面按一帧蹲马上松开，中心被抬高 18（CS 的"双蹲"技巧）
sim = Sim(1, big_params()); sim.reset()
for _ in range(5):
    sim.step(act())
sim.step(act(duck=1))
sim.step(act())
check("ducktap 后中心高度", sim.state()["z"], 36.0 + 18.0, 0.1)

# 8. 性能
n = 1024
sim = Sim(n, Params()); sim.reset()
a = np.random.uniform(-1, 1, (n, ACT_DIM)).astype(np.float32)
t = time.perf_counter()
for _ in range(1000):
    sim.step(a)
print(f"[PERF] 平地 {n} 个环境：{n * 1000 / (time.perf_counter() - t) / 1e6:.2f} M 步/秒（OpenMP 多线程）")

MAP = "maps/bkz_goldbhop/bkz_goldbhop.bsp"
if os.path.exists(MAP):
    from mapdata import MapData
    print("\n== 地图 bkz_goldbhop ==")
    md = MapData(MAP)
    print("[INFO]", md.summary())
    sim = Sim(1, big_params()); sim.load_map(md); sim.reset()

    # 9. 出生点落地：脚底应在地面上（z - 36 是整数地面高度附近）
    for _ in range(100):
        sim.step(act())
    st = sim.state()
    check_true("出生后落到地面", st["onground"] > 0.5, f"z={st['z']:.3f}，脚底 {st['z'] - FEET:.3f}")
    floor = st["z"] - FEET

    # 10. 往下扫掠应撞到地面，法线朝上
    tr = sim.trace([st["x"], st["y"], st["z"] + 10], [st["x"], st["y"], st["z"] - 100])
    check_true("向下扫掠撞到地面", tr["fraction"] < 1 and tr["normal"][2] > 0.99,
               f"fraction {tr['fraction']:.3f} 法线 {np.round(tr['normal'], 3).tolist()}")

    # 11. 一直往 -x 走（起点区西边是墙）：应被挡住，且不会穿墙
    sim.set_state(x=st["x"], y=st["y"], z=st["z"], vx=0, vy=0, vz=0, yaw=math.pi)
    xs = []
    for _ in range(300):
        sim.step(act(fwd=1))
        xs.append(sim.state()["x"])
    check_true("撞墙后停住", abs(xs[-1] - xs[-50]) < 0.01 and sim.state()["onground"] > 0.5,
               f"最终 x={xs[-1]:.2f}，最后 50 帧位移 {abs(xs[-1] - xs[-50]):.3f}")

    # 12. 传送：把玩家放到第一个传送区上方，下落后应被传到目的地
    tp = md.tele[0]
    cx, cy = (tp[0] + tp[3]) / 2, (tp[1] + tp[4]) / 2
    sim.set_state(x=cx, y=cy, z=tp[5] + 40, vx=0, vy=0, vz=0, onground=0)
    hit = 0
    for _ in range(200):
        sim.step(act())
        hit = hit or sim.teleported()
    st = sim.state()
    check_true("掉进传送区后被传回检查点", hit > 0 and abs(st["x"] - tp[6]) < 1 and abs(st["y"] - tp[7]) < 1,
               f"传送 {hit}，位置 ({st['x']:.1f},{st['y']:.1f},{st['z']:.1f})，目的地 {tp[6:9].tolist()}")

    # 13. bhop 方块：站上去应开始下沉
    door_rows = [k for k, lab in enumerate(md.ent_info) if lab == "func_door"]
    e = md.ents[door_rows[0]]
    mins, maxs = e[5:8], e[8:11]
    sim.set_state(x=(mins[0] + maxs[0]) / 2, y=(mins[1] + maxs[1]) / 2, z=maxs[2] + FEET + 0.5,
                  vx=0, vy=0, vz=0, onground=0)
    sim.reset_doors = None
    for _ in range(5):
        sim.step(act())
    dp = sim.door_pos()
    check_true("站上 bhop 方块后方块开始下沉", dp.max() > 0, f"下沉距离 {dp.max():.2f}")

    # 14. 地图上的性能
    n = 1024
    sim = Sim(n, Params()); sim.load_map(md); sim.reset()
    a = np.random.uniform(-1, 1, (n, ACT_DIM)).astype(np.float32)
    t = time.perf_counter()
    for _ in range(300):
        sim.step(a)
    print(f"[PERF] 地图上 {n} 个环境：{n * 300 / (time.perf_counter() - t) / 1e6:.2f} M 步/秒（OpenMP 多线程）")

print("\n全部通过" if not FAILS else f"\n失败：{FAILS}")
