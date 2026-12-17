"""synergy 开局（用户 12-15）：闸门用户手动先按好；AI 从上面高台（but1 旁）起跑，往东跳下去路过计时按钮（插件路过时按 E），
不停连跳往南穿过闸门，接上世界纪录路线。这里用简单的脚本控制（W + 朝目标转 + 落地就跳）在模拟器里跑出一条真能走通的线，
存成录像格式 npz，mapenv 的 prefix_demo 把它接到路线最前面。
用法：KZ_MAP=kz_synergy_x python make_syn_prefix.py --out runs/search/syn_prefix.npz"""
import argparse, math, os
import numpy as np
from kzsim import Params, Sim
from mapdata import MapData
from mapenv import MAPS
from demo import IN_JUMP, IN_FORWARD, IN_MOVELEFT, IN_MOVERIGHT

ap = argparse.ArgumentParser(); ap.add_argument("--out", default="runs/search/syn_prefix.npz")
ap.add_argument("--start", default="-591,-3082,-3740"); ap.add_argument("--via", default="-405,-3090")
ap.add_argument("--to", default="-372,-3205;-345,-3245"); ap.add_argument("--reach", type=float, default=48.0)
a = ap.parse_args()
BTN = (np.array([-392., -3080., -3840.]) - 1, np.array([-376., -3064., -3792.]) + 1)   # 计时按钮 absmin/absmax（bmodel 各扩 1）
m = MAPS["kz_synergy_x"]; md = MapData(m["bsp"])
sim = Sim(1, Params(episode_frames=10 ** 7, auto_reset=0)); sim.load_map(md)
x, y, z = map(float, a.start.split(","))
tx, ty = map(float, a.via.split(","))
yaw0 = math.degrees(math.atan2(ty - y, tx - x))
sim.set_state(x=x, y=y, z=z, vx=0, vy=0, vz=0, onground=1.0, oldjump=0.0, yaw=math.radians(yaw0))
targets = [tuple(map(float, a.via.split(",")))] + [tuple(map(float, p.split(","))) for p in a.to.split(";")]
rec = {k: [] for k in ("org", "vel", "yaw", "og", "btn", "fm", "sm", "fuser2", "msec")}
ti = 0; pressed = None; prev_jump = False
for t in range(400):
    s = sim.state(); o = np.array([s["x"], s["y"], s["z"]])
    d_btn = float(np.linalg.norm(o - np.clip(o, *BTN)))
    if pressed is None and d_btn <= a.reach: pressed = t
    if ti == 0 and pressed is not None: ti = 1
    gx, gy = targets[ti]
    if ti >= 1 and math.hypot(gx - o[0], gy - o[1]) < 24 and ti < len(targets) - 1: ti += 1
    if ti == len(targets) - 1 and math.hypot(gx - o[0], gy - o[1]) < 24:
        break
    want = math.degrees(math.atan2(gy - o[1], gx - o[0]))
    sp = math.hypot(s["vx"], s["vy"]); og = s["onground"] > 0.5
    if og and (o[2] > -3760 or (sp < 240 and t < 60)):   # 高台上只跑不跳：走下边缘掉进坑里（跳下去会飞太高，够不着按钮）
        yw, fm, sm, jump = want, 250.0, 0.0, False
    elif og:                                   # 落地当帧就跳
        yw, fm, sm, jump = want, 250.0, 0.0, not prev_jump
    else:                                      # 空中左右平移 + 转视角（同真人加速转弯）
        va = math.degrees(math.atan2(s["vy"], s["vx"])); diff = (want - va + 180) % 360 - 180
        th = math.degrees(math.acos(min(1.0, 30.0 / max(sp, 30.0))))
        side = (1 if diff > 0 else -1) if abs(diff) > 4 else (1 if t % 2 else -1)
        if abs(diff) > 4: th = 90.0                # 要转弯：垂直于速度推（转得最快）
        if side > 0: yw, fm, sm = va + th - 90, 0.0, -250.0
        else: yw, fm, sm = va - th + 90, 0.0, 250.0
        jump = False
    btn = (IN_FORWARD if fm > 0 else 0) | (IN_MOVELEFT if sm < 0 else 0) | (IN_MOVERIGHT if sm > 0 else 0) | (IN_JUMP if jump else 0)
    rec["org"].append(o); rec["vel"].append([s["vx"], s["vy"], s["vz"]]); rec["yaw"].append(yw % 360); rec["og"].append(og)
    rec["btn"].append(btn | (32 if t == 0 else 0)); rec["fm"].append(fm); rec["sm"].append(sm); rec["fuser2"].append(s["fuser2"]); rec["msec"].append(10)
    sim.cmd(0, yw, fm, sm, btn, 10)
    prev_jump = jump
    if t % 10 == 0: print(t, o.round(0).tolist(), "v", round(math.hypot(s['vx'], s['vy'])), "离按钮", round(d_btn, 1), "目标", ti)
print("路过计时按钮（≤%.0f）：" % a.reach, f"第 {pressed} 帧" if pressed is not None else "没有！", "，共", len(rec["org"]), "帧，终点", rec["org"][-1].round(0).tolist())
np.savez_compressed(a.out, **{k: np.asarray(v) for k, v in rec.items()}, press_frame=-1 if pressed is None else pressed)
