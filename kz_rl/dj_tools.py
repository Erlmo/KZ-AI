"""照录像按键的攀岩老师（climb_expert.DemoJump）自动生成 + GPU 测成功率（12-15：提速——后面的难跳不用等接力跑到，提前从录像状态做好老师）。
  python dj_tools.py pre 起% [止%]     对攀岩跳表里起点在区间内的每一跳：自动从录像取停顿点/落点，生成 runs/climb/all_dj/dj_XXXXX.npz，
                                       在录像开局上测老师成功率（写进 ok_rate），打印汇总
  python dj_tools.py eval npz starts.npy   在给定开局上测老师成功率
模块：build(c, CLrow) → dict；rate(npz, S) → 成功率
"""
import glob
import os
import sys

import numpy as np

from climb_expert import DemoJump
from kzsim import Params, STATE_FIELDS
from kzsim_gpu import GpuSim
from mapenv import Course

SF = {k: i for i, k in enumerate(STATE_FIELDS)}
OUT = "runs/climb/all_dj"


def build(c, row):
    """row：攀岩跳表一行（0 起% 1 离地% 2 落% … 20 起帧 21 离地帧 22 落帧）。返回 npz 字段，或 None"""
    D = c.D; js, jp, lp = (float(v) for v in row[:3]); f_s, f_t, f_l = (int(v) for v in row[20:23])
    og = np.asarray(D["og"]) > 0; vel = np.asarray(D["vel"], float); org = np.asarray(D["org"], float)
    spd = np.hypot(vel[:, 0], vel[:, 1])
    # 停顿点：离地前 400 帧内最后一段站稳（地上、速度<5）的开头；没有就用跳表的起帧
    f0 = f_s
    for f in range(f_t - 1, max(f_t - 400, f_s - 1, 1), -1):   # 12-15：只在这跳自己的地面段里找（以前会找到上一跳之前的停顿）
        if og[f] and spd[f] < 5:
            g = f
            while g - 1 >= f_s and og[g - 1] and spd[g - 1] < 5 and f - g < 60:
                g -= 1
            f0 = g; break
    f1 = min(f_l + 15, len(og) - 1)
    base = None; best_ok = -1
    for f in glob.glob("runs/climb/all*/*.npz") + glob.glob("runs/chain*/*_search.npz"):
        if "all_dj" in f:
            continue
        try:
            z = np.load(f); w0, w1 = (float(v) for v in z["win"])
        except Exception:
            continue
        if abs(w0 - (js - 0.02)) < 0.15 and abs(w1 - (lp + 0.01)) < 0.15 and float(z["ok_rate"]) > best_ok:
            best_ok, base = float(z["ok_rate"]), z
    if base is None:
        return None
    d = {k: base[k] for k in base.files if k not in ("obs", "act")}
    d.update(obs=np.zeros((0, 51), np.float32), act=np.zeros((0, 6), np.float32), demo_f0=f0, demo_f1=f1,
             P0=org[f0].astype(np.float32), PL=org[f_l].astype(np.float32), tmpl_ok=best_ok)
    return d


def rate(Z, S0, N=512, frames=1500, seed=0):
    c = Course(); S0 = np.asarray(S0, np.float32); LP = float(os.environ.get("KZ_YAW_LP", "0"))
    JP = DemoJump(c.D, int(Z["demo_f0"]), int(Z["demo_f1"]), Z["P0"], Z["PL"], float(Z["land_r"]), float(Z["land_dz"]),
                  via=Z["via"] if "via" in Z else None)
    prm = Params(episode_frames=10 ** 7, auto_reset=0); prm.stall_frames = 10 ** 7
    W = GpuSim(N, prm); W.load_map(c.md); W.set_route(c.route, S0); W.set_offroute(c.route_min_z, 30, 40.0)
    rows = np.random.default_rng(seed).choice(len(S0), N)
    W.map_reset_some(np.arange(N), rows.astype(np.int32))
    st = W.states().cpu().numpy().astype(np.float64); yp = np.degrees(st[:, SF["yaw"]]); tp = np.zeros(N); mem = {}
    alive = np.ones(N, bool); ok = np.zeros(N, bool); hold = np.zeros(N, int)
    for t in range(frames):
        ea, _ = JP.act(None, st, tp, LP, SF, mem)
        _, _, d = W.map_step(ea); d = d.cpu().numpy().astype(bool)
        st = W.states().cpu().numpy().astype(np.float64); yn = np.degrees(st[:, SF["yaw"]]); tp = (yn - yp + 180) % 360 - 180; yp = yn
        on = st[:, SF["onground"]] > 0
        hold = np.where(JP.on_target(st[:, :3], on) & alive & (mem["k"] >= 0), hold + 1, 0); ok |= hold >= 3
        alive &= ~d & ~ok
        if not alive.any():
            break
    return float(ok.mean())


def demo_starts(c, lo, hi):
    S = np.asarray(c.starts, np.float32); rs = np.asarray(c.route)[:, 3]
    p = rs[S[:, 10].astype(int)] / c.length * 100
    m = (p >= lo) & (p <= hi) & (S[:, 7] > 0)
    return S[m]


if __name__ == "__main__":
    if sys.argv[1] == "eval":
        z = np.load(sys.argv[2]); print("老师成功率", rate({k: z[k] for k in z.files}, np.load(sys.argv[3])))
        sys.exit()
    lo = float(sys.argv[2]); hi = float(sys.argv[3]) if len(sys.argv) > 3 else 100
    c = Course(); CL = np.load(os.environ.get("KZ_TYPES", f"runs/types/{os.environ['KZ_MAP']}_fix.npz"))["climbs"]
    os.makedirs(OUT, exist_ok=True)
    for row in CL[(CL[:, 0] >= lo) & (CL[:, 0] <= hi)]:
        js, jp, lp = (float(v) for v in row[:3])
        f = os.path.join(OUT, f"dj_{int(round(js * 100)):05d}.npz")
        if os.path.exists(f):
            print(f"{js:.2f} 已有", float(np.load(f)["ok_rate"])); continue
        d = build(c, row)
        if d is None:
            print(f"{js:.2f} 没有模板搜索结果，跳过"); continue
        S = demo_starts(c, max(js - 0.15, float(row[0]) - 0.15), js)
        if len(S) < 10:
            S = demo_starts(c, js - 0.4, jp)
        if len(S) < 10:
            print(f"{js:.2f} 录像开局太少，跳过"); continue
        try:
            r = rate(d, S)
        except Exception as e:
            print(f"{js:.2f} 测试出错 {e}"); continue
        d["ok_rate"] = r; d["dj_ok"] = r
        np.savez(f, **d)
        print(f"{js:.2f}→{lp:.2f}% 照录像老师 {r * 100:.1f}%（模板搜索 {float(d['tmpl_ok']) * 100:.0f}%，录像停顿帧 {int(d['demo_f0'])}）", flush=True)
