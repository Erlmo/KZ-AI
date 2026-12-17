"""攀岩卡点接力自动推进（12-14：9.4% 跳用这套从 0/40 过到 33/40 过）。
每一步：
  1. 主模型 + 已有专项接力，从起点跑 --n 次（带噪声），记下死在哪、沿路所有站地状态；
  2. 最常死的 0.25% 格子 → 对应的攀岩跳（runs/types/<map>.npz 的 climbs）；
  3. 用"接力自己跑到这一跳前的站地状态"搜老师（climb_search2，老师成功率是在这些真实状态上测的）；
  4. 在主模型上做单跳 DAgger（climb_dagger）→ 专项模型；接力区间 = 站地交接点 ~ 落点前一点；
  5. 加进接力，回到 1。死点不在攀岩跳上（连跳段）就停下报告。
状态：<dir>/state.json（relays），日志 <dir>/log.txt。可中断后重跑接着来。
用法：KZ_MAP=cd_666 python relay_build.py --main runs/c6F_r64/last.pt --dir runs/relay6 [--seed-relay runs/climb/c6_dgF946.pt:9.33:9.845]"""
import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter

import numpy as np
import torch

from eval_combo import combo_actions
from eval_spots import load
from kzsim import Params, Sim, STATE_FIELDS
from mapenv import Course

ap = argparse.ArgumentParser()
ap.add_argument("--main", required=True)
ap.add_argument("--dir", required=True)
ap.add_argument("--n", type=int, default=128)
ap.add_argument("--noise", type=float, default=0.5)
ap.add_argument("--steps", type=int, default=30)
ap.add_argument("--seed-relay", nargs="*", default=[])
ap.add_argument("--types", default="")
ap.add_argument("--over", default="", help="json：{\"起点%\": {\"land\": [x,y,z], \"lo\": 交接%}}，改落点（录像失误处）/ 交接点")
ap.add_argument("--par", type=int, default=3, help="同时修几跳")
ap.add_argument("--n2", type=int, default=1, help="每步多跑几批（只要 0/1）")
a = ap.parse_args()
os.makedirs(a.dir, exist_ok=True)
torch.set_num_threads(4)
LOG = os.path.join(a.dir, "log.txt")
ST = os.path.join(a.dir, "state.json")


def log(s):
    line = f"[{time.strftime('%H:%M:%S')}] {s}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


c = Course(); L = c.length; rs = np.asarray(c.route)[:, 3]
F = {k: i for i, k in enumerate(STATE_FIELDS)}
T = np.load(a.types or f"runs/types/{os.environ.get('KZ_MAP', 'cd_666')}.npz", allow_pickle=True)
CL = T["climbs"]   # 起点% 离地% 落点% ...
OVER = json.load(open(a.over, encoding="utf-8")) if a.over else {}
state = json.load(open(ST)) if os.path.exists(ST) else {"relays": list(a.seed_relay), "tried": {}}


def save():
    json.dump(state, open(ST, "w"), ensure_ascii=False, indent=1)


def rollout(relays):
    if os.environ.get("KZ_RELAY_GPU", "1") == "1":   # 12-15：GPU 模拟器（relay_gpu.py），同样时间能跑 15–25 倍的局数
        import relay_gpu
        out = relay_gpu.rollout(a.main, relays, a.n, a.noise, ground_rows=True, seconds=1000)
        return out["deaths"], out["fin"], out["rows"], out["rp"], out["re"]
    return rollout_cpu(relays)


def rollout_cpu(relays):
    """接力跑 n 次：返回 (死点进度% 列表[(p, 原因)], 完赛数, 站地状态 rows, 每行进度%)"""
    agents = [load(a.main)[0]]; ranges = []
    for r in relays:
        p, lo, hi = r.rsplit(":", 2); agents.append(load(p)[0]); ranges.append((float(lo), float(hi)))
    n = a.n
    sim = Sim(n, Params(episode_frames=100000, auto_reset=0)); sim.load_map(c.md); sim.set_route(c.route, c.starts)
    sim.set_offroute(c.route_min_z, 30, 40.0)
    si0 = int(np.argmin(np.asarray(c.start_s)))
    obs = np.stack([sim.map_reset_one(i, si0).copy() for i in range(n)])
    std = agents[0].log_std.exp().detach().numpy() * a.noise
    rng = np.random.default_rng(int(time.time()) % 100000)
    alive = np.ones(n, bool); res = [None] * n; rows, rp, re_ = [], [], []; gp = np.zeros(n)   # gp：最后一次站地时的进度%
    for t in range(100000):
        prog = sim.map_progress_all()
        mu = combo_actions(agents, ranges, obs, prog, L)
        st = sim.states(); pr = prog / L * 100
        gp = np.where(alive & (st[:, F["onground"]] > 0), pr, gp)
        if t % 3 == 0:
            m = alive & (st[:, F["onground"]] > 0) & (st[:, F["induck"]] == 0) & (st[:, F["ducking"]].astype(int) == st[:, F["usehull"]].astype(int))
            for i in np.flatnonzero(m):
                s = st[i]
                rows.append([s[F["x"]], s[F["y"]], s[F["z"]], s[F["vx"]], s[F["vy"]], s[F["vz"]], s[F["yaw"]], s[F["onground"]], s[F["fuser2"]],
                             s[F["oldjump"]], np.clip(np.searchsorted(rs, prog[i], side="right") - 1, 0, len(rs) - 2), s[F["usehull"]]])
                rp.append(pr[i]); re_.append(i)
        obs, _, d = sim.map_step(np.clip(mu + rng.standard_normal(mu.shape).astype(np.float32) * std, -1, 1)); obs = obs.copy()
        d = d.astype(bool) & alive
        for i in np.flatnonzero(d):
            res[i] = (float(sim.ep_info[i, 1]) / L * 100, int(sim.ep_info[i, 2]), float(gp[i]))
        alive &= ~d
        if not alive.any():
            break
    fin = sum(1 for r in res if r and r[1] == 4)
    deaths = [r for r in res if r and r[1] != 4]
    return deaths, fin, np.array(rows, np.float32), np.array(rp), np.array(re_)


def handoff(pt, sf, lo, P):
    """前一跳专项（第 1 遍无噪声，后 2 遍带噪声）从它自己的开局跑：进度 ≥ lo 起、落到台子 P 后 20 帧内的全部状态（含空中下落）。
    相邻两跳之间不让主模型插手（12-14：9.4% 专项交还后主模型直接在台子上起跳，下一跳专项接手时已在空中、够不着）。"""
    ag = load(pt)[0]; std = ag.log_std.exp().detach().numpy() * 0.5; rng = np.random.default_rng(0)
    S0 = np.load(sf).astype(np.float32); rows = []
    for rep_ in range(3):
        S = S0[rng.permutation(len(S0))[:300]]; n = len(S)
        sim = Sim(n, Params(episode_frames=10 ** 6, auto_reset=0)); sim.load_map(c.md); sim.set_route(c.route, S); sim.set_offroute(c.route_min_z, 30, 40.0)
        o = np.stack([sim.map_reset_one(i, i).copy() for i in range(n)])
        land_t = np.full(n, -1); alive = np.ones(n, bool)
        for t in range(500):
            with torch.no_grad():
                mu = ag.actor(ag.norm(torch.as_tensor(o))).numpy()
            o, _, d = sim.map_step(np.clip(mu + rng.standard_normal(mu.shape).astype(np.float32) * std * (rep_ > 0), -1, 1)); o = o.copy()
            alive &= ~d.astype(bool)
            st = sim.states(); prog = sim.map_progress_all(); pr = prog / L * 100
            near = (np.linalg.norm(st[:, :2] - P[None, :2], axis=1) < 60) & (st[:, F["onground"]] > 0)
            land_t = np.where((land_t < 0) & near, t, land_t)
            take = alive & (pr >= lo) & ((land_t < 0) | (t - land_t <= 20)) & (st[:, F["induck"]] == 0) & (st[:, F["ducking"]].astype(int) == st[:, F["usehull"]].astype(int))
            for i in np.flatnonzero(take):
                s_ = st[i]
                rows.append([s_[F["x"]], s_[F["y"]], s_[F["z"]], s_[F["vx"]], s_[F["vy"]], s_[F["vz"]], s_[F["yaw"]], s_[F["onground"]], s_[F["fuser2"]],
                             s_[F["oldjump"]], np.clip(np.searchsorted(rs, prog[i], side="right") - 1, 0, len(rs) - 2), s_[F["usehull"]]])
            if not alive.any():
                break
    return np.array(rows, np.float32).reshape(-1, 12)


def run(cmd, logf):
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    with open(logf, "w") as f:
        return subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)


def last_line(f, key):
    ls = [l for l in open(f, encoding="utf-8", errors="ignore") if key in l]
    return ls[-1].strip() if ls else ""


import threading
LOCK = threading.Lock(); GPU_LOCK = threading.Lock()
meta = state.setdefault("meta", {})


def fix_one(k, cnt, rel, score):
    global R, RP, RE
    js, jp, lp = float(CL[k, 0]), float(CL[k, 1]), float(CL[k, 2])
    key = f"{js:.2f}"
    tries = state["tried"].get(key, 0)
    if tries >= 2:
        log(f"  {js:.2f}–{lp:.2f}% 这跳已经做过 {tries} 次还是最常死，先跳过"); return ('skip', key)
    prev_l = max([float(x) for x in CL[:, 2] if float(x) < js + 0.01] or [0.0])   # 这跳起点之前最近的落点（上一跳）
    lo = max(js - 0.1, prev_l + 0.03)
    ov = OVER.get(key, {})
    if "lo" in ov:
        lo = float(ov["lo"])
    if "jp" in ov:   # 收集交接状态的窗口上限（台子在路线上跨得长：落地点进度可能超过"离地%"）
        jp = float(ov["jp"])
    # 交接状态：每条轨迹进入 [lo, 离地] 后最先的 6 个站地状态（专项真正接手时的样子：刚落地、在退步）
    # 不能用整段助跑的全部站地状态——那些大多已在助跑途中，接手那一刻的状态练得太少（12-14：DAgger 63%，接力只 15%）
    m = (RP >= lo) & (RP <= jp)
    idx = np.flatnonzero(m); first = []
    for e in np.unique(RE[idx]):
        first.extend(idx[RE[idx] == e][:6])
    S = R[np.array(first, int)] if first else R[:0]
    if len(S) < 30 and "lo" not in ov:   # 12-15：卡在上一跳落点台子上（进度还没到 落点+0.03）→ 从落点前一点开始收
        lo = prev_l - 0.03
        m = (RP >= lo) & (RP <= jp); idx = np.flatnonzero(m); first = []
        for e in np.unique(RE[idx]):
            first.extend(idx[RE[idx] == e][:6])
        S = R[np.array(first, int)] if first else R[:0]
    # 前一跳有专项、而且它交还点就在这跳前面：直接接它（不让主模型插手），开局 = 它落地那一刻的状态
    chained = False
    prev = [r.rsplit(":", 2) for r in rel]
    prev = [(pp, float(l_), float(h_)) for pp, l_, h_ in prev if prev_l - 0.05 <= float(h_) <= js + 0.05 and pp in meta]
    if prev and "lo" not in ov:
        pp, _, ph = max(prev, key=lambda x: x[2])
        Sh = handoff(pp, meta[pp]["starts"], ph - 0.007, np.array(meta[pp]["land"]))
        log(f"  接在 {os.path.basename(pp)} 后面（交接 {ph:.3f}%）：它落地那一刻的状态 {len(Sh)} 个（站地 {int((Sh[:, 7] > 0).sum()) if len(Sh) else 0}）")
        if (Sh[:, 7] > 0).sum() >= 30:
            S, lo, chained = Sh, ph, pp
    log(f"  攀岩跳 {js:.2f}→离地 {jp:.2f}→落 {lp:.2f}%；交接站地状态 {len(S)} 个（{lo:.2f}–{jp:.2f}%）")
    if len(S) < 30:
        log("  站地状态太少（接力到不了这跳前），先跳过"); return ('skip', key)
    tag = f"j{int(round(js * 100)):05d}_{tries}"
    sf = os.path.join(a.dir, tag + "_starts.npy"); np.save(sf, S)
    jf = os.path.join(a.dir, tag + ".npz")
    win = f"{js - 0.02:.2f}-{lp + 0.01:.2f}"
    head = [sys.executable, "-W", "ignore", "climb_search2.py", "--win", win, "--starts", sf, "--start-win", "0-100" if chained else f"{lo - 0.01:.2f}-{jp + 0.01:.2f}",
            "--pop", "512", "--reps", "8", "--iters", "40"]
    # 起步参数：以前搜过这跳（窗口覆盖离地~落点）里成功率最高的那组；没有就照录像
    import glob as _g
    best_init, best_ok = None, -1.0
    for f in _g.glob("runs/climb/all*/*.npz") + _g.glob(os.path.join(a.dir, "*.npz")):
        if "all_dj" in f or os.path.basename(f).startswith("d"):
            continue
        try:
            z = np.load(f)
            w0, w1 = (float(v) for v in z["win"]); r = float(z["ok_rate"])
        except Exception:
            continue
        if w0 <= jp and w1 >= lp - 0.05 and w0 >= js - 0.3 and r > best_ok and len(z["best"]) >= 11:
            best_ok, best_init = r, z["best"]
    init = ["--init=" + ",".join(f"{v:.3f}" for v in best_init)] if best_init is not None else []
    if init:
        log(f"  起步参数：以前搜过的最好一组（当时 {best_ok * 100:.0f}%）")
    if "run_dir" in ov:
        head += ["--run-dir", str(ov["run_dir"])]
    if "stamina" in ov:
        head += ["--stamina", str(ov["stamina"])]
        log(f"  起跑前等体力恢复（fuser2 ≤ {ov['stamina']}，用户：一步一步跳不要连跳）")
    if "land" in ov:
        head += ["--land", ",".join(str(v) for v in ov["land"])]
        log(f"  落点改成 {ov['land']}（录像在这里点地再跳是失误）")
    djf = f"runs/climb/all_dj/dj_{int(round(js * 100)):05d}.npz"; dj_ok = -1.0
    if os.path.exists(djf) and float(np.load(djf)["dj_ok"]) >= 0.4:   # 12-15：提前从录像做好的照录像老师（模板搜不出来的跳常常它能行）
        import dj_tools
        zz = np.load(djf); dd = {kk: zz[kk] for kk in zz.files}
        with GPU_LOCK:
            dj_ok = dj_tools.rate(dd, S)
        log(f"  {key} 照录像老师在接力真实状态上 {dj_ok * 100:.1f}%（录像开局 {float(dd['dj_ok']) * 100:.0f}%）")
    if dj_ok >= 0.6:
        dd["ok_rate"] = dj_ok; np.savez(jf, **dd); ok = dj_ok
    else:
        run(head + ["--out", jf] + init, jf[:-4] + "_search_log.txt")
        ok = float(np.load(jf)["ok_rate"]) if os.path.exists(jf) else 0.0
        if dj_ok > ok:
            dd["ok_rate"] = dj_ok; np.savez(jf, **dd); ok = dj_ok
    if ok < 0.5 and os.path.exists(jf) and "demo_f0" not in np.load(jf).files:   # 再从最好参数细搜一次
        b = np.load(jf)["best"]
        run(head + ["--out", jf[:-4] + "b.npz", "--init=" + ",".join(f"{v:.3f}" for v in b)],
            jf[:-4] + "b_search_log.txt")
        if os.path.exists(jf[:-4] + "b.npz") and float(np.load(jf[:-4] + "b.npz")["ok_rate"]) > ok:
            jf = jf[:-4] + "b.npz"; ok = float(np.load(jf)["ok_rate"])
    log(f"  老师（在接力真实状态上）{ok * 100:.1f}%")
    with LOCK:
        state["tried"][key] = tries + 1; save()
    if ok < 0.1:
        log("  老师搜不出来，这跳要人工看录像，先跳过"); return ('skip', key)
    out = os.path.join(a.dir, tag + ".pt")
    run([sys.executable, "-W", "ignore", "climb_dagger.py", "--model", a.main, "--jump", jf, "--starts", sf, "--out", out,
         "--envs", "2048", "--mb", "16384", "--iters", "8", "--beta-decay", "0.8", "--lr", "3e-4", "--ema", "0.995", "--renorm", "--epochs", "6"] + (["--pre-model", chained] if chained else []), out[:-3] + "_dagger_log.txt")
    if not os.path.exists(out):
        log("  DAgger 失败（看 " + out[:-3] + "_dagger_log.txt），先跳过"); return ('skip', key)
    import re as _re
    lls = [l_ for l_ in open(out[:-3] + "_dagger_log.txt", encoding="utf-8", errors="ignore") if "学生自己" in l_ and "轮" in l_]
    ll = max(lls, key=lambda l_: float((_re.search(r"确定性 ([0-9.]+)%", l_) or [0, 0])[1])) if lls else ""   # 存下来的是最好那轮
    log(f"  {key} 专项最好一轮 " + ll.strip())
    mdet = _re.search(r"确定性 ([0-9.]+)%", ll or "")
    m0 = _re.search(r"老师 ([0-9.]+)%", open(out[:-3] + "_dagger_log.txt", encoding="utf-8").read())
    tch = float(m0.group(1)) if m0 else 100.0   # DAgger 开局上的老师成功率（接空中状态时开局本身就有一部分救不回来）
    if mdet and float(mdet.group(1)) < min(50, 0.8 * tch):   # 学生太差就不放进接力（12-15：10.44 跳学生 2% 放进去后接力最远从 43.5% 掉到 11.5%）
        log(f"  {key} 学生只有 {mdet.group(1)}%，不放进接力"); return ('none', key)
    return ('add', key, os.path.join(a.dir, f"j{int(round(js * 100)):05d}_"), f"{out}:{lo:.3f}:{lp - 0.005:.3f}", out,
            {"starts": sf, "land": [float(v) for v in np.load(jf)["PL"]]})


for step in range(a.steps):
    rel = state["relays"]
    deaths, fin, R, RP, RE = rollout(rel)
    if a.n2 > 0:   # 多跑一批，交接状态多一些
        d2, f2, R2, RP2, RE2 = rollout(rel); R = np.r_[R, R2]; RP = np.r_[RP, RP2]; RE = np.r_[RE, RE2 + a.n]
    far = sorted(p for p, *_ in deaths)
    score = (sum(far) + 100.0 * fin) / max(len(far) + fin, 1)   # 平均进度%（完赛算 100）
    pv = state.get("prev")
    if pv and score < pv["score"] - 0.5:   # 上一步换上的专项让接力变差：退回（12-15 夜里 18.94 换专项后最远从 43.5% 退到 19.2%）
        log(f"第 {step + 1} 步：平均进度 {score:.2f}% < 换之前 {pv['score']:.2f}%，退回上一步的接力（{pv['key']} 这跳先跳过）")
        state["relays"] = pv["relays"]; state.setdefault("skip", []).extend(pv["key"].split(",")); state["prev"] = None; save(); continue
    state["prev"] = None
    log(f"第 {step + 1} 步：专项 {len(rel)} 个，从起点 {a.n} 次完赛 {fin}，死点中位 {np.median(far) if far else 100:.2f}% 最远 {max(far) if far else 100:.2f}%")
    if fin > 0:
        log(f"  ★ 完赛 {fin}/{a.n}")
        open(os.path.join(a.dir, "FINISHED"), "a").write(f"{time.strftime('%m-%d %H:%M')} {fin}/{a.n} " + " ".join(rel) + "\n")
    if not deaths:
        break
    bins = Counter(round(p // 0.25 * 0.25, 2) for p, *_ in deaths)
    pd, cnt = bins.most_common(1)[0]
    log(f"  最常死：{pd:.2f}–{pd + 0.25:.2f}%（{cnt} 次）；死点分布 " + " ".join(f"{k:.2f}×{v}" for k, v in sorted(bins.items())[:12]))
    # 每个死点归到一个攀岩跳：起点−0.1 ≤ 死点 ≤ 落点+0.03 的里面起点最晚的（两跳挨着时归后一跳；
    # 12-14：按 0.25% 格子找"落点最近"会把 10.20–10.25 死在 B 跳的算成 A 跳，A 练到 98% 还被当成最常死）
    def which(g):   # 死前最后站地位置 g 之后、下一个还没到的落点属于哪跳（已落地的那跳算成功）；下一跳起点离 g 超过 1% = 连跳段
        ks = [k for k in range(len(CL)) if CL[k, 2] > g + 0.03]   # 站在落点台子上时进度可能比落点%略小
        if not ks:
            return -1
        k = min(ks, key=lambda k: CL[k, 2])
        k = k if CL[k, 0] <= g + 1.0 else -1
        asj = OVER.get(f"{CL[k, 0]:.2f}", {}).get("as") if k >= 0 else None   # 人工指定：死在这跳其实是前一跳没跳上去（落到下层）
        if asj is not None:
            k2 = int(np.argmin(np.abs(CL[:, 0] - float(asj))))
            tag2 = os.path.join(a.dir, f"j{int(round(CL[k2, 0] * 100)):05d}_")
            if not any(r.startswith(tag2) for r in state["relays"]):   # 被指定的那跳还没专项才改归
                k = k2
        return k
    # 按死前最后一次站地的位置归跳（最远进度不行：从台子摔下去时身体会飞过下一跳起点，被算到下一跳）
    jc = Counter(which(g) for _, _, g in deaths)
    log("  按攀岩跳归类：" + " ".join(f"{('连跳段' if k < 0 else f'{CL[k, 0]:.2f}')}×{v}" for k, v in jc.most_common(6)))
    skip = state.setdefault("skip", [])   # 做不下去的跳：先跳过去做别的（12-15 夜里无人值守）
    cl_ = [(k_, v_) for k_, v_ in jc.most_common() if k_ >= 0 and v_ >= 5 and f"{CL[k_, 0]:.2f}" not in skip]
    if not cl_:
        log("  剩下的死都在连跳段（不是攀岩跳），停下"); break
    if jc.most_common(1)[0][0] < 0:
        log(f"  最常死在连跳段（{jc[-1]} 次，留给主模型），先做攀岩跳")
    # 12-15：最常死的前 a.par 跳同时修（显卡够），都修完再一起放进接力
    todo = cl_[:a.par]
    import concurrent.futures as _cf
    with _cf.ThreadPoolExecutor(len(todo)) as ex:
        res_ = list(ex.map(lambda kc: fix_one(kc[0], kc[1], rel, score), todo))
    added = []
    newrel = list(rel)
    for r_ in res_:
        if r_[0] == "skip":
            skip.append(r_[1])
        elif r_[0] == "add":
            _, key, pre, ent, out, mt = r_
            newrel = [x for x in newrel if not x.startswith(pre)] + [ent]; meta[out] = mt; added.append(key)
    if added:
        state["prev"] = {"relays": list(rel), "score": score, "key": ",".join(added)}
        state["relays"] = newrel
        log("  放进接力：" + " ".join(added))
    save()
log("结束：接力 " + " ".join(state["relays"]))
