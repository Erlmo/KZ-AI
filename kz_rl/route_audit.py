"""路线体检：自动找录像里的失误 / 可以直接连跳过去的地方，再用 GPU 接力搜索验证能不能剪。

候选（只看录像轨迹，几秒钟）：
  回头  —— 走了 >1 秒又回到 48 单位以内的老位置（绕圈、回头补跳、坐升降台回来）。dyd 手工剪的三刀就是这种。
  捷径  —— 两帧直线 48–350 单位、中间路程 >2.5 倍直线 + 200，终点不比起点高 40 以上，直线不穿墙。
  减速  —— 只报告、不剪：落地停留 ≥0.3 秒且水平速度掉到 <60% 的前 1 秒最高速。
验证（--verify）：每个回头/捷径候选按 cut_seams 剪进路线（KZ_CUT_SEAMS 环境变量），
  从剪口前 --pre% 搜到剪口后 --post%，跑 --seeds 个种子；全过 = 可以剪，部分过 = 脆弱（交给人决定），全挂 = 不剪。

用法：
  KZ_MAP=dyd_bhop python route_audit.py --raw              只列候选（--raw：不应用已登记的 cut_seams，看原始录像）
  KZ_MAP=dyd_bhop python route_audit.py --raw --verify     候选 + 搜索验证（结果存 runs/audit/<图>[_raw].json）
  KZ_MAP=xxx python route_audit.py --verify --notes        验证结果写进 viewer/notes/<图>.json，类型"待确认"（训练不读，3D 回放里看）
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--raw", action="store_true", help="看原始录像（不应用 mapenv 里登记的 cut_seams）")
ap.add_argument("--verify", action="store_true")
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--pre", type=float, default=1.0, help="从剪口前多少 %% 开始搜")
ap.add_argument("--post", type=float, default=1.0, help="搜到剪口后多少 %%")
ap.add_argument("--pop", type=int, default=1024)
ap.add_argument("--minutes", type=float, default=8, help="每次搜索最多几分钟")
ap.add_argument("--loop-r", type=float, default=48.0)
ap.add_argument("--short-max", type=float, default=350.0)
ap.add_argument("--only", default="", help="只验证这些候选编号，如 0,2")
ap.add_argument("--extra", default="", help="额外验证的剪辑（JSON，同 cut_seams 格式），当对照用")
ap.add_argument("--notes", action="store_true")
a = ap.parse_args()

MAP = os.environ.get("KZ_MAP", "bkz_goldbhop")
os.environ.setdefault("KZ_YAW_JERK", "2.0")   # 搜索/重放必须和训练一样（踩坑记录 四）
os.environ.setdefault("KZ_YAW_LP", "0.4")
if a.raw:
    os.environ["KZ_CUT_SEAMS"] = "[]"
sys.path.insert(0, HERE)
import mapenv  # noqa: E402
from kzsim import Params, Sim  # noqa: E402
from mapdata import MapData  # noqa: E402

D = mapenv.load_route_demo(mapenv.DEFAULT_DEMO)
k0, k1 = mapenv.find_run(D)
o = D["org"][k0:k1 + 1].astype(np.float64)
v = D["vel"][k0:k1 + 1].astype(np.float64)
og = np.asarray(D["og"][k0:k1 + 1]).astype(bool)
cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(o, axis=0), axis=1))])
L = cum[-1]
pct = cum / L * 100
n = len(o)
print(f"{MAP}：路线 {n} 帧（{n / 100:.1f}s），长 {L:.0f}" + ("（原始录像，未剪 cut_seams）" if a.raw else ""))

# ---------- 候选 ----------
S = 5
idx = np.arange(0, n, S)
P = o[idx]
dist = np.linalg.norm(P[:, None] - P[None], axis=2)
gap = idx[None] - idx[:, None]
path = cum[idx][None] - cum[idx][:, None]


def clusters(mask):
    I, J = np.nonzero(mask)
    used = np.zeros(len(I), bool)
    out = []
    for t in np.argsort(-gap[I, J]):        # 先取跨度最大的一对，和它重叠的都算同一处
        if used[t]:
            continue
        a_, b_ = idx[I[t]], idx[J[t]]
        used |= (idx[I] <= b_) & (idx[J] >= a_)
        out.append((int(a_), int(b_)))
    return sorted(out)


loop_mask = (gap >= 100) & (dist < a.loop_r) & (path > dist + 300)
loops = clusters(loop_mask)

md = MapData(mapenv.DEFAULT_MAP)
probe = Sim(1, Params())
probe.load_map(md)


def clear(p, q):
    """两点抬高 20 后直线（玩家碰撞盒）不撞墙。"""
    lift = np.array([0, 0, 20.0])
    s = p + lift
    e = q + lift
    e[2] = max(e[2], s[2])
    if probe.trace(s, e)["fraction"] <= 0.99:
        return False
    return probe.trace(e, q + lift)["fraction"] > 0.99 if e[2] > q[2] + lift[2] + 1 else True   # 往下掉的那段也不能有地板挡着


in_loop = np.zeros(n, bool)
for a_, b_ in loops:
    in_loop[a_:b_ + 1] = True
sc = (gap >= 100) & (dist >= a.loop_r) & (dist < a.short_max) & (path > 2.5 * dist + 200) & \
     (P[None, :, 2] - P[:, None, 2] <= 40)
sc &= ~(in_loop[idx][:, None] | in_loop[idx][None])
# 穿墙过滤（只对候选对做 trace）
I, J = np.nonzero(sc)
for i, j in zip(I, J):
    if not clear(P[i], P[j]):
        sc[i, j] = False
shorts = clusters(sc)

cands = []
for kind, lst in (("回头", loops), ("捷径", shorts)):
    for a_, b_ in lst:
        w = 0.3
        cands.append(dict(kind=kind, a=a_, b=b_, pct=[round(float(pct[a_]), 2), round(float(pct[b_]), 2)], save=round((b_ - a_) / 100, 2),
                          dist=round(float(np.linalg.norm(o[a_] - o[b_])), 0), drop=round(float(o[a_][2] - o[b_][2])),
                          cut=[[round(float(pct[a_]) - w, 2), round(float(pct[a_]) + w, 2)], [round(float(pct[b_]) - w, 2), round(float(pct[b_]) + w, 2)]]))
if a.extra:
    for c in json.loads(a.extra):
        cands.append(dict(kind="对照", a=-1, b=-1, pct=[c[0][0], c[1][1]], save=None, dist=None, cut=c))

# 减速：落地停留 ≥0.3 秒、速度掉到前 1 秒最高速的 60% 以下
hs = np.hypot(v[:, 0], v[:, 1])
slow = []
k = 0
while k < n:
    if og[k]:
        e = k
        while e + 1 < n and og[e + 1]:
            e += 1
        if e - k >= 30:
            ref = hs[max(0, k - 100):k + 1].max()
            low = hs[k:e + 1].min()
            if ref > 150 and low < 0.6 * ref and not in_loop[k]:
                slow.append(dict(kind="减速", a=k, b=e, pct=[round(float(pct[k]), 2), round(float(pct[e]), 2)], ground=round((e - k) / 100, 2),
                                 speed=[round(float(ref)), round(float(low))]))
        k = e + 1
    else:
        k += 1

print(f"\n候选剪辑 {len(cands)} 处：")
for i, c in enumerate(cands):
    print(f"  [{i}] {c['kind']} {c['pct'][0]:.2f}% → {c['pct'][1]:.2f}%  录像帧 {k0 + c['a']}–{k0 + c['b']}  "
          f"省 {c['save']}s  直线 {c['dist']}  cut={c['cut']}"
          + (f"  ⚠ 往下掉 {c['drop']}（>210 真实游戏会摔伤，KZ 服一般无摔伤，算不算跳关要人判断）" if (c.get("drop") or 0) > 210 else ""))
print(f"\n减速（只报告）{len(slow)} 处：")
for c in slow:
    print(f"  {c['pct'][0]:.2f}–{c['pct'][1]:.2f}%  落地 {c['ground']}s  速度 {c['speed'][0]} → {c['speed'][1]}")

# ---------- 验证 ----------
if a.verify:
    only = {int(x) for x in a.only.split(",")} if a.only else None
    outdir = os.path.join(HERE, "runs", "audit", MAP)
    os.makedirs(outdir, exist_ok=True)
    for i, c in enumerate(cands):
        if only is not None and i not in only:
            continue
        cut_len = cum[c["b"]] - cum[c["a"]] if c["a"] >= 0 else 0.0
        new_pct = (cum[c["a"]] / (L - cut_len) * 100) if c["a"] >= 0 else c["pct"][0]
        st, gl = max(0.0, new_pct - a.pre), min(100.0, new_pct + a.post)
        env = dict(os.environ, KZ_MAP=MAP, KZ_CUT_SEAMS=json.dumps([c["cut"]]), KZ_SEARCH_GPU="1", PYTHONIOENCODING="utf-8")
        res = []
        for sd in range(a.seeds):
            out = os.path.join(outdir, f"c{i}_s{sd}.npz")
            t0 = time.time()
            p = subprocess.run([sys.executable, "chain_search.py", "--out", out, "--start", f"{st:.3f}", "--goal", f"{gl:.3f}",
                                "--pop", str(a.pop), "--seed", str(sd), "--reanchor", "0", "--max-hours", f"{a.minutes / 60:.4f}"],
                               cwd=HERE, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
            txt = p.stdout + p.stderr
            m = re.search(r"到达目标：([\d.]+)%，([\d.]+)s", txt)
            far = [float(x) for x in re.findall(r"束最前 ([\d.]+)%", txt)]
            fail_at = [float(x) for x in re.findall(r"全部失败（([\d.]+)%）", txt)]
            ok = bool(m)
            res.append(dict(seed=sd, ok=ok, secs=float(m.group(2)) if m else None,
                            reached=float(m.group(1)) if m else max(far + fail_at + [st]), wall=round(time.time() - t0)))
            print(f"  [{i}] 种子 {sd}：{'通过' if ok else '没过'}  到 {res[-1]['reached']:.2f}%"
                  + (f"，用时 {res[-1]['secs']}s" if ok else "") + f"（{res[-1]['wall']}s）", flush=True)
            if p.returncode and not ok and "Traceback" in txt:
                print(txt[-1500:])
                break
        npass = sum(r["ok"] for r in res)
        c["search"] = dict(start=round(st, 2), goal=round(gl, 2), runs=res, passed=npass, n=len(res))
        c["verdict"] = "可以剪" if npass == len(res) else ("脆弱" if npass else "不剪")
        print(f"  [{i}] {c['kind']} {c['pct']} → {c['verdict']}（{npass}/{len(res)}）\n", flush=True)

    rep = os.path.join(HERE, "runs", "audit", f"{MAP}{'_raw' if a.raw else ''}.json")
    json.dump(dict(map=MAP, raw=a.raw, k0=int(k0), cands=cands, slow=slow), open(rep, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"报告 → {rep}")
    print("\n建议加进 mapenv cut_seams 的：")
    print("  " + json.dumps([c["cut"] for c in cands if c.get("verdict") == "可以剪" and c["kind"] != "对照"]))

if a.notes:
    m = mapenv.MAPS.get(MAP, {})
    if a.raw and m.get("cut_seams"):
        sys.exit("--raw 的时间轴和训练路线（已剪）对不上，不写标注")
    p = os.path.join(HERE, "viewer", "notes", MAP + ".json")
    notes = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else []
    notes = [x for x in notes if not str(x.get("id", "")).startswith("audit")]
    for i, c in enumerate(cands + slow):
        if c["kind"] == "对照":
            continue
        why = (f"搜索 {c['search']['passed']}/{c['search']['n']} 过 → {c['verdict']}" if "search" in c else "未验证")
        text = (f"{c['kind']}：省 {c['save']}s，直线 {c['dist']}；{why}" if c["kind"] != "减速"
                else f"落地 {c['ground']}s，速度 {c['speed'][0]}→{c['speed'][1]}")
        notes.append(dict(id=f"audit{i}", map=MAP, type="待确认", text=text, src="demo",
                          t0=round(c["a"] / 100, 2), t1=round(c["b"] / 100, 2),
                          p0=[round(x) for x in o[c["a"]]], p1=[round(x) for x in o[c["b"]]],
                          created=time.strftime("%Y-%m-%dT%H:%M:%S"), by="route_audit.py"))
    json.dump(notes, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"标注 → {p}（类型'待确认'，训练不读；采纳后改成'录像失误'并加进 cut_seams）")
