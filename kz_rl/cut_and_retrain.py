"""路线剪了新的一刀（mapenv cut_seams 改了）以后，一条命令把训练数据准备好，从旧最佳模型接着练（dyd 三次剪辑的经验，见 新图训练踩坑记录.md）。

  1. 换算：所有开局文件第 10 列（路线点号）从旧路线换到新路线。按录像帧对应（不是按 % 估），多处剪口一起算；
           落在被剪掉那段里的行直接删（那是绕圈时的状态）。原文件备份到 runs/precut_<tag>/。
  2. 锚：旧最佳模型在【旧路线】上跑（它在旧路线上能完赛），记下自己的动作当老师，避开剪口 ±--anchor-pad %。
         观测只看局部路线点，不含全局进度，所以离剪口远的地方新旧路线观测一样。
  3. 接缝搜索：新路线每个新剪口前后各 --pre/--post %，GPU 接力搜索 --seeds 次 → 示范 npz（--teacher-bc 用）。
  4. 打印接着练的 ppo.py 参数（--resume 旧最佳 + --teacher-bc 锚和接缝示范）。

用法：
  KZ_MAP=dyd_bhop python cut_and_retrain.py --old '[[[85.0,85.7],[85.9,86.6]],[[31.9,32.9],[32.6,33.8]]]' \
      --policy runs/dyd_best_r92.pt --tag cut75 --files "runs/fix/**/*.npy,runs/search/dyd_*.npy"
  --new 默认 = mapenv 里登记的 cut_seams。--dry 只打印换算结果，不改文件、不跑锚和搜索。
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ap = argparse.ArgumentParser()
ap.add_argument("--old", required=True, help="旧路线的 cut_seams（JSON，'[]' = 没剪过）")
ap.add_argument("--new", default="", help="新路线的 cut_seams（JSON，默认 = mapenv 登记的）")
ap.add_argument("--policy", default="", help="旧最佳模型（锚 + 接着练）；不给就跳过锚")
ap.add_argument("--tag", required=True)
ap.add_argument("--files", default="runs/fix/**/*.npy", help="要换算的开局文件，逗号分隔的通配符")
ap.add_argument("--anchor-n", type=int, default=48)
ap.add_argument("--anchor-pad", type=float, default=1.5)
ap.add_argument("--seeds", type=int, default=6)
ap.add_argument("--pre", type=float, default=1.5)
ap.add_argument("--post", type=float, default=1.5)
ap.add_argument("--minutes", type=float, default=10)
ap.add_argument("--dry", action="store_true")
a = ap.parse_args()
MAP = os.environ.get("KZ_MAP", "bkz_goldbhop")
os.environ.setdefault("KZ_YAW_JERK", "2.0")   # 搜索/重放必须和训练一样（踩坑记录 四）
os.environ.setdefault("KZ_YAW_LP", "0.4")
os.environ["KZ_CUT_SEAMS"] = "[]"
import mapenv  # noqa: E402

m = mapenv.MAPS[MAP]
assert not m.get("unloop"), "unloop 的图路程算法不同，不支持"
OLD = json.loads(a.old)
NEW = json.loads(a.new) if a.new else m.get("cut_seams", [])
SP = 8.0

D0 = mapenv.load_route_demo(mapenv.DEFAULT_DEMO)
D0["fid"] = np.arange(len(D0["org"]))


def route_of(seams):
    D = mapenv.cut_seam(D0, seams) if seams else D0
    k0, k1 = mapenv.find_run(D)
    pos = D["org"][k0:k1 + 1].astype(np.float64)
    seg = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    if m.get("portals"):
        seg = np.where(seg > 300, 0.0, seg)
    s = np.concatenate([[0], np.cumsum(seg)])
    return dict(fid=D["fid"][k0:k1 + 1], s=s, pos=pos, n=len(np.arange(0, s[-1], SP)), L=float(s[-1]))


print("旧路线："); Ro = route_of(OLD)
print("新路线："); Rn = route_of(NEW)


def old_to_new(idx):
    """旧路线点号（可以是小数）→ 新路线点号；落在剪掉的那段 → -1。"""
    s = np.asarray(idx, np.float64) * SP
    j = np.clip(np.searchsorted(Ro["s"], s, side="right") - 1, 0, len(Ro["s"]) - 1)
    fid = Ro["fid"][j]
    p = np.clip(np.searchsorted(Rn["fid"], fid), 0, len(Rn["fid"]) - 1)
    kept = Rn["fid"][p] == fid
    sn = Rn["s"][p] + (s - Ro["s"][j])
    out = np.clip(np.floor(sn / SP), 0, Rn["n"] - 2)
    return np.where(kept, out, -1)


# 新剪口位置（新路线 %）和旧路线上对应的被剪区间（旧 %）
gaps = np.flatnonzero(np.diff(Rn["fid"]) > 1)
new_cuts, old_wins = [], []
for g in gaps:
    fa, fb = Rn["fid"][g], Rn["fid"][g + 1]
    ia = np.searchsorted(Ro["fid"], fa); ib = np.searchsorted(Ro["fid"], fb)
    if ib - ia <= 1:      # 旧路线也是连着的（这刀旧的时候就剪了）
        continue
    new_cuts.append(Rn["s"][g] / Rn["L"] * 100)
    old_wins.append((Ro["s"][ia] / Ro["L"] * 100, Ro["s"][min(ib, len(Ro["s"]) - 1)] / Ro["L"] * 100))
print(f"旧 {Ro['n']} 点 {Ro['L']:.0f} → 新 {Rn['n']} 点 {Rn['L']:.0f}；新剪口 {len(new_cuts)} 处：")
for nc, (wa, wb) in zip(new_cuts, old_wins):
    print(f"  新 {nc:.2f}%  ←  旧 {wa:.2f}–{wb:.2f}% 剪掉")
if not new_cuts:
    sys.exit("新旧路线之间没有新剪口")
# 自检：旧路线点 → 新路线点，位置要对得上
_i = np.arange(0, Ro["n"] - 1, 3).astype(float)
_n = old_to_new(_i)
_k = _n >= 0
_po = np.stack([np.interp(_i[_k] * SP, Ro["s"], Ro["pos"][:, c]) for c in range(3)], 1)
_pn = np.stack([np.interp(_n[_k] * SP, Rn["s"], Rn["pos"][:, c]) for c in range(3)], 1)
_e = np.linalg.norm(_po - _pn, axis=1)
print(f"自检：{_k.sum()} 个旧路线点换到新路线，位置误差 中位 {np.median(_e):.1f} 最大 {_e.max():.1f}（<{SP:.0f} 正常）；{(~_k).sum()} 个落在剪掉段")
assert _e.max() < 3 * SP, "换算对不上"

# 1. 换算开局文件
files = sorted({f for pat in a.files.split(",") for f in glob.glob(pat, recursive=True)})
nf = nd = 0
for f in files:
    if "precut_" in f.replace("\\", "/"):
        continue
    X = np.load(f)
    if X.ndim != 2 or X.shape[1] not in (12, 28, 44) or not len(X):
        continue
    ok = ~np.isnan(X[:, 10])
    if ok.any() and X[ok, 10].max() >= Ro["n"]:
        print("  点号超出旧路线，跳过（不是这条旧路线上的？）", f); continue
    bk = os.path.join("runs", f"precut_{a.tag}", f)
    if os.path.exists(bk):
        print("  已经换算过：", f); continue
    nx = X[:, 10].copy()
    nx[ok] = old_to_new(X[ok, 10])
    drop = ok & (nx < 0)
    if a.dry:
        nf += 1; nd += int(drop.sum()); continue
    os.makedirs(os.path.dirname(bk), exist_ok=True); shutil.copy2(f, bk)
    X[:, 10] = nx
    np.save(f, X[~drop]); nf += 1; nd += int(drop.sum())
print(f"1. 换算 {nf} 个开局文件，删掉落在剪掉段里的 {nd} 行" + ("（--dry，没写）" if a.dry else f"（备份 runs/precut_{a.tag}/）"))
if a.dry:
    sys.exit()

out = os.path.join("runs", "fix", a.tag)
os.makedirs(out, exist_ok=True)
teach = []
# 2. 锚（旧路线）
if a.policy:
    skip = ",".join(f"{max(0, wa - a.anchor_pad):.2f}-{min(100, wb + a.anchor_pad):.2f}" for wa, wb in old_wins)
    anc = os.path.join(out, "anchor.npz")
    env = dict(os.environ, KZ_CUT_SEAMS=json.dumps(OLD))
    subprocess.run([sys.executable, "anchor_teach.py", a.policy, anc, "--n", str(a.anchor_n), "--skip", skip], cwd=HERE, env=env, check=True)
    teach.append(anc)
# 3. 接缝搜索（新路线）
env = dict(os.environ, KZ_CUT_SEAMS=json.dumps(NEW), KZ_SEARCH_GPU="1")
for ci, nc in enumerate(new_cuts):
    ok_n = 0
    for sd in range(a.seeds):
        o_ = os.path.join(out, f"seam{ci}_s{sd}.npz")
        p = subprocess.run([sys.executable, "chain_search.py", "--out", o_, "--start", f"{max(0, nc - a.pre):.3f}",
                            "--goal", f"{min(100, nc + a.post):.3f}", "--seed", str(sd), "--reanchor", "0",
                            "--max-hours", f"{a.minutes / 60:.4f}"] + (["--policy", a.policy] if a.policy and sd % 2 else []),
                           cwd=HERE, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if "到达目标" in p.stdout:
            ok_n += 1; teach.append(o_)
        elif os.path.exists(o_):
            os.remove(o_)      # 没搜过去的半截轨迹不当老师
    print(f"3. 剪口 {nc:.2f}%：搜索 {ok_n}/{a.seeds} 通过" + ("  ⚠ 一次都没过，这刀可能剪不了" if not ok_n else ""))

print("\n4. 接着练（加到原来的流水线参数上）：")
print(f"  KZ_MAP={MAP} python ppo.py --resume {a.policy or '<旧最佳>'} --teacher-bc {','.join(teach)} --bc-pretrain 0 ...")
print("  带方块/电梯的图：剪口附近的开局要带门状态（44 列），否则加 --no-start-pct 避开剪口 ±1%")
