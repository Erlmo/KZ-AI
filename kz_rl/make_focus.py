"""卡点加重：把某个卡点附近的开局（接力搜索状态 + 历轮模型失败前状态）和那里的纠正示范单独挑出来、复制加重，
给 ppo.py --chain-starts / --teacher-bc 追加用（两者都是把所有文件拼起来均匀抽，复制几份就是加几倍权重）。
用法：KZ_MAP=x python make_focus.py --pfx dydD --lo 31.0 --hi 32.7 --fix-lo 31.8 --fix-hi 32.7 --starts-rows 3000 --teach-dup 10 --out runs/fix/dyd_f325"""
import argparse, glob
import numpy as np
from mapenv import Course

ap = argparse.ArgumentParser()
ap.add_argument("--pfx", required=True); ap.add_argument("--chain", default="runs/search/dyd_chain_starts.npy")
ap.add_argument("--lo", type=float, required=True); ap.add_argument("--hi", type=float, required=True)
ap.add_argument("--fix-lo", type=float, required=True); ap.add_argument("--fix-hi", type=float, required=True)
ap.add_argument("--starts-rows", type=int, default=3000); ap.add_argument("--teach-dup", type=int, default=10)
ap.add_argument("--out", required=True)
a = ap.parse_args()
c = Course(); L = c.length; rs = np.asarray(c.route)[:, 3]
pct = lambda R: rs[np.clip(R[:, 10].astype(int), 0, len(rs) - 1)] / L * 100
rows = []
S = np.load(a.chain); rows.append(S[(pct(S) >= a.lo) & (pct(S) <= a.hi)])
for f in sorted(glob.glob(f"runs/fix/{a.pfx}_r*_fail.npy")):
    R = np.load(f); R = R[~np.isnan(R).any(1)]; rows.append(R[(pct(R) >= a.lo) & (pct(R) <= a.hi)])
R = np.concatenate(rows).astype(np.float32)
rng = np.random.default_rng(0)
out = R[rng.integers(0, len(R), a.starts_rows)]
np.save(a.out + ".npy", out)
print(f"开局：{len(R)} 个不同状态（{a.lo}–{a.hi}%）→ 抽 {len(out)} 个 → {a.out}.npy")
O, A, used = [], [], []
for f in sorted(glob.glob(f"runs/fix/{a.pfx}_r*_fix.npy")):
    Fx = np.load(f); p = pct(Fx); pre = f[:-len("_fix.npy")]
    for i in np.flatnonzero((p >= a.fix_lo) & (p <= a.fix_hi)):
        g = f"{pre}_{i}.npz"
        try:
            Z = np.load(g)
        except FileNotFoundError:
            continue
        O.append(Z["obs"]); A.append(Z["act"]); used.append(g)
if O:
    O = np.concatenate(O); A = np.concatenate(A)
    np.savez_compressed(a.out + "_teach.npz", obs=np.tile(O, (a.teach_dup, 1)), act=np.tile(A, (a.teach_dup, 1)))
    print(f"纠正示范：{len(used)} 段 {len(A)} 帧 ×{a.teach_dup} → {a.out}_teach.npz")
