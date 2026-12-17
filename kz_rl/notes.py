"""读 3D 回放里做的标注（viewer/notes/<地图>.json），换算成训练要用的路段。

标注类型：
  录像失误 / 可以优化 → 训练里"不要学"：模仿示范和搜索开局去掉这些路段（clean_chain.py），落地分也不免（ppo --ground-force）
  必须这样 / 其它     → 只是记录，训练不处理

用法（KZ_MAP 指定地图）：
  python notes.py                 列出标注和换算出的进度区间
  python notes.py --skip          打印"不要学"的进度区间（%），如 9.3-9.8,36.2-36.7（给 clean_chain.py --skip）
  python notes.py --force-secs    打印这些路段对应的录像秒数（给 ppo.py --ground-force）
  python notes.py --apply runs/search/beg_chain
                                  按现在的标注重新清洗接力搜索示范：从 <前缀>_orig.npz / <前缀>_starts_orig.npy 去掉"不要学"的路段，
                                  写回 <前缀>.npz / <前缀>_starts.npy（训练下一个窗口开始时就用上）
ppo.py 用 --ground-free auto 时会自动读标注（KZ_NOTES=0 关掉）。
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
AVOID = ("录像失误", "可以优化")


def load_notes(map_name):
    p = os.path.join(HERE, "viewer", "notes", map_name + ".json")
    try:
        return json.load(open(p, encoding="utf-8"))
    except FileNotFoundError:
        return []


def note_ranges(course, notes):
    """每条标注 → (进度% 起, 止, 录像秒 起, 止)。世界记录上的标注按录像时间换算；快照上的按位置找最近的路线点。"""
    L = course.length
    ds = np.asarray(course.demo_s, np.float64)
    r = np.asarray(course.route)
    out = []
    for n in notes:
        if n.get("src") == "demo":
            k0 = int(np.clip(round(n["t0"] * 100), 0, len(ds) - 1))
            k1 = int(np.clip(round(n["t1"] * 100), 0, len(ds) - 1))
            s0, s1 = ds[k0], ds[k1]
        else:
            s0, s1 = (float(r[int(np.argmin(np.linalg.norm(r[:, :3] - np.asarray(p, np.float64), axis=1))), 3]) for p in (n["p0"], n["p1"]))
        s0, s1 = min(s0, s1), max(s0, s1)
        t0 = float(np.searchsorted(ds, s0)) / 100
        t1 = float(np.searchsorted(ds, s1)) / 100
        out.append((s0 / L * 100, s1 / L * 100, t0, t1))
    return out


def avoid_ranges(course, map_name):
    ns = [n for n in load_notes(map_name) if n.get("type") in AVOID]
    return note_ranges(course, ns)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip", action="store_true")
    ap.add_argument("--force-secs", action="store_true")
    ap.add_argument("--apply", default="")
    a = ap.parse_args()
    from mapenv import Course, MAP_NAME
    c = Course()
    if a.apply:
        import shutil, subprocess
        P = a.apply
        for src, dst in ((P + ".npz", P + "_orig.npz"), (P + "_starts.npy", P + "_starts_orig.npy")):
            if not os.path.exists(dst):
                shutil.copyfile(src, dst)
        sk = ",".join(f"{p0:.2f}-{p1:.2f}" for p0, p1, _, _ in avoid_ranges(c, MAP_NAME))
        if sk:
            subprocess.run([sys.executable, "-W", "ignore", os.path.join(HERE, "clean_chain.py"), P + "_orig.npz", P + "_starts_orig.npy",
                            "--skip", sk, "--zero-fuser2", "--out", P + "_tmpclean"], check=True)
            os.replace(P + "_tmpclean.npz", P + ".npz"); os.replace(P + "_tmpclean_starts.npy", P + "_starts.npy")
        else:
            shutil.copyfile(P + "_orig.npz", P + ".npz"); shutil.copyfile(P + "_starts_orig.npy", P + "_starts.npy")
            print("没有要去掉的标注：恢复原始示范")
        sys.exit(0)
    if a.skip or a.force_secs:
        rg = avoid_ranges(c, MAP_NAME)
        if a.skip:
            print(",".join(f"{p0:.2f}-{p1:.2f}" for p0, p1, _, _ in rg))
        else:
            print(",".join(f"{t0:.2f}-{t1:.2f}" for _, _, t0, t1 in rg))
    else:
        ns = load_notes(MAP_NAME)
        for i, (n, (p0, p1, t0, t1)) in enumerate(zip(ns, note_ranges(c, ns)), 1):
            print(f"{i}. [{n['type']}] 进度 {p0:.2f}–{p1:.2f}%（录像 {t0:.2f}–{t1:.2f}s）{n.get('text', '')}")
        if not ns:
            print(f"{MAP_NAME} 还没有标注")
