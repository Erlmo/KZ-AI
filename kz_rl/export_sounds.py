"""从本地 CS 1.6 安装目录复制脚步声，并把 materials.txt（贴图 → 材质）转成 JSON，给 3D 回放用。

只供本地观看，不要发布或分发（版权属于 Valve）。
输出：viewer/sounds/*.wav、viewer/sounds/materials.json
用法：python export_sounds.py ["D:\\Games\\Counter-Strike 1.6"]
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "viewer", "sounds")

# 材质 → 脚步声（和 CS 的 PM_MapTextureTypeStepType / PM_PlayStepSound 一致；木头、电脑、玻璃按混凝土）
STEP_SETS = {
    "concrete": ["pl_step%d" % i for i in range(1, 5)],
    "metal": ["pl_metal%d" % i for i in range(1, 5)],
    "dirt": ["pl_dirt%d" % i for i in range(1, 5)],
    "vent": ["pl_duct%d" % i for i in range(1, 5)],
    "grate": ["pl_grate%d" % i for i in range(1, 5)],
    "tile": ["pl_tile%d" % i for i in range(1, 6)],
    "slosh": ["pl_slosh%d" % i for i in range(1, 5)],
    "snow": ["pl_snow%d" % i for i in range(1, 7)],
}
TYPE_OF_CHAR = {"C": "concrete", "M": "metal", "D": "dirt", "V": "vent", "G": "grate", "T": "tile",
                "S": "slosh", "N": "snow", "X": "dirt", "W": "concrete", "P": "concrete", "Y": "concrete"}


def main():
    cs = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("KZAI_CS_DIR", r"D:\Games\Counter-Strike 1.6") + r""
    src_dirs = [os.path.join(cs, "cstrike", "sound", "player"), os.path.join(cs, "valve", "sound", "player")]
    os.makedirs(OUT, exist_ok=True)
    n = 0
    for files in STEP_SETS.values():
        for name in files:
            for d in src_dirs:
                p = os.path.join(d, name + ".wav")
                if os.path.exists(p):
                    shutil.copyfile(p, os.path.join(OUT, name + ".wav"))
                    n += 1
                    break
            else:
                print("找不到", name)
    mats = {}
    for d in (os.path.join(cs, "valve", "sound"), os.path.join(cs, "cstrike", "sound")):  # cstrike 覆盖 valve
        p = os.path.join(d, "materials.txt")
        if not os.path.exists(p):
            continue
        for line in open(p, encoding="latin-1"):
            parts = line.split()
            if len(parts) >= 2 and len(parts[0]) == 1 and parts[0].upper() in TYPE_OF_CHAR and not line.startswith("//"):
                mats[parts[1].lower()[:12]] = TYPE_OF_CHAR[parts[0].upper()]
    with open(os.path.join(OUT, "materials.json"), "w", encoding="utf-8") as f:
        json.dump({"sets": STEP_SETS, "materials": mats}, f, ensure_ascii=False)
    print(f"复制 {n} 个声音文件、{len(mats)} 条贴图材质 → {OUT}（只供本地观看）")


if __name__ == "__main__":
    main()
