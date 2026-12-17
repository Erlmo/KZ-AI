"""12-14 读内存版启动器用：把一张图的模拟器数据（碰撞、门、传送、梯子、路线）打包成 brain_<地图>.bin，
启动器加载 sim/kzsim_live.dll 用同一份模拟器代码算观测（和训练完全一致）。
格式：b"KZB1", int 块数；每块：名字 16 字节, 类型 b'f'/b'i', int 行, int 列, 数据（小端）
用法：python export_brain.py hb_promax [更多地图…]   （输出到 NextClient 的 cstrike/addons/kzai/）
"""
import os
import struct
import sys

import numpy as np

OUT = os.environ.get("KZAI_CS_DIR", r"D:\Games\Counter-Strike 1.6") + r"\cstrike\addons\kzai"


def blocks_for(name):
    os.environ["KZ_MAP"] = name
    import importlib
    import kzsim
    import mapenv
    importlib.reload(kzsim); importlib.reload(mapenv)
    c = mapenv.Course()
    md = c.md
    B = [("planes", md.planes), ("clip", md.clip), ("ents", md.ents),
         ("tele", md.tele if len(md.tele) else np.zeros((0, 14), np.float32)),
         ("start", np.asarray(md.start, np.float32).reshape(1, -1)), ("start_yaw", np.float32([[md.start_yaw]])),
         ("ladder_pitch", np.float32([[kzsim.ladder_pitch_deg(name)]])),
         ("route", c.route), ("starts", kzsim.pad_starts(c.starts)), ("params", kzsim.Params().array().reshape(1, -1))]
    lad = getattr(md, "ladders", None)
    if lad is not None and len(lad) and kzsim.ladders_enabled(md.name):
        B.append(("ladders", np.asarray(lad, np.float32)))
        pe = kzsim.ladder_pitches(len(lad), name)
        if pe is not None:
            B.append(("ladder_pitches", np.asarray(pe, np.float32).reshape(1, -1)))
    if kzsim.PORTALS is not None and kzsim.PORTALS[0] == len(c.route) and len(kzsim.PORTALS[1]):
        B.append(("portals", np.asarray(kzsim.PORTALS[1], np.int32).reshape(1, -1)))
    return B


def write(name):
    B = blocks_for(name)
    p = os.path.join(OUT, f"brain_{name}.bin")
    with open(p, "wb") as f:
        f.write(b"KZB1" + struct.pack("<i", len(B)))
        for k, a in B:
            a = np.ascontiguousarray(a)
            if a.ndim == 1:
                a = a.reshape(1, -1)
            t = b"i" if a.dtype.kind in "iu" else b"f"
            a = a.astype(np.int32 if t == b"i" else np.float32)
            f.write(k.encode().ljust(16, b"\0") + t + struct.pack("<ii", *a.shape) + a.tobytes())
    print(f"{name}: " + "，".join(f"{k} {np.asarray(a).shape}" for k, a in B) + f" → {p}")


if __name__ == "__main__":
    for m in sys.argv[1:]:
        write(m)
