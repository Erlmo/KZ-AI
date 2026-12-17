"""GoldSrc 录像（.dem，demo protocol 5）解析：逐帧取出玩家的输入（usercmd）和状态（位置/速度/视角）。

只读数据。格式参考 Half-Life 引擎的 demo 文件结构：
  文件头 → 目录（通常 2 段：LOADING、Playback）→ 每段是一串帧，帧类型 0/1 是网络帧，
  里面带 ref_params（位置、速度、视角、是否着地）、usercmd（这一帧的按键和视角）、movevars（服务器物理参数）。
用法：python demo.py demos/bkz_goldbhop_david38/bkz_goldbhop_david38_0127.61.dem
"""
import struct
import sys
from dataclasses import dataclass

import numpy as np

IN_JUMP, IN_DUCK, IN_FORWARD, IN_BACK, IN_MOVELEFT, IN_MOVERIGHT = 2, 4, 8, 16, 512, 1024
NET_FIXED = 468  # DemoInfo(436) + 7 个序号(28) + msg_length(4)


@dataclass
class Header:
    demo_protocol: int
    net_protocol: int
    map_name: str
    game_dir: str
    map_crc: int


def _cstr(b):
    return b.split(b"\x00", 1)[0].decode("latin-1")


def parse(path):
    data = open(path, "rb").read()
    if data[:8] != b"HLDEMO\x00\x00":
        raise ValueError("不是 GoldSrc 录像（缺少 HLDEMO 文件头）")
    dp, npr = struct.unpack_from("<ii", data, 8)
    hdr = Header(dp, npr, _cstr(data[16:276]), _cstr(data[276:536]), struct.unpack_from("<I", data, 536)[0])
    if dp != 5:
        raise ValueError(f"只支持 demo protocol 5，这个是 {dp}")
    dir_ofs = struct.unpack_from("<i", data, 540)[0]
    n_entries = struct.unpack_from("<i", data, dir_ofs)[0]
    entries = []
    for i in range(n_entries):
        e = dir_ofs + 4 + i * 92
        typ = struct.unpack_from("<i", data, e)[0]
        desc = _cstr(data[e + 4:e + 68])
        flags, cd, t, frames, ofs, ln = struct.unpack_from("<iifiii", data, e + 68)
        entries.append({"type": typ, "desc": desc, "time": t, "frames": frames, "offset": ofs, "length": ln})

    rows = []  # 每个网络帧一行
    counts = {}
    for ent in entries:
        p = ent["offset"]
        end = ent["offset"] + ent["length"]
        while p < end:
            ftype, ftime, fnum = struct.unpack_from("<Bfi", data, p)
            p += 9
            counts[ftype] = counts.get(ftype, 0) + 1
            if ftype in (0, 1):
                rows.append(_net_frame(data, p, ftime, fnum, ent["desc"]))
                msg_len = struct.unpack_from("<i", data, p + 464)[0]
                p += NET_FIXED + msg_len
            elif ftype == 2:
                pass
            elif ftype == 3:
                p += 64
            elif ftype == 4:
                p += 32
            elif ftype == 5:
                break
            elif ftype == 6:
                p += 84
            elif ftype == 7:
                p += 8
            elif ftype == 8:
                size = struct.unpack_from("<i", data, p + 4)[0]
                p += 8 + size + 16
            elif ftype == 9:
                size = struct.unpack_from("<i", data, p)[0]
                p += 4 + size
            else:
                raise ValueError(f"未知帧类型 {ftype}（位置 {p - 9}）")
    return hdr, entries, rows, counts


def _net_frame(d, p, ftime, fnum, seg):
    rp = p + 4  # ref_params 起点（前面是 4 字节 timestamp）
    viewangles = struct.unpack_from("<3f", d, rp + 12)
    onground = struct.unpack_from("<i", d, rp + 80)[0]
    simvel = struct.unpack_from("<3f", d, rp + 88)
    simorg = struct.unpack_from("<3f", d, rp + 100)
    viewheight = struct.unpack_from("<3f", d, rp + 112)
    cl_viewangles = struct.unpack_from("<3f", d, rp + 128)
    frametime = struct.unpack_from("<f", d, rp + 60)[0]
    uc = rp + 232  # usercmd
    lerp_msec, msec = struct.unpack_from("<hB", d, uc)
    cmd_ang = struct.unpack_from("<3f", d, uc + 4)
    fmove, smove, umove = struct.unpack_from("<3f", d, uc + 16)
    buttons = struct.unpack_from("<H", d, uc + 30)[0]
    mv = uc + 52  # movevars
    (gravity, stopspeed, maxspeed, specmax, accel, airaccel, wateraccel, friction, edgefriction,
     waterfriction, entgravity, bounce, stepsize, maxvelocity) = struct.unpack_from("<14f", d, mv)
    rollangle, rollspeed = struct.unpack_from("<2f", d, mv + 100)
    return {"seg": seg, "time": ftime, "frame": fnum, "frametime": frametime,
            "org": simorg, "vel": simvel, "viewheight": viewheight[2], "onground": onground,
            "viewangles": viewangles, "cl_viewangles": cl_viewangles,
            "msec": msec, "cmd_angles": cmd_ang, "fmove": fmove, "smove": smove, "umove": umove,
            "buttons": buttons,
            "movevars": {"gravity": gravity, "stopspeed": stopspeed, "maxspeed": maxspeed, "accelerate": accel,
                         "airaccelerate": airaccel, "friction": friction, "edgefriction": edgefriction,
                         "stepsize": stepsize, "maxvelocity": maxvelocity, "bounce": bounce,
                         "entgravity": entgravity, "rollangle": rollangle, "rollspeed": rollspeed}}


def keys_str(b):
    return "".join(c if b & m else "." for c, m in
                   (("W", IN_FORWARD), ("A", IN_MOVELEFT), ("S", IN_BACK), ("D", IN_MOVERIGHT),
                    ("J", IN_JUMP), ("C", IN_DUCK)))


if __name__ == "__main__":
    hdr, entries, rows, counts = parse(sys.argv[1])
    print(hdr)
    for e in entries:
        print(f"  段 {e['desc']:10s} 时长 {e['time']:8.2f}s  帧数 {e['frames']}")
    print("帧类型统计：", dict(sorted(counts.items())))
    play = [r for r in rows if r["seg"] != "LOADING"]
    print(f"网络帧 {len(rows)}（回放段 {len(play)}）")
    msecs = np.array([r["msec"] for r in play])
    print("每帧 msec 分布：", {int(k): int(v) for k, v in zip(*np.unique(msecs, return_counts=True))})
    mv = play[len(play) // 2]["movevars"]
    print("服务器物理参数：", {k: round(v, 3) for k, v in mv.items()})
    sp = np.array([np.hypot(*r["vel"][:2]) for r in play])
    print(f"水平速度：最高 {sp.max():.1f}，平均 {sp.mean():.1f}")
    print("前几帧（时间 / 位置 / 速度 / 着地 / 按键 / fmove smove / yaw）：")
    for r in play[200:215]:
        print(f"  {r['time']:7.3f}  org=({r['org'][0]:8.1f},{r['org'][1]:8.1f},{r['org'][2]:6.1f})  "
              f"v={np.hypot(*r['vel'][:2]):6.1f}  og={r['onground']:>2}  {keys_str(r['buttons'])}  "
              f"{r['fmove']:6.0f} {r['smove']:6.0f}  yaw={r['cmd_angles'][1]:7.2f}  msec={r['msec']}")
