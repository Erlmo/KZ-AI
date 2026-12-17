"""读 simen.cn 服务器纪录回放（.srb），转成和 validate_demo.load 一样的录像字典。

格式（来自 viewer.simen.cn 的播放器）：
  头 160 字节：float 用时、char[32] 玩家、char[32] steamid、char[24] 日期、char[64] 地区、int gocheck
  之后每帧 44 字节：float 俯仰、偏航、位置 xyz、速度 xyz、forwardmove、sidemove，int 按键
回放里没有"是否在地面"和视角高度，按速度和蹲键估计：
  在地面 = 竖直速度正好为 0（引擎在地面上会把它清零）；视角高度 = 按住蹲 12，否则 17。
"""
import struct

import numpy as np

HEADER, FRAME = 160, 44
IN_DUCK = 4
JUMP_FUSER2 = 1315.789429


def header(path):
    b = open(path, "rb").read(HEADER)
    cs = lambda o, n: b[o:o + n].split(b"\0")[0].decode("utf-8", "replace")
    return dict(time=struct.unpack("<f", b[0:4])[0], player=cs(4, 32), steamid=cs(36, 32), date=cs(68, 24),
                area=cs(92, 64), gocheck=struct.unpack("<i", b[156:160])[0])


def load(path, map_name=""):
    b = open(path, "rb").read()
    n = (len(b) - HEADER) // FRAME
    F = np.frombuffer(b[HEADER:HEADER + n * FRAME], np.float32).reshape(n, 11).astype(np.float64)
    I = np.frombuffer(b[HEADER:HEADER + n * FRAME], np.int32).reshape(n, 11)
    h = header(path)
    org, vel = F[:, 2:5].copy(), F[:, 5:8].copy()
    btn = I[:, 10].astype(np.int64)
    og = vel[:, 2] == 0.0
    msec = np.full(n, round(1000 * h["time"] / n) if n else 10, np.float64)
    vh = np.where(btn & IN_DUCK, 12.0, 17.0)
    fuser2 = np.zeros(n)
    f = 0.0
    for k in range(n):
        f = max(0.0, f - msec[k])
        if k > 0 and og[k - 1] and not og[k] and vel[k, 2] > 150:
            f = JUMP_FUSER2
        fuser2[k] = f
    return dict(n=n, org=org, vel=vel, og=og, btn=btn, msec=msec, yaw=F[:, 1].copy(), pitch=F[:, 0].copy(),
                fm=F[:, 8].copy(), sm=F[:, 9].copy(), vh=vh, fuser2=fuser2, map_name=map_name)
