"""GoldSrc studio model（.mdl，版本 10）读取：骨骼、网格、贴图、动画序列。只读数据。

格式参考 Half-Life SDK 的 studio.h。用法：python mdl.py <文件.mdl>（打印结构）
"""
import math
import os
import struct
import sys

import numpy as np

STUDIO_NF_MASKED = 0x40
STUDIO_X, STUDIO_Y, STUDIO_Z = 1, 2, 4
STUDIO_LX, STUDIO_LY, STUDIO_LZ = 0x40, 0x80, 0x100  # 动画自带的直线位移（run 等），原地播放时去掉


def _s(b):
    return b.split(b"\x00", 1)[0].decode("latin-1")


def angle_quaternion(a):
    """GoldSrc AngleQuaternion：a = (绕 x, 绕 y, 绕 z) 弧度 → (x, y, z, w)。"""
    sy, cy = math.sin(a[2] * 0.5), math.cos(a[2] * 0.5)
    sp, cp = math.sin(a[1] * 0.5), math.cos(a[1] * 0.5)
    sr, cr = math.sin(a[0] * 0.5), math.cos(a[0] * 0.5)
    return (sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy)


class Model:
    def __init__(self, path):
        self.path = path
        d = self.data = open(path, "rb").read()
        if d[:4] != b"IDST":
            raise ValueError(f"{path} 不是 studio model（文件头 {d[:4]!r}）")
        self.version = struct.unpack_from("<i", d, 4)[0]
        if self.version != 10:
            raise ValueError(f"只支持版本 10，这个是 {self.version}")
        self.name = _s(d[8:72])
        (self.numbones, self.boneindex, _, _, _, _, self.numseq, self.seqindex, self.numseqgroups, self.seqgroupindex,
         self.numtextures, self.textureindex, self.texturedataindex, self.numskinref, self.numskinfamilies,
         self.skinindex, self.numbodyparts, self.bodypartindex) = struct.unpack_from("<18i", d, 140)

        self.bones = []
        for i in range(self.numbones):
            o = self.boneindex + i * 112
            parent = struct.unpack_from("<i", d, o + 32)[0]
            value = struct.unpack_from("<6f", d, o + 64)
            scale = struct.unpack_from("<6f", d, o + 88)
            self.bones.append({"name": _s(d[o:o + 32]), "parent": parent, "value": value, "scale": scale})

        self.seqs = []
        for i in range(self.numseq):
            o = self.seqindex + i * 176
            fps, = struct.unpack_from("<f", d, o + 32)
            numframes, = struct.unpack_from("<i", d, o + 56)
            motiontype, motionbone = struct.unpack_from("<ii", d, o + 68)
            linear = struct.unpack_from("<3f", d, o + 76)
            numblends, animindex = struct.unpack_from("<ii", d, o + 120)
            blendstart = struct.unpack_from("<2f", d, o + 136)
            blendend = struct.unpack_from("<2f", d, o + 144)
            seqgroup, = struct.unpack_from("<i", d, o + 156)
            self.seqs.append({"name": _s(d[o:o + 32]), "fps": fps, "numframes": numframes, "motiontype": motiontype,
                              "motionbone": motionbone, "linear": linear, "numblends": numblends,
                              "animindex": animindex, "blendstart": blendstart, "blendend": blendend,
                              "seqgroup": seqgroup})
        self._group_data = {0: d}

        self.textures = []
        for i in range(self.numtextures):
            o = self.textureindex + i * 80
            flags, w, h, index = struct.unpack_from("<4i", d, o + 64)
            self.textures.append({"name": _s(d[o:o + 64]), "flags": flags, "w": w, "h": h, "index": index})
        self.skinref = []
        if self.numskinref:
            self.skinref = list(struct.unpack_from(f"<{self.numskinref}h", d, self.skinindex))

    # ---------------------------------------------------------------- 贴图
    def texture_rgba(self, t):
        d = self.data
        n = t["w"] * t["h"]
        idx = np.frombuffer(d, np.uint8, n, t["index"])
        pal = np.frombuffer(d, np.uint8, 768, t["index"] + n).reshape(256, 3)
        rgba = np.zeros((n, 4), np.uint8)
        rgba[:, :3] = pal[idx]
        rgba[:, 3] = 255
        if t["flags"] & STUDIO_NF_MASKED:
            rgba[idx == 255, 3] = 0
        return rgba.reshape(t["h"], t["w"], 4)

    # ---------------------------------------------------------------- 网格
    def meshes(self, bodypart_models=None):
        """返回三角形列表：每个网格 {skin, pos, nrm, uv, bone, nbone}（顶点在所属骨骼的局部坐标里）。"""
        d = self.data
        out = []
        for bp in range(self.numbodyparts):
            o = self.bodypartindex + bp * 76
            nummodels, base, modelindex = struct.unpack_from("<3i", d, o + 64)
            mi = (bodypart_models or {}).get(bp, 0)
            mo = modelindex + mi * 112
            (nummesh, meshindex, numverts, vertinfoindex, vertindex, numnorms, norminfoindex,
             normindex) = struct.unpack_from("<8i", d, mo + 72)
            verts = np.frombuffer(d, np.float32, numverts * 3, vertindex).reshape(-1, 3)
            vbone = np.frombuffer(d, np.uint8, numverts, vertinfoindex)
            norms = np.frombuffer(d, np.float32, numnorms * 3, normindex).reshape(-1, 3)
            nbone = np.frombuffer(d, np.uint8, numnorms, norminfoindex)
            for m in range(nummesh):
                numtris, triindex, skinref = struct.unpack_from("<3i", d, meshindex + m * 20)
                tris = []
                p = triindex
                while True:
                    cnt = struct.unpack_from("<h", d, p)[0]
                    p += 2
                    if cnt == 0:
                        break
                    fan = cnt < 0
                    cnt = abs(cnt)
                    vs = [struct.unpack_from("<4h", d, p + k * 8) for k in range(cnt)]
                    p += cnt * 8
                    for k in range(2, cnt):
                        if fan:
                            tris.append((vs[0], vs[k - 1], vs[k]))
                        elif k % 2:
                            tris.append((vs[k - 1], vs[k - 2], vs[k]))
                        else:
                            tris.append((vs[k - 2], vs[k - 1], vs[k]))
                out.append({"skinref": skinref, "tris": tris, "verts": verts, "vbone": vbone,
                            "norms": norms, "nbone": nbone})
        return out

    # ---------------------------------------------------------------- 动画
    def _group(self, g):
        if g not in self._group_data:
            base = os.path.splitext(self.path)[0]
            self._group_data[g] = open(f"{base}{g:02d}.mdl", "rb").read()
        return self._group_data[g]

    def sequence_frames(self, si, blend=0):
        """解码一个序列：返回 [帧][骨骼] = (x, y, z, qx, qy, qz, qw)，骨骼局部变换。"""
        s = self.seqs[si]
        d = self._group(s["seqgroup"])
        nb = self.numbones
        frames = []
        for f in range(s["numframes"]):
            row = []
            for j, bone in enumerate(self.bones):
                a = s["animindex"] + (blend * nb + j) * 12
                offs = struct.unpack_from("<6H", d, a)
                v = []
                for c in range(6):
                    val = 0
                    if offs[c]:
                        p = a + offs[c]
                        k = f
                        while True:
                            valid, total = d[p], d[p + 1]
                            if total > k:
                                break
                            k -= total
                            p += (valid + 1) * 2
                        val = struct.unpack_from("<h", d, p + ((k + 1) if valid > k else valid) * 2)[0]
                    v.append(bone["value"][c] + val * bone["scale"][c])
                if j == s["motionbone"]:  # 动画里的整体位移由游戏逻辑负责，模型自己不走
                    mt = s["motiontype"]
                    if mt & (STUDIO_X | STUDIO_LX):
                        v[0] = 0
                    if mt & (STUDIO_Y | STUDIO_LY):
                        v[1] = 0
                    if mt & (STUDIO_Z | STUDIO_LZ):
                        v[2] = 0
                row.append((v[0], v[1], v[2], *angle_quaternion(v[3:6])))
            frames.append(row)
        return frames


if __name__ == "__main__":
    m = Model(sys.argv[1])
    print(f"{m.name}：骨骼 {m.numbones}，序列 {m.numseq}（序列组 {m.numseqgroups}），贴图 {m.numtextures}，"
          f"部件 {m.numbodyparts}")
    print("骨骼：", ", ".join(f"{i}:{b['name']}({b['parent']})" for i, b in enumerate(m.bones)))
    print("贴图：", [(t["name"], t["w"], t["h"], t["flags"]) for t in m.textures])
    print("序列：", ", ".join(f"{i}:{s['name']}[{s['numframes']}f/{s['fps']:.0f}fps,b{s['numblends']},g{s['seqgroup']}]"
                           for i, s in enumerate(m.seqs)))
