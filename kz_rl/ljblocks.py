"""LJ 板子虚拟地图：很多组"起跳板 + 空隙 + 落地板"摆在网格上，每组的间距、落差、宽窄、助跑长度都不同。
直接生成碰撞树（clipnodes，同 BSP 的 hull 0/1/3），CPU 模拟器（kzsim.Sim.load_map）和显卡模拟器（kzsim_gpu.GpuSim.load_map）都能用。

每组（cell）在自己的局部坐标里：跳的方向 = +x，起跳板边缘在 x=0，板面 z=0（站在上面 origin z=36）。
  起跳板  x ∈ [-L, 0]           y ∈ [-W1/2, W1/2]          z ∈ [-64, 0]
  落地板  x ∈ [G, G + Ld]       y ∈ [yo - W2/2, yo + W2/2]  z ∈ [-D - 64, -D]
G = 两板边到边的水平间距（= jumpstats 跳这块板最少要的 LJ 距离），D = 落差（落地板比起跳板低多少）。
cell 中心在 (cx, cy)，相邻 cell 相距 SPACING，下面是空的（掉下去就一直掉）。
"""
import numpy as np

SPACING = 4096.0
HULL_EXT = {0: (0.0, 0.0, 0.0, 0.0), 1: (16.0, 16.0, 36.0, 36.0), 3: (16.0, 16.0, 18.0, 18.0)}   # 半宽 x y、向下 向上


DROP_K = 0.7   # 落差每低 1 单位，同样的 LJ 大约能多飞 0.7 单位（slide_gs_longjumps：落差 105、间距 321 ≈ 平地 247）


def random_cells(n, rng, gap=(190, 262), drop_p0=0.5, drop=(0, 110)):
    """n 组随机板子参数，返回 (n, 8)：G D W1 W2 L Ld yo Geq。gap 是等效平地间距 Geq 的范围，G = Geq + DROP_K × D"""
    Geq = rng.uniform(*gap, n)
    D = np.where(rng.random(n) < drop_p0, 0.0, rng.uniform(*drop, n))
    G = Geq + DROP_K * D
    wide = rng.random(n) < 0.35   # 宽板（像 slide_gs_longjumps 的 927 宽平台）：可以走弧线划步
    W1 = np.where(wide, rng.uniform(600, 1000, n), rng.uniform(48, 320, n))
    W2 = np.where(wide, rng.uniform(600, 1000, n), rng.uniform(48, 320, n))
    L = rng.uniform(250, 900, n)
    Ld = rng.uniform(64, 320, n)
    yo = (rng.random(n) - 0.5) * np.maximum(0.0, (W1 + W2) / 2 - 48)
    return np.stack([G, D, W1, W2, L, Ld, yo, Geq], 1).astype(np.float32)


class BlockMap:
    """仿 mapdata.MapData 的接口：planes clip ents tele ladders start start_yaw name"""

    def __init__(self, cells):
        self.cells = np.asarray(cells, np.float32)
        n = len(self.cells)
        self.side = int(np.ceil(np.sqrt(n)))
        self.centers = np.array([[(k % self.side) * SPACING, (k // self.side) * SPACING] for k in range(n)], np.float32)
        self.name = "ljblocks"
        self._planes, self._pidx, self._clip = [], {}, []
        heads = {h: self._build(h) for h in (0, 1, 3)}
        self.planes = np.array(self._planes, np.float32).reshape(-1, 5)
        self.clip = np.array(self._clip, np.int32).reshape(-1, 3)
        e = np.zeros((1, 22), np.float32)
        e[0, 1:5] = [heads[0], heads[1], heads[1], heads[3]]
        lo = -SPACING
        hi = self.side * SPACING
        e[0, 5:8] = [lo, lo, -4096]
        e[0, 8:11] = [hi, hi, 4096]
        self.ents = e
        self.tele = np.zeros((0, 14), np.float32)
        self.ladders = np.zeros((0, 10), np.float32)
        self.start = np.array([0, 0, 36], np.float32)
        self.start_yaw = 0.0

    def boxes(self, k):
        G, D, W1, W2, L, Ld, yo = self.cells[k, :7]
        cx, cy = self.centers[k]
        return [((cx - L, cy - W1 / 2, -64.0), (cx, cy + W1 / 2, 0.0)),
                ((cx + G, cy + yo - W2 / 2, -D - 64.0), (cx + G + Ld, cy + yo + W2 / 2, -D))]

    # ---- 碰撞树
    def _plane(self, axis, dist):
        key = (axis, float(np.float32(dist)))
        if key not in self._pidx:
            nrm = [0.0, 0.0, 0.0]
            nrm[axis] = 1.0
            self._pidx[key] = len(self._planes)
            self._planes.append([*nrm, key[1], float(axis)])
        return self._pidx[key]

    def _node(self, axis, dist, front, back):
        self._clip.append([self._plane(axis, dist), front, back])
        return len(self._clip) - 1

    def _box_chain(self, boxes, h):
        """boxes 的并集：在任一扩展后的盒子里 = 实心（-2），否则空（-1）"""
        hx, hy, hd, hu = HULL_EXT[h]
        out = -1
        for (mn, mx) in reversed(boxes):
            lo = (mn[0] - hx, mn[1] - hy, mn[2] - hu)   # 玩家原点在这个范围里，碰撞盒就和板子重叠
            hi = (mx[0] + hx, mx[1] + hy, mx[2] + hd)
            # 依次检查 6 个面：任何一个在外面就去检查下一个盒子（out）
            node = -2
            for axis in (2, 1, 0):
                node = self._node(axis, lo[axis], node, out)     # x >= lo：在里面这一侧，接着查；否则外面
                node = self._node(axis, hi[axis], out, node)     # x >= hi：外面
            out = node
        return out

    def _build(self, h):
        def rec(ks):
            if len(ks) == 1:
                return self._box_chain(self.boxes(ks[0]), h)
            ix = [k % self.side for k in ks]; iy = [k // self.side for k in ks]
            if max(ix) - min(ix) >= max(iy) - min(iy):
                m = (min(ix) + max(ix) + 1) // 2
                a = [k for k in ks if k % self.side < m]; b = [k for k in ks if k % self.side >= m]
                split = (m - 0.5) * SPACING; axis = 0
            else:
                m = (min(iy) + max(iy) + 1) // 2
                a = [k for k in ks if k // self.side < m]; b = [k for k in ks if k // self.side >= m]
                split = (m - 0.5) * SPACING; axis = 1
            fb, bb = rec(b), rec(a)
            return self._node(axis, split, fb, bb)
        return rec(list(range(len(self.cells))))
