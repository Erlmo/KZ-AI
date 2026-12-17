"""过 LJ 板子环境（显卡模拟）：站在起跳板上（任意位置、大致面朝空隙），助跑、在板边起跳（LJ：地上不许蹲跳、不许蹲着起跳），
空中左右划步，落到对面的落地板上。板子来自 ljblocks.BlockMap（每局随机一组：间距 G、落差 D、宽窄、助跑长度都不同）。

游戏里插件按 F7：沿视角方向探测起跳板边、对面落地板边、间距、落差、两块板的左右范围、身后助跑长度，算出同样的观测。

观测（OBS_DIM 维，全是相对量，跳的方向 = 局部 +x）：
  0 速度/300  1 竖直速度/300  2,3 速度方向相对视角(cos,sin)  4,5 视角相对跳的方向(cos,sin)  6,7 速度方向相对跳的方向(cos,sin)
  8 在地上  9 蹲着(碰撞盒)  10 正在蹲下  11 ducking  12 fuser2/1315.79  13 上一帧按着跳  14 (z-板面-36)/18
  15 阶段(0 地上 1 空中)  16 t/T0  17 离板边/200（正 = 还在板上）  18 离对面板边/300  19 离起跳板左边/200  20 离起跳板右边/200
  21 身后助跑长度/500  22 离落地板左边/200  23 离落地板右边/200  24 落差/100  25 ducktime/1000  26 间距/300  27 手的转速/10
动作 5 维：转角 前后 左右 跳 蹲（开枪恒 -1；在地上时蹲恒为不按）。空中左右键跟着想要的转向（KZ_JUMP_SYNC，同 jumpenv / 插件）。
奖励：起跳前速度增量（势函数 0.02×）；空中沿 +x 前进 0.1×；落到对面板 +5 + 0.1×(距离-间距)；失败 -3（扣回起跳前的速度分）。
"""
import os
import numpy as np
import torch

from kzsim import Params
from kzsim_gpu import GpuSim, F as PF
from ljblocks import BlockMap, random_cells

OBS_DIM = 28
ACT_DIM = 5
JUMP_VZ = 200.0
WHY = ["ok", "tap", "walkoff", "ducked", "back", "short", "timeout", "air"]


class LJBlockEnv:
    def __init__(self, n, seed=0, ncells=1024, gap=(150, 285), run_frac=0.3, device="cuda"):
        self.n, self.dev = n, torch.device(device)
        self.T0 = 600
        self.run_frac = run_frac
        self.rng = np.random.default_rng(seed)
        self.gap = gap
        self.ncells = ncells
        self.P = Params(episode_frames=10 ** 9, auto_reset=0, yaw_lp=0.4, yaw_jerk=2.0, stall_frames=10 ** 9)
        self.sim = GpuSim(n, self.P, seed)
        self.sim.set_route(np.array([[0, 0, 0, 0], [1, 0, 0, 1]], np.float32), np.zeros((1, 12), np.float32))
        # 课程：按 (间距 5 单位一档) 统计成功率，抽 cell 时多抽成功率在 50% 附近的
        self.nbin = int((gap[1] - gap[0]) // 5) + 1
        self.bin_ok = np.full(self.nbin, 0.3)
        self.new_cells()
        z = lambda dt=torch.float32: torch.zeros(n, dtype=dt, device=self.dev)
        self.cell = z(torch.long)
        self.geo = torch.zeros(n, 7, device=self.dev)
        self.ctr = torch.zeros(n, 2, device=self.dev)
        self.t, self.phase, self.air_t = z(torch.int32), z(torch.int32), z(torch.int32)
        self.prev_sp, self.prev_og, self.prev_vz, self.prev_x, self.prev_turn = z(), z(), z(), z(), z()
        self.to_x, self.to_y, self.to_speed, self.max_x, self.max_sp = z(), z(), z(), z(), z()
        self.switches, self.air_side, self.air_up = z(torch.int32), z(), z(torch.int32)
        self.run = z(torch.bool)
        self.geq_ = z()
        self.x0, self.y0 = z(), z()
        self.to_va, self.to_t = z(), z()
        self.info = []

    # ---------------------------------------------------------------- 板子
    def new_cells(self):
        cells = random_cells(self.ncells, self.rng, gap=self.gap)
        self.bm = BlockMap(cells)
        self.sim.load_map(self.bm)
        self.sim.set_route(np.array([[0, 0, 0, 0], [1, 0, 0, 1]], np.float32), np.zeros((1, 12), np.float32))
        self.cells_t = torch.from_numpy(cells).to(self.dev)
        self.ctr_t = torch.from_numpy(self.bm.centers).to(self.dev)
        self.cell_bin = np.clip(((cells[:, 7] - self.gap[0]) // 5).astype(int), 0, self.nbin - 1)

    def _pick(self, m):
        p = self.bin_ok[self.cell_bin]
        w = 0.05 + p * (1 - p) + 0.3 * (p > 0.8)  # 正好卡住的多练；已经很稳的也常练（别忘）
        w = w / w.sum()
        k = self.rng.choice(self.ncells, m, p=w)
        u = self.rng.random(m) < 0.2
        k[u] = self.rng.integers(0, self.ncells, int(u.sum()))
        return k

    # ---------------------------------------------------------------- 重置
    def _reset(self, idx):
        m = len(idx)
        if m == 0:
            return
        k = torch.from_numpy(self._pick(m)).to(self.dev)
        g = self.cells_t[k, :7]
        self.geq_[idx.long()] = self.cells_t[k, 7]
        G, D, W1, W2, L, Ld, yo = g.unbind(1)
        R = lambda: torch.rand(m, device=self.dev)
        run = R() < self.run_frac
        x = -L + 20 + (L - 40) * R()
        y = (W1 / 2 - 17).clamp(min=0) * (2 * R() - 1)
        yaw = (R() - 0.5) * (np.pi / 2)            # 大致面朝空隙（±45°）
        vx = torch.zeros(m, device=self.dev); vy = torch.zeros(m, device=self.dev)
        # 助跑开局：离板边 60–300，已经朝 +x 跑起来（只为学起跳时机；游戏里总是静止开局）
        rx = -(60 + 240 * R()); rsp = 150 + 126 * R(); ryaw = (R() - 0.5) * 0.6
        x = torch.where(run, torch.maximum(rx, -L + 20), x)
        vx = torch.where(run, rsp * torch.cos(ryaw), vx); vy = torch.where(run, rsp * torch.sin(ryaw), vy)
        yaw = torch.where(run, ryaw + (R() - 0.5) * 1.2, yaw)
        ctr = self.ctr_t[k]
        pl, plf = self.sim.pl, self.sim.plf
        ii = idx.long()
        pl[ii, :PF["rng_lo"]] = 0
        plf[ii, 0] = ctr[:, 0] + x; plf[ii, 1] = ctr[:, 1] + y; plf[ii, 2] = 36.0
        plf[ii, 3] = vx; plf[ii, 4] = vy; plf[ii, 5] = 0
        plf[ii, PF["yaw"]] = yaw
        pl[ii, PF["groundent"]] = 0
        plf[ii, PF["view_ofs"]] = 17.0
        self.cell[ii] = k; self.geo[ii] = g; self.ctr[ii] = ctr; self.run[ii] = run
        for a in (self.t, self.phase, self.air_t, self.switches, self.air_up):
            a[ii] = 0
        for a in (self.prev_vz, self.prev_turn, self.to_x, self.to_y, self.to_speed, self.air_side, self.max_sp):
            a[ii] = 0
        self.x0[ii] = ctr[:, 0] + x; self.y0[ii] = ctr[:, 1] + y
        self.prev_sp[ii] = torch.hypot(vx, vy); self.prev_og[ii] = 1; self.prev_x[ii] = x; self.max_x[ii] = x

    def reset(self):
        self._reset(torch.arange(self.n, device=self.dev))
        self.st = self.sim.states()
        return self._obs()

    # ---------------------------------------------------------------- 观测
    def _obs(self):
        s = self.st
        G, D, W1, W2, L, Ld, yo = self.geo.unbind(1)
        xr = s[:, 0] - self.ctr[:, 0]; yr = s[:, 1] - self.ctr[:, 1]
        vx, vy, vz, yaw = s[:, 3], s[:, 4], s[:, 5], s[:, 6]
        sp = torch.hypot(vx, vy); va = torch.atan2(vy, vx); mv = (sp > 1).float()
        o = torch.stack([
            sp / 300, vz / 300, mv * torch.cos(va - yaw), mv * torch.sin(va - yaw), torch.cos(yaw), torch.sin(yaw),
            mv * torch.cos(va), mv * torch.sin(va),
            s[:, 7], s[:, 12], s[:, 14], s[:, 13], s[:, 9] / 1315.789429, s[:, 8], (s[:, 2] - 36) / 18,
            self.phase.float(), self.t.float() / self.T0, -xr / 200, (G - xr) / 300, (W1 / 2 - yr) / 200, (yr + W1 / 2) / 200,
            (xr + L) / 500, (yo + W2 / 2 - yr) / 200, (yr - yo + W2 / 2) / 200, D / 100, s[:, 15] / 1000, G / 300, self.prev_turn / 10,
        ], 1)
        return o


    # ---------------------------------------------------------------- 平地 LJ 老师（jumpenv 的 22 维观测，跳的方向 = yaw0 = 0）
    # 只在空中用。老师起跳时（确定性）：速度方向 = yaw0 - 59.8°，离出发点 前 77.6 左 -81.3，第 59 帧。
    # 按这个关系把"虚拟的 yaw0 / 出发点 / 帧数"对到这一局的起跳状态上，老师看到的就是它自己熟悉的起跳后状态
    def flat_obs(self):
        s = self.st
        vx, vy, vz, yaw = s[:, 3], s[:, 4], s[:, 5], s[:, 6]
        sp = torch.hypot(vx, vy); va = torch.atan2(vy, vx); mv = (sp > 1).float()
        y0 = self.to_va + np.radians(59.8)
        c0, s0 = torch.cos(y0), torch.sin(y0)
        ox = self.to_x - (77.6 * c0 + 81.3 * s0); oy = self.to_y - (77.6 * s0 - 81.3 * c0)
        dx, dy = s[:, 0] - ox, s[:, 1] - oy
        fwd, lat = dx * c0 + dy * s0, -dx * s0 + dy * c0
        tv = 59 + (self.t.float() - self.to_t)
        air = torch.where(self.phase == 1, torch.hypot(s[:, 0] - self.to_x, s[:, 1] - self.to_y), torch.zeros_like(sp))
        return torch.stack([sp / 300, vz / 300, mv * torch.cos(va - yaw), mv * torch.sin(va - yaw), torch.cos(yaw - y0), torch.sin(yaw - y0),
                            mv * torch.cos(va - y0), mv * torch.sin(va - y0), s[:, 7], s[:, 12], s[:, 14], s[:, 13], s[:, 9] / 1315.789429, s[:, 8],
                            (s[:, 2] - 36) / 18, self.phase.float(), tv / 300, torch.zeros_like(sp),
                            fwd / 500, lat / 200, air / 300, s[:, 15] / 1000], 1)

    # ---------------------------------------------------------------- 一步
    def step(self, act):
        n = self.n
        a = torch.cat([act.clamp(-1, 1), -torch.ones(n, 1, device=self.dev)], 1)
        want = a[:, 0] * 10.0
        turn = self.prev_turn + 0.4 * (want - self.prev_turn)
        turn = torch.maximum(self.prev_turn - 2.0, torch.minimum(self.prev_turn + 2.0, turn))
        self.prev_turn = turn
        inair = self.st[:, 7] < 0.5
        m = inair & (want.abs() > 0.1)
        a[:, 2] = torch.where(m, -torch.sign(want), a[:, 2])
        a[:, 4] = torch.where(inair, a[:, 4], -torch.ones_like(a[:, 4]))   # 地上不蹲（LJ 不许蹲跳/蹲着起跳；插件同样规则）
        self.sim.map_step(a)
        s = self.st = self.sim.states()
        G, D, W1, W2, L, Ld, yo = self.geo.unbind(1)
        og = s[:, 7]; vz = s[:, 5]; sp = torch.hypot(s[:, 3], s[:, 4])
        xr = s[:, 0] - self.ctr[:, 0]; yr = s[:, 1] - self.ctr[:, 1]; z = s[:, 2]
        self.t += 1
        rew = torch.zeros(n, device=self.dev)
        why = torch.full((n,), -1, dtype=torch.int32, device=self.dev)
        k = 0.02
        pre = self.phase == 0
        rew += torch.where(pre, k * (sp - self.prev_sp) - 0.0005, torch.zeros_like(sp))
        left = pre & (self.prev_og > 0.5) & (og < 0.5)
        jumped = left & (vz > JUMP_VZ)
        noj = left & ~jumped
        why = torch.where(noj, torch.where(xr > 0, 2, 1), why)
        ducked = jumped & (s[:, 12] > 0.5)
        why = torch.where(ducked, 3, why)
        go = jumped & ~ducked
        self.phase = torch.where(go, 1, self.phase)
        self.to_x = torch.where(go, s[:, 0], self.to_x); self.to_y = torch.where(go, s[:, 1], self.to_y)
        self.to_speed = torch.where(go, sp, self.to_speed)
        self.to_va = torch.where(go, torch.atan2(s[:, 4], s[:, 3]), self.to_va); self.to_t = torch.where(go, self.t.float(), self.to_t)
        air = (self.phase == 1) & (why < 0) & ~go
        rew += torch.where(air, 0.1 * (xr - self.prev_x), torch.zeros_like(sp))
        up = air & (sp > self.prev_sp + 1e-3)
        self.air_up += up.int()
        rew -= 0.03 * (air & ~up).float()
        rew += torch.where(air, 0.05 * (sp - self.prev_sp).clamp(-5, 5), torch.zeros_like(sp))   # 空中加速（划步同步）
        side = torch.sign(a[:, 2]) * (a[:, 2].abs() > 0.33).float()
        sw = air & (side != 0) & (self.air_side != 0) & (side != self.air_side)
        self.switches += sw.int()
        rew -= 0.5 * (sw & (self.switches + 1 > 7)).float()
        self.air_side = torch.where(air & (side != 0), side, self.air_side)
        self.air_t += air.int()
        self.max_x = torch.maximum(self.max_x, xr); self.max_sp = torch.where(air, torch.maximum(self.max_sp, sp), self.max_sp)
        landed = air & (self.air_t > 2) & ((og > 0.5) | (vz - self.prev_vz > 100))
        dist = torch.hypot(s[:, 0] - self.to_x, s[:, 1] - self.to_y) + 32
        ok = landed & (xr >= G - 17)
        why = torch.where(ok, 0, why)
        why = torch.where(landed & ~ok, 4, why)
        fell = air & ~landed & (z < 36 - D - 60)
        why = torch.where(fell & (why < 0), 5, why)
        why = torch.where((why < 0) & pre & (self.t >= self.T0), 6, why)
        why = torch.where((why < 0) & (self.air_t > 300), 7, why)
        done = why >= 0
        fail = done & (why != 0)
        rew += torch.where(ok, 5 + 0.2 * (xr - (G - 17)), torch.zeros_like(sp))   # 落点越过对面板边越多越好（贴着板边起跳 + 飞得远）
        rew += torch.where(fail, -3 - k * torch.where(self.phase == 0, sp, self.to_speed), torch.zeros_like(sp))
        self.prev_sp = sp; self.prev_og = og; self.prev_vz = vz; self.prev_x = xr
        if done.any():
            idx = done.nonzero().squeeze(1)
            margin = torch.where(why == 0, dist - G, self.max_x - (G - 16))
            self.info.append(torch.stack([why[idx].float(), G[idx], D[idx], dist[idx], self.to_speed[idx], margin[idx], self.run[idx].float(),
                                          (self.switches[idx] + 1).float(), self.air_up[idx].float() / self.air_t[idx].clamp(min=1).float(), self.geq_[idx]], 1))
            self._reset(idx)
            self.st = self.sim.states()
        return self._obs(), rew, done

    # ---------------------------------------------------------------- 统计
    def pop_info(self):
        if not self.info:
            return None
        I = torch.cat(self.info).cpu().numpy(); self.info = []
        # 课程：静止开局的成功率，按间距分档（EMA）
        st = I[I[:, 6] < 0.5]
        b = np.clip(((st[:, 9] - self.gap[0]) // 5).astype(int), 0, self.nbin - 1)
        for j in range(self.nbin):
            m = b == j
            if m.sum() >= 5:
                self.bin_ok[j] = 0.7 * self.bin_ok[j] + 0.3 * float((st[m, 0] == 0).mean())
        return I
