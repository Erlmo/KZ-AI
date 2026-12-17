"""平地跳远环境：LJ（Long Jump，距离越远越好）和 MCJ（Multi CountJump：地上连续蹲跳 + 左右加速，最后起跳，起跳速度越快越好）。

用模拟器的无限平地（z=0），每局从静止开始，朝向随机（yaw0）。模型只看相对量（速度、朝向相对 yaw0、离出发点的前后/左右距离），
所以游戏里站在任意一块平地上按键就能原地起跳。

规则（标准 KZ jumpstats）：
  LJ ：地上不许蹲跳（duck-tap 弹起），起跳时不能蹲着；起跳点到落地点水平距离 + 32 = 成绩。
  MCJ：起跳前至少 2 次地上蹲跳（duck-tap 弹起），起跳时不能蹲着；成绩 = 起跳瞬间水平速度（也记录跳远距离）。
  两种都要求一直在出发朝向附近：左右偏离 > LAT_MAX 或往回跑 > 100 判失败（游戏里平地不是无限大）。
"""
import os
import numpy as np

from kzsim import Params, Sim, STATE_FIELDS

F = {k: i for i, k in enumerate(STATE_FIELDS)}
OBS_DIM = 22
ACT_DIM = 5          # 转角 前后 左右 跳 蹲（开枪恒为 -1）
LAT_MAX = 300.0
JUMP_VZ = 200.0      # 起跳：离地时竖直速度 > 200（正常跳 268）；蹲跳弹起离地时竖直速度约 0


class JumpEnv:
    def __init__(self, n, mode="lj", seed=0, params=None):
        assert mode in ("lj", "mcj")
        self.n, self.mode = n, mode
        self.T0 = 300 if mode == "lj" else 500           # 起跳前最多几帧（3 秒 / 5 秒）
        self.sim = Sim(n, params or Params(episode_frames=10 ** 9, auto_reset=0), seed)
        # 空中划步同步（KZ_JUMP_SYNC，默认开）：空中左右键跟着实际转向走（往左转按 A、往右转按 D），和录像里高手一样（91%）；
        # 游戏插件的跳跃模式要用同一规则。需要复现模拟器里的手部惯性 / 限速，算出这一帧真实转多少度
        self.sync = os.environ.get("KZ_JUMP_SYNC", "1") != "0"
        self.lp = float(os.environ.get("KZ_YAW_LP", "0") or 0); self.jerk = float(os.environ.get("KZ_YAW_JERK", "0") or 0)
        self.prev_turn = np.zeros(n, np.float32)
        self.sim.reset()
        self.rng = np.random.default_rng(seed)
        z = lambda dt=np.float32: np.zeros(n, dt)
        self.yaw0, self.t, self.phase, self.taps = z(), z(np.int32), z(np.int32), z(np.int32)
        self.org0, self.to_pos = np.zeros((n, 2), np.float32), np.zeros((n, 2), np.float32)
        self.prev_sp, self.prev_og, self.prev_air, self.prev_vz = z(), z(), z(), z()
        self.gnd = z(np.int32)
        self.air_side, self.switches, self.air_up = z(), z(np.int32), z(np.int32)   # 空中当前左右键、换键次数（划几下）、速度在涨的帧数（同步率）   # 连续在地上的帧数（MCJ 连蹲判定用）
        self.to_speed, self.air_t = z(), z(np.int32)
        self.st = None
        self.info = []   # 每局结束：dict(mode, ok, dist, pre, taps, frames)

    # ---------------------------------------------------------------- 重置
    def _reset_one(self, i):
        yaw = self.rng.uniform(-np.pi, np.pi)
        self.sim.set_state(i, x=0.0, y=0.0, z=36.0, vx=0.0, vy=0.0, vz=0.0, yaw=float(yaw), onground=1.0, oldjump=0.0,
                           fuser2=0.0, frame=0.0, keys=0.0, usehull=0.0, ducking=0.0, induck=0.0, ducktime=0.0,
                           oldduck=0.0, view_ofs=17.0)
        self.prev_turn[i] = 0; self.yaw0[i] = yaw; self.t[i] = 0; self.phase[i] = 0; self.taps[i] = 0; self.gnd[i] = 0; self.air_side[i] = 0; self.switches[i] = 0; self.air_up[i] = 0
        self.org0[i] = 0; self.to_pos[i] = 0; self.prev_sp[i] = 0; self.prev_og[i] = 1; self.prev_air[i] = 0; self.prev_vz[i] = 0
        self.to_speed[i] = 0; self.air_t[i] = 0

    def reset(self):
        for i in range(self.n):
            self._reset_one(i)
        self.st = self.sim.states()
        return self._obs()

    # ---------------------------------------------------------------- 观测
    def _obs(self):
        s = self.st
        vx, vy, vz, yaw = s[:, F["vx"]], s[:, F["vy"]], s[:, F["vz"]], s[:, F["yaw"]]
        sp = np.hypot(vx, vy); va = np.arctan2(vy, vx); mv = sp > 1
        dx, dy = s[:, F["x"]] - self.org0[:, 0], s[:, F["y"]] - self.org0[:, 1]
        c0, s0 = np.cos(self.yaw0), np.sin(self.yaw0)
        fwd, lat = dx * c0 + dy * s0, -dx * s0 + dy * c0
        air = np.where(self.phase == 1, np.hypot(s[:, F["x"]] - self.to_pos[:, 0], s[:, F["y"]] - self.to_pos[:, 1]), 0)
        o = np.stack([
            sp / 300, vz / 300,
            np.where(mv, np.cos(va - yaw), 0), np.where(mv, np.sin(va - yaw), 0),
            np.cos(yaw - self.yaw0), np.sin(yaw - self.yaw0),
            np.where(mv, np.cos(va - self.yaw0), 0), np.where(mv, np.sin(va - self.yaw0), 0),
            s[:, F["onground"]], s[:, F["usehull"]], s[:, F["induck"]], s[:, F["ducking"]],
            s[:, F["fuser2"]] / 1315.789429, s[:, F["oldjump"]], (s[:, F["z"]] - 36) / 18,
            self.phase.astype(np.float32), self.t / self.T0, np.minimum(self.taps, 8) / 4,
            fwd / 500, lat / 200, air / 300, s[:, F["ducktime"]] / 1000,
        ], 1).astype(np.float32)
        return o

    # ---------------------------------------------------------------- 一步
    def step(self, act):
        a = np.concatenate([np.clip(act, -1, 1), -np.ones((self.n, 1), np.float32)], 1).astype(np.float32)
        turn = a[:, 0] * 10.0
        if 0 < self.lp < 1: turn = self.prev_turn + self.lp * (turn - self.prev_turn)
        if self.jerk > 0: turn = np.clip(turn, self.prev_turn - self.jerk, self.prev_turn + self.jerk)
        self.prev_turn = turn.astype(np.float32)
        if self.sync:
            inair = self.st[:, F["onground"]] < 0.5
            want = a[:, 0] * 10.0                       # 想要的转向（手的意图）；实际转向因惯性滞后，按键跟意图走
            m = inair & (np.abs(want) > 0.1)
            a[m, 2] = -np.sign(want[m])
        self.last_a = a
        self.sim.step(a)
        s = self.st = self.sim.states()
        og = s[:, F["onground"]]; vz = s[:, F["vz"]]
        sp = np.hypot(s[:, F["vx"]], s[:, F["vy"]])
        xy = s[:, [F["x"], F["y"]]]
        self.t += 1
        rew = np.zeros(self.n, np.float32); done = np.zeros(self.n, bool)
        c0, s0 = np.cos(self.yaw0), np.sin(self.yaw0)
        d = xy - self.org0; fwd = d[:, 0] * c0 + d[:, 1] * s0; lat = -d[:, 0] * s0 + d[:, 1] * c0
        k = 0.02 if self.mode == "lj" else 0.05            # 起跳前：速度增量奖励（势函数，累计 = k × 起跳速度）
        pre = self.phase == 0
        rew[pre] += k * (sp[pre] - self.prev_sp[pre])
        # 起跳 / 蹲跳弹起
        left = pre & (self.prev_og > 0.5) & (og < 0.5)
        jumped = left & (vz > JUMP_VZ)
        tap = left & ~jumped
        # MCJ 是连续的：蹲跳弹起之间、最后一次落地到起跳，在地上不能超过 CHAIN 帧（同 jumpstats：落地就接着蹲/跳），否则连蹲重新计数
        CHAIN = int(os.environ.get("KZ_MCJ_CHAIN", "4"))
        broken = tap & (self.taps > 0) & (self.gnd > CHAIN)
        self.taps[broken] = 0
        self.taps[tap] += 1
        ends = []
        for i in np.flatnonzero(tap):
            if self.mode == "lj":                            # LJ 不许蹲跳
                rew[i] += -3 - k * sp[i]; done[i] = True; ends.append((i, False, 0.0, sp[i], 'tap'))
        for i in np.flatnonzero(jumped):
            ducked = s[i, F["usehull"]] > 0.5
            ok = not ducked and (self.taps[i] == 0 if self.mode == "lj" else (self.taps[i] >= 2 and self.gnd[i] <= CHAIN))
            if not ok:
                rew[i] += -3 - k * sp[i]; done[i] = True; ends.append((i, False, 0.0, sp[i], 'ducked' if ducked else ('chain' if self.taps[i] >= 2 else 'taps'))); continue
            self.phase[i] = 1; self.to_pos[i] = xy[i]; self.to_speed[i] = sp[i]; self.prev_air[i] = 0
        # 空中：离起跳点的水平距离增量（累计 = 落地距离）
        air = (self.phase == 1) & ~done
        dist = np.hypot(xy[:, 0] - self.to_pos[:, 0], xy[:, 1] - self.to_pos[:, 1])
        ka = 0.1 if self.mode == "lj" else 0.02
        rew[air] += ka * (dist[air] - self.prev_air[air])
        # 跳法风格（LJ）：同步率——空中速度不涨的帧扣分；划步数——超过 KZ_LJ_STRAFES 下之后每多换一次键扣分（cd_bhop 示范：6 下）
        up = air & (sp > self.prev_sp + 1e-3); self.air_up[up] += 1
        if self.mode == "lj":
            rew[air & ~up] -= float(os.environ.get("KZ_LJ_SYNC_PEN", "0.03"))
            side = np.sign(self.last_a[:, 2]) * (np.abs(self.last_a[:, 2]) > 0.33)
            sw = air & (side != 0) & (self.air_side != 0) & (side != self.air_side)
            self.switches[sw] += 1
            maxs = int(os.environ.get("KZ_LJ_STRAFES", "7"))
            rew[sw & (self.switches + 1 > maxs)] -= float(os.environ.get("KZ_LJ_STRAFE_PEN", "0.5"))
            self.air_side = np.where(air & (side != 0), side, self.air_side)
        self.prev_air[air] = dist[air]; self.air_t[air] += 1
        landed = air & ((og > 0.5) | (vz - self.prev_vz > 100)) & (self.air_t > 2)   # 落地同一帧又跳起（连跳）时看不到 onground：竖直速度突然变大也算落地
        for i in np.flatnonzero(landed):
            done[i] = True; ends.append((i, True, float(dist[i] + 32), float(self.to_speed[i]), 'ok'))
        # 失败：跑偏 / 起跳前超时 / 空中太久
        bad = ~done & ((np.abs(lat) > LAT_MAX) | (fwd < -100) | (pre & (self.t >= self.T0)) | (self.air_t > 300))
        for i in np.flatnonzero(bad):
            rew[i] += -3 - (k * sp[i] if self.phase[i] == 0 else 0); done[i] = True; ends.append((i, False, 0.0, sp[i], 'lat' if abs(lat[i]) > LAT_MAX else 'back' if fwd[i] < -100 else 'timeout' if self.phase[i] == 0 else 'air'))
        rew -= 0.002 * np.maximum(0, np.abs(lat) - 150) / 50     # 软约束：别偏太多
        self.gnd = np.where(og > 0.5, self.gnd + 1, 0).astype(np.int32)
        self.prev_sp = sp; self.prev_og = og; self.prev_vz = vz
        for i, ok, dist_, pre_, why in ends:
            self.info.append(dict(mode=self.mode, ok=ok, dist=dist_, pre=float(pre_), taps=int(self.taps[i]), frames=int(self.t[i]), why=why,
                                  strafes=int(self.switches[i]) + 1, sync=float(self.air_up[i]) / max(1, int(self.air_t[i]))))
        for i in np.flatnonzero(done):
            self._reset_one(i)
        if done.any():
            self.st = self.sim.states()
        return self._obs(), rew, done
