"""slide_gs_longjumps 过板子环境：从起跳台上静止开始，助跑、在台边起跳（LJ，地上不许蹲跳），飞过 257 单位的空隙，落到对面低一截的台子上。

地图：30 个房间（rooms.json，measure 见 blockenv 文档/对话），每个房间起跳台 927×159（中心可站范围），南北两侧各有一块落地台，
水平间距都是 289（中心可站边到边）= 板子间距 257；落差从 105（150a151）到 47（208a209），每个房间少 2：落差越小越难。
朝向决定往哪边跳（面朝北半边就跳北边的台子），游戏里同样规则。

观测（24 维，都是相对量；游戏插件按玩家所在房间算同样的量）：
  速度/300、竖直速度/300、速度方向相对视角(cos,sin)、视角相对起跳方向(cos,sin)、速度方向相对起跳方向(cos,sin)、
  在地上、蹲（碰撞盒）、正在蹲下、蹲着、fuser2/1315.79、上一帧按着跳、(z-台面)/18、
  阶段（0 地上 1 空中）、t/T0、离本台边（沿起跳方向，正 = 还在台上）/200、离对面台边/300、
  离台子左端/500、离台子右端/500（左右按起跳方向看）、落差/100、ducktime/1000
奖励：起跳前速度增量（势函数）；空中沿起跳方向前进量；落到对面台子 +5 + 落点越过台边的余量 × 0.05；失败 -3。
"""
import json, os
import numpy as np

from kzsim import Params, Sim, STATE_FIELDS
from mapdata import MapData

F = {k: i for i, k in enumerate(STATE_FIELDS)}
OBS_DIM = 24
ACT_DIM = 5
JUMP_VZ = 200.0
HERE = os.path.dirname(os.path.abspath(__file__))
BSP = os.path.join(HERE, "maps", "slide_gs_longjumps", "slide_gs_longjumps.bsp")
ROOMS = json.load(open(os.path.join(HERE, "maps", "slide_gs_longjumps", "rooms.json")))


def room_dir_geom(R, d):
    """房间 R、方向 d（+1 北 / -1 南）：本台边（中心可站，沿 y）、对面台边、对面台面、落差"""
    if d > 0:
        return R["yhi"], R["far_n"], R["farfloor_n"], R["floor"] - R["farfloor_n"]
    return R["ylo"], R["far_s"], R["farfloor_s"], R["floor"] - R["farfloor_s"]


class BlockEnv:
    def __init__(self, n, seed=0, params=None, rooms=None):
        self.n = n
        self.T0 = 400
        self.run_frac = float(os.environ.get("KZ_BLOCK_RUN", "0.6"))   # 助跑开局的比例
        # 往后退的终点线（课程）：飞到对面台面高度时，离台边还差不到 slack 就算"过了"（奖励、课程用）；
        # 过了 slack 往回收 0.03，没过放宽 0.015 → 稳定在约 1/3 成功率，最后收到 0 = 真的落到台子上
        self.slack_r = np.full(len(ROOMS), float(os.environ.get("KZ_BLOCK_SLACK", "150")))   # 每个房间自己的终点线
        self.sim = Sim(n, params or Params(episode_frames=10 ** 9, auto_reset=0), seed)
        self.sim.load_map(MapData(BSP))
        self.sync = os.environ.get("KZ_JUMP_SYNC", "1") != "0"
        self.lp = float(os.environ.get("KZ_YAW_LP", "0") or 0); self.jerk = float(os.environ.get("KZ_YAW_JERK", "0") or 0)
        self.rng = np.random.default_rng(seed)
        if rooms is None and os.environ.get("KZ_BLOCK_ROOMS"):   # 例如 0-11：只练前 12 个房间（落差 105–83）
            lo, hi = map(int, os.environ["KZ_BLOCK_ROOMS"].split("-")); rooms = list(range(lo, hi + 1))
        self.rooms = list(range(len(ROOMS))) if rooms is None else rooms
        self.room_ok = np.full(len(ROOMS), 0.0)      # 每个房间最近成功率（课程：多练正好卡住的房间）
        z = lambda dt=np.float32: np.zeros(n, dt)
        self.room, self.dir = z(np.int32), z()
        self.run_start = np.zeros(n, bool)
        self.edge, self.far, self.farfloor, self.drop, self.floor = z(), z(), z(), z(), z()
        self.xlo, self.xhi = z(), z()
        self.t, self.phase, self.air_t = z(np.int32), z(np.int32), z(np.int32)
        self.prev_turn, self.prev_sp, self.prev_og, self.prev_vz, self.prev_along = z(), z(), z(), z(), z()
        self.to_speed, self.to_along = z(), z()
        self.air_side, self.switches, self.air_up = z(), z(np.int32), z(np.int32)
        self.st = None
        self.last_a = None
        self.info = []

    # ---------------------------------------------------------------- 重置
    def _pick_room(self):
        ok = self.room_ok[self.rooms]
        w = 0.15 + 4 * ok * (1 - ok) + 0.6 * (ok < 0.05) * (np.arange(len(self.rooms)) <= np.argmax(ok < 0.05) + 1)
        return self.rooms[self.rng.choice(len(self.rooms), p=w / w.sum())]

    def _reset_one(self, i):
        r = self._pick_room(); R = ROOMS[r]
        run = self.rng.random() < self.run_frac
        if run:   # 助跑开局（课程）：已经朝台边跑起来了，先学起跳和空中，再慢慢学从静止助跑
            d = 1.0 if self.rng.random() < 0.5 else -1.0
            dang = np.pi / 2 * d
            vang = dang + self.rng.uniform(-0.5, 0.5); spd = self.rng.uniform(150, 275)
            yaw = vang + self.rng.uniform(-0.6, 0.6)
            edge, far, farfloor, drop = room_dir_geom(R, d)
            back = self.rng.uniform(10, 150)
            x = self.rng.uniform(R["xlo"] + 120, R["xhi"] - 120); y = edge - d * min(back, 150)
            vx, vy = spd * np.cos(vang), spd * np.sin(vang)
        else:
            yaw = self.rng.uniform(-np.pi, np.pi)
            d = 1.0 if np.sin(yaw) >= 0 else -1.0            # 面朝北半边 → 跳北边
            edge, far, farfloor, drop = room_dir_geom(R, d)
            x = self.rng.uniform(R["xlo"] + 40, R["xhi"] - 40)
            y = self.rng.uniform(R["ylo"] + 8, R["yhi"] - 8)
            vx = vy = 0.0
        self.sim.set_state(i, x=float(x), y=float(y), z=float(R["floor"]), vx=float(vx), vy=float(vy), vz=0.0, yaw=float(yaw), onground=1.0, oldjump=0.0,
                           fuser2=0.0, frame=0.0, keys=0.0, usehull=0.0, ducking=0.0, induck=0.0, ducktime=0.0, oldduck=0.0, view_ofs=17.0)
        self.room[i] = r; self.dir[i] = d
        self.edge[i], self.far[i], self.farfloor[i], self.drop[i], self.floor[i] = edge, far, farfloor, drop, R["floor"]
        self.xlo[i], self.xhi[i] = R["xlo"], R["xhi"]
        self.t[i] = 0; self.phase[i] = 0; self.air_t[i] = 0
        self.prev_turn[i] = 0; self.prev_sp[i] = 0; self.prev_og[i] = 1; self.prev_vz[i] = 0; self.prev_along[i] = 0
        self.run_start[i] = run
        self.to_speed[i] = 0; self.to_along[i] = 0; self.air_side[i] = 0; self.switches[i] = 0; self.air_up[i] = 0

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
        dang = np.where(self.dir > 0, np.pi / 2, -np.pi / 2)
        y = s[:, F["y"]]; x = s[:, F["x"]]
        to_edge = (self.edge - y) * self.dir             # 正 = 还没到台边
        to_far = (self.far - y) * self.dir
        # 左右按起跳方向看：北跳时左 = -x 方向（xlo），南跳时左 = +x
        left = np.where(self.dir > 0, x - self.xlo, self.xhi - x); right = np.where(self.dir > 0, self.xhi - x, x - self.xlo)
        o = np.stack([
            sp / 300, vz / 300,
            np.where(mv, np.cos(va - yaw), 0), np.where(mv, np.sin(va - yaw), 0),
            np.cos(yaw - dang), np.sin(yaw - dang),
            np.where(mv, np.cos(va - dang), 0), np.where(mv, np.sin(va - dang), 0),
            s[:, F["onground"]], s[:, F["usehull"]], s[:, F["induck"]], s[:, F["ducking"]],
            s[:, F["fuser2"]] / 1315.789429, s[:, F["oldjump"]], (s[:, F["z"]] - self.floor) / 18,
            self.phase.astype(np.float32), self.t / self.T0, to_edge / 200, to_far / 300,
            left / 500, right / 500, self.drop / 100, s[:, F["ducktime"]] / 1000,
        ], 1).astype(np.float32)
        return np.concatenate([o, np.zeros((self.n, OBS_DIM - o.shape[1]), np.float32)], 1)

    # ---------------------------------------------------------------- 一步
    def step(self, act):
        a = np.concatenate([np.clip(act, -1, 1), -np.ones((self.n, 1), np.float32)], 1).astype(np.float32)
        turn = a[:, 0] * 10.0
        if 0 < self.lp < 1: turn = self.prev_turn + self.lp * (turn - self.prev_turn)
        if self.jerk > 0: turn = np.clip(turn, self.prev_turn - self.jerk, self.prev_turn + self.jerk)
        self.prev_turn = turn.astype(np.float32)
        if self.sync:   # 空中左右键跟着想要的转向（同 jumpenv / 插件）
            inair = self.st[:, F["onground"]] < 0.5
            want = a[:, 0] * 10.0
            m = inair & (np.abs(want) > 0.1)
            a[m, 2] = -np.sign(want[m])
        self.last_a = a
        self.sim.step(a)
        s = self.st = self.sim.states()
        og = s[:, F["onground"]]; vz = s[:, F["vz"]]; z = s[:, F["z"]]; y = s[:, F["y"]]; x = s[:, F["x"]]
        feet = z - np.where(s[:, F["usehull"]] > 0.5, 18.0, 36.0)      # 脚底高度（空中蹲下时原点会低 18）
        sp = np.hypot(s[:, F["vx"]], s[:, F["vy"]])
        along = y * self.dir
        self.t += 1
        rew = np.zeros(self.n, np.float32); done = np.zeros(self.n, bool); ends = []
        k = 0.02
        pre = self.phase == 0
        rew[pre] += k * (sp[pre] - self.prev_sp[pre])
        left_g = pre & (self.prev_og > 0.5) & (og < 0.5)
        jumped = left_g & (vz > JUMP_VZ)
        for i in np.flatnonzero(left_g & ~jumped):        # 走下台子 / 蹲跳弹起
            rew[i] += -3 - k * sp[i]; done[i] = True; ends.append((i, False, "walked off" if vz[i] < 1 else "duck-tap", 0.0))
        for i in np.flatnonzero(jumped & ~done):
            if s[i, F["usehull"]] > 0.5:
                rew[i] += -3 - k * sp[i]; done[i] = True; ends.append((i, False, "ducked", 0.0)); continue
            self.phase[i] = 1; self.to_speed[i] = sp[i]; self.to_along[i] = along[i]; self.prev_along[i] = along[i]
        air = (self.phase == 1) & ~done
        rew[air] += 0.05 * (along[air] - self.prev_along[air])
        self.prev_along[air] = along[air]; self.air_t[air] += 1
        up = air & (sp > self.prev_sp + 1e-3); self.air_up[up] += 1
        side = np.sign(a[:, 2]) * (np.abs(a[:, 2]) > 0.33)
        sw = air & (side != 0) & (self.air_side != 0) & (side != self.air_side); self.switches[sw] += 1
        self.air_side = np.where(air & (side != 0), side, self.air_side)
        # 落地：对面台子上（成功）/ 别处（失败）
        landed = air & (og > 0.5) & (self.air_t > 2)
        for i in np.flatnonzero(landed):
            margin = (y[i] - self.far[i]) * self.dir[i]
            ok = abs(feet[i] - (self.farfloor[i] - 36)) < 2 and margin >= 0
            if ok:
                rew[i] += 5 + 0.05 * margin; ends.append((i, True, "ok", float(margin)))
            else:
                rew[i] += -3; ends.append((i, False, "landed short" if margin < 0 else "bad landing", float(margin)))
            done[i] = True
        # 失败：掉到对面台面以下（滑坡 / 坑）、起跳前超时、跑出台子（不该发生）、空中太久
        fell = ~done & (self.phase == 1) & (feet < self.farfloor - 36 - 4)
        for i in np.flatnonzero(fell):
            mg = float((y[i] - self.far[i]) * self.dir[i])
            if mg >= -self.slack_r[self.room[i]]:   # 课程：差一点也算过（不是真成功）
                rew[i] += 5 + 0.05 * mg; ends.append((i, False, "near", mg))
            else:
                rew[i] += -3; ends.append((i, False, "short", mg))
            done[i] = True
        bad = ~done & ((pre & (self.t >= self.T0)) | (self.air_t > 300) | (z < self.floor - 300))
        for i in np.flatnonzero(bad):
            rew[i] += -3 - (k * sp[i] if self.phase[i] == 0 else 0); done[i] = True; ends.append((i, False, "timeout", 0.0))
        self.prev_sp = sp; self.prev_og = og; self.prev_vz = vz
        for i, ok, why, margin in ends:
            r = self.room[i]
            if self.phase[i] == 1 or why == "walked off":
                self.slack_r[r] = max(0.0, self.slack_r[r] - 0.3) if (ok or why == "near") else min(200.0, self.slack_r[r] + 0.15)
            if not self.run_start[i]: self.room_ok[r] = 0.98 * self.room_ok[r] + 0.02 * float(ok)
            self.info.append(dict(mode="block", run=bool(self.run_start[i]), ok=ok, why=why, room=int(r), drop=float(self.drop[i]), lj=int(ROOMS[r].get("lj_n" if self.dir[i] > 0 else "lj_s", 0)), margin=margin,
                                  pre=float(self.to_speed[i]), dist=float(margin), taps=0, frames=int(self.t[i]),
                                  strafes=int(self.switches[i]) + 1, sync=float(self.air_up[i]) / max(1, int(self.air_t[i]))))
        for i in np.flatnonzero(done):
            self._reset_one(i)
        if done.any():
            self.st = self.sim.states()
        return self._obs(), rew, done


# 兼容：日志里显示训练房间的平均终点线
BlockEnv.slack = property(lambda self: float(np.mean(self.slack_r[self.rooms])), lambda self, v: self.slack_r.fill(v))
