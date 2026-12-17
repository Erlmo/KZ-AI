"""照录像跟着跑的跟踪控制器（两种用途共用）：
- 难点搜索（seg_search.py）：按时间对齐录像帧，在它上面加扰动搜出能过的操作；
- 录像残差训练（ppo.py --residual）：按路线进度对齐录像帧，AI 只学在它上面的修正量。

视角：录像给的是每帧绝对朝向；这里算出"让实际朝向贴住录像朝向"所需的转角动作，
考虑了模拟器里的手的惯性（KZ_YAW_LP）和转速变化限制（KZ_YAW_JERK）。
按键：直接取录像那一帧的前后/左右/跳/蹲。
"""
import os

import numpy as np

from demo import IN_DUCK, IN_JUMP

MAX_YAW_DEG = 10.0


def wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


class Tracker:
    def __init__(self, course, lp=None):
        D = course.D
        self.k0, self.k1 = course.k0, course.k1
        self.yaw = D["yaw"].astype(np.float64)
        self.fm = np.sign(D["fm"]).astype(np.float32)
        self.sm = np.sign(D["sm"]).astype(np.float32)
        self.jump = np.where(D["btn"] & IN_JUMP, 1.0, -1.0).astype(np.float32)
        self.duck = np.where(D["btn"] & IN_DUCK, 1.0, -1.0).astype(np.float32)
        self.lp = float(os.environ.get("KZ_YAW_LP", "0") or 0) if lp is None else lp
        # 进度 → 录像帧：demo_s[j] 是第 k0+j 帧的进度（单调不减）
        self.demo_s = np.asarray(course.demo_s, np.float64)
        # KZ_TRACK_SKIP_IDLE：录像里没按任何键的帧（例如传送门落点站着不动）跳到后面第一个按键帧，
        # 否则跟踪会原地站住、被"卡住"判定结束（mojito 96.3%）
        # 值是录像帧范围 "a-b"（可逗号分隔多段），只在这些范围里跳没按移动键的帧
        self.nxt = None
        rng_s = os.environ.get("KZ_TRACK_SKIP_IDLE", "")
        if rng_s:
            n = len(self.yaw)
            act = (self.fm != 0) | (self.sm != 0)
            inr = np.zeros(n, bool)
            for part in rng_s.split(","):
                lo, hi = (int(x) for x in part.split("-"))
                inr[max(lo, 0):min(hi, n)] = True
            nxt = np.arange(n)
            nxt_on = n - 1
            for k in range(n - 1, -1, -1):
                if act[k]:
                    nxt_on = k
                elif inr[k] and nxt_on - k <= 300:
                    nxt[k] = nxt_on
            self.nxt = nxt

    def frame_at(self, s, lead=1):
        """路线进度 s（地图单位，可为数组）→ 对应的录像帧号（往前看 lead 帧）。"""
        j = np.searchsorted(self.demo_s, np.asarray(s, np.float64), side="right") - 1
        k = np.clip(self.k0 + j + lead, self.k0 + 1, self.k1)
        if self.nxt is not None:
            k = np.clip(self.nxt[k], self.k0 + 1, self.k1)
        return k

    def action(self, k, yaw_rad, prev_turn_deg):
        """k: 每个环境要对齐的录像帧号 (n,)；yaw_rad: 当前朝向（弧度）；prev_turn_deg: 上一帧实际转角（度）。
        返回 (n, 6) 动作：让下一帧朝向 = 录像第 k 帧朝向。"""
        k = np.clip(np.asarray(k), self.k0, self.k1)
        want = wrap_deg(self.yaw[k] - np.degrees(yaw_rad))  # 这一帧需要转的角度
        if 0 < self.lp < 1:
            cmd = prev_turn_deg + (want - prev_turn_deg) / self.lp
        else:
            cmd = want
        a = np.zeros((len(k), 6), np.float32)
        a[:, 0] = np.clip(cmd / MAX_YAW_DEG, -1, 1)
        a[:, 1] = self.fm[k]
        a[:, 2] = self.sm[k]
        a[:, 3] = self.jump[k]
        a[:, 4] = self.duck[k]
        a[:, 5] = -1.0
        return a
