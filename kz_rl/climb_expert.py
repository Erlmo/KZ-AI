import os
"""攀岩跳打法（只看当前状态，12-14）：给定一跳的几何（录像停住点、助跑方向、落点）和参数，任何状态下都能算出该按什么。
没有计时器、没有阶段变量，所以 (1) 模型能模仿（同一个状态永远同一个动作），(2) 能给模型自己跑到的任何状态标正确动作（边跑边纠正）。

坐标：Q = 助跑起点 = 录像停住点 + back·u + lat·n（u 助跑方向，n 左手方向）；s = (位置-Q)·u（沿助跑方向走了多远），e = 横向偏差。
地上：
  在目标台子上（离落点水平 < land_r、高差 < land_dz）→ 什么都不按（这一跳完成，交给下一段）
  s > D + 4（已经过了起跳点）→ 马上跳（下落后落地就连跳：WJ / CJ 落地起跳 / SCJ）
  在跑（沿 u 往前走 > 5，且 s > -12、|e| < 24）或 已到起点（离 Q < 8 且速度 < 25）→ W 助跑，朝 Yr；
      takeoff=0：s ≥ D 按跳（LJ/HJ）；takeoff=1：D-4 ≤ s < D 按蹲（蹲点弹离地，CJ 类）；takeoff=2：不跳，跑下台边
  否则 → 用方向键走回 Q（不蹲；速度 > 80 就松键），朝 Yr
空中：同步左右加速（转角 ±amp + steer·朝落点修正；转向左就按 A），每 half 帧换一次边。
  空中计时是唯一的记忆：离开助跑台起算，中间落地连跳不重新计（在空中位置+速度几乎唯一确定飞了多久，模型能从状态推出来）；
  地面部分（走回、停住、助跑、起跳）完全只看状态——原来学不像就是这部分（同一个站着的状态有时该退、有时该跑）。
  下落中、离落点高度在 [-30, duck_h) 且离落点水平 < 160 → 蹲（落地前蹲上台）
"""
import numpy as np

# 名字, 下限, 上限, 初值, 初始标准差
PDEF = [("back",     -100,   40,  -5,  25),
        ("lat",       -24,   24,   0,   8),
        ("yaw_off",   -25,   25,   0,   6),
        ("run_dist",    0,  260,  60,  30),   # 从 Q 起跑多远起跳 / 蹲点
        ("pre_turn", -1.6,  1.6,   0, 0.5),   # 地面边跑边转（左右加速），侧键反号；|x|<0.3 不用
        ("takeoff",  -0.5, 2.49,   0, 0.8),   # 0 跳（LJ/HJ） 1 蹲点（CJ） 2 跑下台边（WJ）
        ("air_amp",     0,  4.5,   2, 1.0),
        ("air_half",    5,   40,  15,   8),
        ("air_phase",  -1,    1,   0, 0.6),
        ("steer",       0,  0.4, 0.1, 0.1),
        ("duck_h",    -10,   50,  15,  15),
        ("far_deg",    10,  180,  40,  30),   # 空中偏离录像路线超过这个角度就一直朝一边转（180 = 从不，只左右换边）
        ("look",       20,  160,  50,  25),
        ("pre_a",     -45,   45,   0,  15),
        ("pre_k",       0,    1, 0.2, 0.2)]   # 地面加速时速度方向往助跑方向拉回的力度（加速本身会让路线往侧键那边弯）   # 地面加速：W+侧键，想去方向比速度方向偏这么多度（正 = 按右键）；|x|<5 不用   # 空中跟录像路线往前看多远
NAMES = [p[0] for p in PDEF]
PLO = np.array([p[1] for p in PDEF], float); PHI = np.array([p[2] for p in PDEF], float)
P_INIT = np.array([p[3] for p in PDEF], float); P_SD = np.array([p[4] for p in PDEF], float)
IX = {k: i for i, k in enumerate(NAMES)}
LOOK = 50.0     # 空中跟录像路线时往前看多远（单位）
VZ_REF = 268.0   # 起跳竖直速度（左右换边按 vz 分段的零点）


def pad_params(x):
    """旧版搜出来的参数（少后面几个）补成当前长度：补的值让打法和旧版一样（不单边转、不跟路线以外的点、不地面加速）"""
    x = np.asarray(x, float)
    old_defaults = {"far_deg": 180.0, "look": 50.0, "pre_a": 0.0, "pre_k": 0.2}
    if x.shape[-1] >= len(NAMES):
        return x
    extra = np.array([old_defaults[k] for k in NAMES[x.shape[-1]:]])
    return np.concatenate([x, np.broadcast_to(extra, x.shape[:-1] + extra.shape)], -1)


def wrap(d):
    return (d + 180.0) % 360.0 - 180.0


class ClimbJump:
    """一跳的几何。P0：录像停住点(3)，ur：助跑方向(2，单位向量)，PL：落点(3)。"""

    def __init__(self, P0, ur, PL, land_r=40.0, land_dz=8.0, WP=None, RB=None):
        # RB：录像这一跳中途点地再跳（rebhop）的落脚点；空中先瞄它，靠近时（不蹲）每帧交替按跳（落地那帧或下一帧起跳）
        rb = np.zeros((0, 4)) if RB is None else np.asarray(RB, float)
        if rb.ndim == 2 and rb.shape[1] == 3:   # 旧文件没存蹲标记：当不蹲
            rb = np.c_[rb, np.zeros(len(rb))]
        self.RB = rb.reshape(-1, 4)[:, :3]; self.RB_duck = rb.reshape(-1, 4)[:, 3] > 0   # 录像点地那帧是否蹲着
        self.P0 = np.asarray(P0, float); self.ur = np.asarray(ur, float); self.PL = np.asarray(PL, float)
        self.stamina = None   # 体力门槛（fuser2）：站地且 fuser2 大于它就不起跑，等体力恢复（12-14 用户：一步一步跳，不要连跳，注意恢复体力）
        # 录像路线：离开助跑台到落点的逐帧位置；空中找路线上最近的点，朝它前面 LOOK 单位的点拐（跟着录像的弯走）
        wp = np.zeros((0, 3)) if WP is None else np.asarray(WP, float).reshape(-1, 3)
        self.WP = np.vstack([wp, self.PL[None]])
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.WP[:, :2], axis=0), axis=1))]
        self.path_s = d
        self.perp = np.array([-self.ur[1], self.ur[0]])
        self.Yrun = float(np.degrees(np.arctan2(self.ur[1], self.ur[0])))
        self.land_r, self.land_dz = land_r, land_dz

    def on_target(self, p, on):
        dxy = np.linalg.norm(p[:, :2] - self.PL[None, :2], axis=1); dz = p[:, 2] - self.PL[2]
        # 蹲着站地的位置比站着低 18：录像落地时可能蹲着、模型可能站着（或反过来），三种高度都算
        dzm = np.minimum(np.abs(dz), np.minimum(np.abs(dz - 18), np.abs(dz + 18)))
        return on & (dxy < self.land_r) & (dzm < self.land_dz)

    def act(self, X, st, turn_prev, lp, sf, mem=None):
        """X: (n, NP) 参数（每行一组）；st: (n, STATE_DIM) 模拟器状态；turn_prev: 上一帧实际转角（度）；lp: KZ_YAW_LP。
        返回 (n, 6) 动作。"""
        n = len(st)
        p = st[:, 0:3]; v = st[:, 3:6]; on = st[:, sf["onground"]] > 0
        yaw = np.degrees(st[:, sf["yaw"]])
        Q = self.P0[None, :2] + X[:, IX["back"], None] * self.ur[None] + X[:, IX["lat"], None] * self.perp[None]
        Yr = self.Yrun + X[:, IX["yaw_off"]]
        rel = p[:, :2] - Q
        s = rel @ self.ur; e = rel @ self.perp
        vu = v[:, :2] @ self.ur; spd = np.hypot(v[:, 0], v[:, 1])
        Dj = X[:, IX["run_dist"]]
        tk = np.clip(np.round(X[:, IX["takeoff"]]), 0, 2)
        act = np.zeros((n, 6), np.float32); act[:, 3:6] = -1
        if mem is None:
            mem = {}
        if "air_t" not in mem or len(mem["air_t"]) != n:
            mem["air_t"] = np.zeros(n)
        air_t = mem["air_t"]
        if "rb" not in mem or len(mem["rb"]) != n:
            mem["rb"] = np.zeros(n, int)
        if "wp" not in mem or len(mem["wp"]) != n:
            mem["wp"] = np.zeros(n, int)
        wi = mem["wp"]
        want = np.zeros(n)

        done = self.on_target(p, on)
        past = on & ~done & (s > Dj + 4)
        dq = np.linalg.norm(rel, axis=1)
        # 在跑 = 从 Q 起跑的样子：往前走，且速度够得上"从 Q 站着起跑跑了 s 这么远"（约 50·√s 的一半，封顶 150：跑速最高 250，长助跑后段不能再要求更快）；
        # 不然（比如上一跳落地带着速度冲进来）就先走回 Q
        prs = np.abs(X[:, IX["pre_a"]]) > 5   # 这组参数用地面加速：助跑道放宽到 ±60（加速会让路线往一边弯）
        running = on & ~done & ~past & (((vu > 5) & (s > -12) & (np.abs(e) < np.where(prs, 60, 24)) & (vu > np.minimum(25 * np.sqrt(np.maximum(s, 0)), 150)))
                                        | ((dq < 8) & (spd < 25)))
        if self.stamina is not None:
            running &= ~(st[:, sf["fuser2"]] > self.stamina)
        approach = on & ~done & ~past & ~running
        air = ~on

        # 已过起跳点又落地：马上跳
        act[past, 3] = 1.0; act[past, 1] = 0
        want[past] = 0.3 * wrap(Yr[past] - yaw[past])
        # 助跑
        m = running
        if m.any():
            g = X[m, IX["pre_turn"]]; use = np.abs(g) > 0.3
            want[m] = np.where(use, g, 0.3 * wrap(Yr[m] - yaw[m]))
            act[m, 1] = 1.0
            act[m, 2] = np.where(use, -np.sign(g), 0)
            # 地面加速（prestrafe）：按 W + 侧键，W+右 的想去方向 = 视角 − 45°；让它比速度方向偏 a 度往侧键那边拐，
            # 再按离助跑线的横向偏差把速度方向拉回来
            pa = X[m, IX["pre_a"]]; ps_ = (np.abs(pa) > 5) & (spd[m] > 170); side = np.sign(pa)   # 先直跑到 170 再加侧键
            vdir = np.where(spd[m] > 60, np.degrees(np.arctan2(v[m, 1], v[m, 0])), Yr[m])
            yaw_t = vdir + X[m, IX["pre_k"]] * wrap(Yr[m] - vdir) + side * (45 - np.abs(pa))
            want[m] = np.where(ps_, wrap(yaw_t - yaw[m]), want[m])
            act[m, 2] = np.where(ps_, side, act[m, 2])
            sm_, dj = s[m], Dj[m]; t_ = tk[m]
            act[m, 3] = np.where((t_ == 0) & (sm_ >= dj), 1.0, -1.0)
            act[m, 4] = np.where((t_ == 1) & (sm_ >= dj - 4) & (sm_ < dj), 1.0, -1.0)
        # 走回助跑起点：朝 Yr，蹲着按方向键
        m = approach
        if m.any():
            dq_ = -rel[m]
            want[m] = wrap(Yr[m] - yaw[m])
            yr_ = np.radians(yaw[m])
            fwd = dq_[:, 0] * np.cos(yr_) + dq_[:, 1] * np.sin(yr_)
            rgt = dq_[:, 0] * np.sin(yr_) - dq_[:, 1] * np.cos(yr_)
            slow = spd[m] < 80   # 不蹲（松蹲那一下会被弹离地）；速度超过 80 就松键，慢慢靠过去
            act[m, 1] = np.where((np.abs(fwd) > 4) & slow, np.sign(fwd), 0)
            act[m, 2] = np.where((np.abs(rgt) > 4) & slow, np.sign(rgt), 0)
        # 空中
        m = air
        if m.any():
            hp = X[m, IX["air_half"]]; amp = X[m, IX["air_amp"]]
            k = np.floor(air_t[m] / np.maximum(hp, 1))
            sgn = np.where((k.astype(int) % 2 == 0) ^ (X[m, IX["air_phase"]] > 0), 1.0, -1.0)
            # 最近点只往前找（wi 记着上次的），目标 = 最近点往前 LOOK 单位
            seg = self.WP[None, :, :2] - p[m, None, :2]
            dist = np.linalg.norm(seg, axis=2)
            ahead = np.arange(len(self.WP))[None] >= wi[m, None]
            near_i = np.argmin(np.where(ahead, dist, 1e9), axis=1)
            wi[m] = near_i
            ti = np.searchsorted(self.path_s, self.path_s[near_i] + X[m, IX["look"]])
            tgt = self.WP[np.minimum(ti, len(self.WP) - 1)]
            if len(self.RB):   # 还没点到的中途落脚点：直接瞄它（落脚点小，跟录像路线不够准）
                ri = mem["rb"][m]; has = ri < len(self.RB)
                tgt = np.where(has[:, None], self.RB[np.minimum(ri, len(self.RB) - 1)], tgt)
            bear = np.degrees(np.arctan2(tgt[:, 1] - p[m, 1], tgt[:, 0] - p[m, 0]))
            vdir = np.degrees(np.arctan2(v[m, 1], v[m, 0]))
            err = wrap(bear - vdir)
            # 偏得多（> 25°）：一直朝目标那边侧移转（不来回换边，转速 = amp，不掉速）；基本对准了才左右换边加速
            far = np.abs(err) > X[m, IX["far_deg"]]
            sgn = np.where(far, np.sign(err), sgn)
            want[m] = sgn * amp + X[m, IX["steer"]] * np.where(far, 0, err)
            act[m, 2] = -np.sign(want[m])
            hz = p[m, 2] - self.PL[2]
            near = np.linalg.norm(p[m, :2] - self.PL[None, :2], axis=1) < 160
            act[m, 4] = np.where((v[m, 2] < 0) & (hz >= -30) & (hz < X[m, IX["duck_h"]]) & near, 1.0, -1.0)
            act[m, 3] = -1.0
            if len(self.RB):
                dxy = np.linalg.norm(p[m, None, :2] - self.RB[None, :, :2], axis=2)   # (k, nRB)
                dzr = p[m, None, 2] - self.RB[None, :, 2]
                near_rb = (dxy < 70) & (dzr > -25) & (dzr < 45)
                nr = near_rb.any(1) & (v[m, 2] < 0)
                dk = (near_rb & self.RB_duck[None]).any(1)
                # 跟录像：录像点地时蹲着才蹲（上台阶要蹲）；没蹲就不蹲（蹲着空中侧移几乎不加速、拐不过去）
                act[m, 4] = np.where(nr, np.where(dk, 1.0, -1.0), act[m, 4])
                act[m, 3] = np.where(nr & (air_t[m].astype(int) % 2 == 0), 1.0, -1.0)
        # 空中计时：离开助跑台起算，中间落地再跳（past）不重新计；在助跑台上（走回/助跑）清零
        mem["air_t"] = np.where(air | past, air_t + 1, 0.0)
        # 路线进度：在助跑台上清零
        wi = np.where(running | approach, 0, wi)
        mem["wp"] = np.minimum(wi, len(self.WP) - 1)
        if len(self.RB):   # 在落脚点附近站上过地 → 下一个；回到助跑台清零
            ri = mem["rb"]; cur = self.RB[np.minimum(ri, len(self.RB) - 1)]
            hit = on & (ri < len(self.RB)) & (np.linalg.norm(p[:, :2] - cur[:, :2], axis=1) < 60) & (np.abs(p[:, 2] - cur[:, 2]) < 30)
            mem["rb"] = np.where(running | approach, 0, ri + hit)
        # done：什么都不按（转角 0）
        want = np.clip(want, -10, 10)
        cmd = turn_prev + (want - turn_prev) / lp if 0 < lp < 1 else want
        act[:, 0] = np.clip(cmd / 10.0, -1, 1)
        act[done] = np.array([0, 0, 0, -1, -1, -1], np.float32)
        return act, done


def jump_from_demo(c, lo_pct, hi_pct, land_r=40.0, land_dz=8.0):
    """从录像窗口（%）取一跳：起点 = 窗口里最快那帧之前速度最低的帧（停住点），落点 = 窗口末尾后第一个站稳 3 帧的落地帧。
    返回 (ClimbJump, info dict)"""
    D = c.D; L = c.length; k0 = c.k0
    ds = np.asarray(c.demo_s); nD = len(ds)
    F = np.arange(k0, k0 + nD)
    og = D["og"][F].astype(bool) if D["og"].dtype == bool else (D["og"][F] > 0)
    pos = D["org"][F].astype(np.float64); vel = D["vel"][F].astype(np.float64)
    sp = np.hypot(vel[:, 0], vel[:, 1])
    j0, j1 = np.searchsorted(ds, lo_pct / 100 * L), np.searchsorted(ds, hi_pct / 100 * L)
    # 窗口开头常落在上一跳的空中：跳过空中段，从第一帧站地算（不然最快帧 = 上一跳的飞行速度，停住点认成空中那点、跑向全错）
    if not og[j0]:
        while j0 < j1 - 10 and not og[j0]:
            j0 += 1
        j0 = min(j0 + 6, j1 - 10)   # 落地头几帧还带着上一跳的速度（298→117），跳过，免得被当成最快帧
    jt = j0 + int(np.argmax(sp[j0:j1]))
    js = j0 + int(np.argmin(sp[j0:jt] + np.arange(jt - j0)[::-1] * 1e-3)) if jt > j0 else j0
    jl = j1
    while jl < nD - 3 and not og[jl:jl + 3].all():
        jl += 1
    # 中途在斜坡上点一下再跳（rebhop）的不算落点：往后找 3 秒内第一段连续站地 ≥ 8 帧的；找不到（落地接连跳）才用上面那个
    k = j1; stable = -1
    while k < min(nD - 8, j1 + 300):
        if og[k:k + 8].all():
            stable = k; break
        k += 1
    if stable >= 0 and stable > jl:
        tz = pos[jl:stable, 2]
        if pos[stable, 2] > pos[jl, 2] + 6 or not og[jl:stable].all():
            jl = stable
    P0, PL = pos[js], pos[jl]
    jr = min(js + 40, jl)
    ur = pos[jr, :2] - P0[:2]
    if np.linalg.norm(ur) < 5:
        ur = PL[:2] - P0[:2]
    ur = ur / (np.linalg.norm(ur) + 1e-9)
    # 录像在助跑方向上从停住点跑了多远起跳（第一帧离地）
    jo = js
    while jo < jl and og[jo]:
        jo += 1
    run = float((pos[jo, :2] - P0[:2]) @ ur)
    # 照录像读初始打法：起跳方式、空中换边节奏 / 先往哪边、转得多快、落地前多高开始蹲
    J = (D["btn"][F] & 2) > 0; U = (D["btn"][F] & 4) > 0; sm = np.sign(D["sm"][F]); yaw = D["yaw"][F].astype(np.float64)
    if J[max(0, jo - 3):jo + 1].any() or vel[jo, 2] > 200:
        tk = 0
    elif U[max(0, jo - 5):jo + 1].any():
        tk = 1
    else:
        tk = 2
    air = np.flatnonzero(~og[jo:jl]) + jo
    s_air = sm[air]; s_air = s_air[s_air != 0]
    if len(s_air):
        runs_ = np.diff(np.flatnonzero(np.r_[True, np.diff(s_air) != 0, True]))
        half = float(np.clip(np.mean(runs_), 5, 40)); phase = 0.7 if s_air[0] > 0 else -0.7
    else:
        half, phase = 15.0, 0.0
    dy = np.abs(((np.diff(yaw[air]) + 180) % 360) - 180) if len(air) > 1 else np.array([2.0])
    amp = float(np.clip(np.mean(dy), 0.5, 4.5))
    dk = air[U[air] & (vel[air, 2] < 0)]
    duck_h = float(np.clip(pos[dk[0], 2] - PL[2] + 2, -10, 50)) if len(dk) else -10.0
    # 录像路线：离开助跑台起到落点，每 2 帧一个点
    WP = pos[jo:jl:2]
    # 中途点地：离地后、落点前站地的帧，每段取第一帧（录像蹲着点地时位置低 18，统一换成站姿高度）
    tch = np.flatnonzero(og[jo:jl]) + jo
    RB = np.array([np.r_[pos[t] + np.array([0, 0, 18.0 * float(U[t])]), float(U[max(t - 3, 0):t + 1].any())]
                   for t in tch if t == tch[0] or not og[t - 1]]).reshape(-1, 4)
    RB = RB[np.linalg.norm(RB[:, :2] - pos[jl, None, :2], axis=1) > land_r]   # 落点那块地上的点不算（不然落地又被弹起来）
    smr = sm[js:jo]; smr = smr[smr != 0]
    pre_a = float(30 * np.sign(np.mean(smr))) if len(smr) > 10 else 0.0
    init = np.array([0, 0, 0, np.clip(run, 0, 260), 0, tk, amp, half, phase, 0.03, duck_h, 40, 50, pre_a, 0.2], float)
    info = dict(js=js + k0, jl=jl + k0, p_s=ds[js] / L * 100, p_l=ds[jl] / L * 100, run=run, demo_time=(jl - js) / 100,
                init=init, takeoff=tk, WP=WP, RB=RB)
    return ClimbJump(P0, ur, PL, land_r, land_dz, WP, RB), info


class DemoJump:
    """照录像按键跳的老师（12-15，cd_666 10.44% 这跳：走下台边、空中点一下方块再跳，ClimbJump 套路学不来）。
    站地时先走到录像停住点 P0、朝录像视角站定（体力恢复），然后从录像第 f0 帧起逐帧照录像按键：
    前后/左右键、跳、蹲照录像；视角按录像绝对朝向追（转角限 10°/帧），落到 PL 算成功。
    act/on_target 接口同 ClimbJump（X 参数不用）。"""

    def __init__(self, D, f0, f1, P0, PL, land_r=40.0, land_dz=8.0, tol=2.0, stamina=50.0, via=None):
        self.via = np.zeros((0, 2)) if via is None else np.asarray(via, float).reshape(-1, 2)   # 走向 P0 前先经过的绕行点（绕墙）
        self.f0, self.f1 = int(f0), int(f1)
        sl = slice(self.f0, self.f1 + 1)
        self.Dyaw = np.asarray(D["yaw"][sl], float); self.Dfm = np.sign(np.asarray(D["fm"][sl], float))
        self.Dsm = np.sign(np.asarray(D["sm"][sl], float)); btn = np.asarray(D["btn"][sl]).astype(int)
        self.Djump = (btn & 2) > 0; self.Dduck = (btn & 4) > 0
        # 12-16：录像开头跳键还按着（上一跳按下没松，比如爬上箱子后），模拟里从站定开始是新按下 → 会多跳一次：开头这段按着的跳键不按
        _h = int(np.argmin(self.Djump)) if not self.Djump.all() else len(self.Djump)
        self.Djump[:_h] = False
        self.Dpos = np.asarray(D["org"][sl], float); og = np.asarray(D["og"][sl]) > 0
        self.k_off = int(np.flatnonzero(~og)[0]) if (~og).any() else len(og)   # 录像离开助跑台那帧
        # 中途站定点（录像站地且几乎不动的连续帧）：到这里先走准位置、等体力恢复到录像那时，再接着照录像（12-15 53.42 竖井连跳）
        vel = np.asarray(D["vel"][sl], float); still = og & (np.hypot(vel[:, 0], vel[:, 1]) < 3)
        self.Dfu = np.asarray(D["fuser2"][sl], float)
        self.run_end = np.full(len(og), -1)
        i = 0
        while i < len(og):
            if still[i] and i > 0:
                j = i
                while j + 1 < len(og) and still[j + 1]:
                    j += 1
                if j - i >= 3:
                    self.run_end[i:j + 1] = j
                i = j + 1
            else:
                i += 1
        # 录像起步时带着落地减速（fuser2），模拟里体力满时助跑更快：站地这段按位置（不按时间）对齐录像按键
        self.P0 = np.asarray(P0, float); self.PL = np.asarray(PL, float); self.Y0 = float(self.Dyaw[0])
        self.land_r, self.land_dz, self.tol = land_r, land_dz, tol
        self.stamina = stamina
        self.ur = np.array([np.cos(np.radians(self.Y0)), np.sin(np.radians(self.Y0))])

    def on_target(self, p, on):
        dxy = np.linalg.norm(p[:, :2] - self.PL[None, :2], axis=1); dz = p[:, 2] - self.PL[2]
        dzm = np.minimum(np.abs(dz), np.minimum(np.abs(dz - 18), np.abs(dz + 18)))
        return on & (dxy < self.land_r) & (dzm < self.land_dz)

    def act(self, X, st, turn_prev, lp, sf, mem=None):
        n = len(st)
        p = st[:, 0:3]; v = st[:, 3:6]; on = st[:, sf["onground"]] > 0
        yaw = np.degrees(st[:, sf["yaw"]]); spd = np.hypot(v[:, 0], v[:, 1])
        if mem is None:
            mem = {}
        if "k" not in mem or len(mem["k"]) != n:
            mem["k"] = np.full(n, -1)
        k = mem["k"]
        act = np.zeros((n, 6), np.float32); act[:, 3:6] = -1
        want = np.zeros(n)
        done = self.on_target(p, on) & (k >= 0)
        # 还没开始照录像：走到 P0 站定
        pre = k < 0
        if "vi" not in mem or len(mem["vi"]) != n:   # 绕行点：离 P0 比离第一个绕行点还近的就不绕
            mem["vi"] = np.where(np.linalg.norm(p[:, :2] - self.P0[None, :2], axis=1) <
                                 (np.linalg.norm(p[:, :2] - self.via[0][None], axis=1) if len(self.via) else 0), len(self.via), 0)
        vi = mem["vi"]
        tgt0 = np.where((vi < len(self.via))[:, None], self.via[np.minimum(vi, max(len(self.via) - 1, 0))] if len(self.via) else self.P0[None, :2], self.P0[None, :2])
        rel = tgt0 - p[:, :2]; dq = np.linalg.norm(rel, axis=1)
        reach = (vi < len(self.via)) & (dq < 12)
        mem["vi"] = vi + reach
        dq = np.where(vi < len(self.via), dq + 100, dq)   # 还在绕行：当作离 P0 很远（不准备起跳、全速走）
        ready = pre & on & (dq < self.tol) & (spd < 5) & (np.abs(wrap(self.Y0 - yaw)) < 1.5) \
            & (st[:, sf["fuser2"]] <= self.stamina)
        m = pre & ~ready
        if m.any():
            want[m] = wrap(self.Y0 - yaw[m])
            yr_ = np.radians(yaw[m])
            # 速度控制：想要的速度 = 朝 P0、大小随距离减小；按键方向 = (想要 − 当前) 投到视角前/右（冲太快时反向按键刹车）
            vd = rel[m] / np.maximum(dq[m], 1e-6)[:, None] * np.minimum(220, 3.0 * dq[m])[:, None]
            dv = vd - v[m, :2]
            fwd = dv[:, 0] * np.cos(yr_) + dv[:, 1] * np.sin(yr_)
            rgt = dv[:, 0] * np.sin(yr_) - dv[:, 1] * np.cos(yr_)
            fr = rel[m, 0] * np.cos(yr_) + rel[m, 1] * np.sin(yr_)
            rr = rel[m, 0] * np.sin(yr_) - rel[m, 1] * np.cos(yr_)
            near = dq[m] < 12   # 近了：慢下来才点一下键（摩擦会停住），对准到 tol 以内
            tap = spd[m] < 15
            act[m, 1] = np.where(near, np.where((np.abs(fr) > 0.7) & tap, np.sign(fr), 0), np.where(np.abs(fwd) > 12, np.sign(fwd), 0))
            act[m, 2] = np.where(near, np.where((np.abs(rr) > 0.7) & tap, np.sign(rr), 0), np.where(np.abs(rgt) > 12, np.sign(rgt), 0))
        k = np.where(ready, 0, k)
        r = k >= 0
        kk = np.minimum(np.maximum(k, 0), len(self.run_end) - 1)
        sm_ = r & (self.run_end[kk] >= 0)
        go = np.zeros(0, bool)
        if sm_.any():   # 中途站定点：走准、等体力，然后跳到这段站定的末尾接着照录像
            e = self.run_end[kk[sm_]]
            off_ = np.array([float(v) for v in os.environ.get("KZ_DJ_CPOFF", "0,0").split(",")])
            tgt = self.Dpos[kk[sm_], :2] + (e[:, None] > 20) * off_[None]; rel2 = tgt - p[sm_, :2]; dq2 = np.linalg.norm(rel2, axis=1)
            Ye = self.Dyaw[e]; yr2 = np.radians(yaw[sm_])
            want[sm_] = wrap(Ye - yaw[sm_])
            # 细走位：想要的速度 = 朝录像点、4×距离（封顶 60），按键 = (想要 − 当前) 的前/右分量（一下按键 +12.5、摩擦 −4/帧）
            vd2 = rel2 / np.maximum(dq2, 1e-6)[:, None] * np.where(dq2 > 0.25, np.minimum(60, 6 * dq2 + 2), 0)[:, None]
            dv2 = vd2 - v[sm_, :2]
            fr = dv2[:, 0] * np.cos(yr2) + dv2[:, 1] * np.sin(yr2)
            rr = dv2[:, 0] * np.sin(yr2) - dv2[:, 1] * np.cos(yr2)
            # 1.5 单位以内：停稳了才轻点一帧（一下大约挪 0.26），直到 0.5 以内
            pf = rel2[:, 0] * np.cos(yr2) + rel2[:, 1] * np.sin(yr2)
            pr = rel2[:, 0] * np.sin(yr2) - rel2[:, 1] * np.cos(yr2)
            fine = dq2 < 1.5; still_ = spd[sm_] < 1
            act[sm_, 1] = np.where(fine, np.where(still_ & (np.abs(pf) > 0.2), np.sign(pf), 0), np.where(np.abs(fr) > 3, np.sign(fr), 0))
            act[sm_, 2] = np.where(fine, np.where(still_ & (np.abs(pr) > 0.2), np.sign(pr), 0), np.where(np.abs(rr) > 3, np.sign(rr), 0))
            act[sm_, 4] = np.where(self.Dduck[e] | (os.environ.get("KZ_DJ_CPDUCK", "0") == "1"), 1.0, -1.0)
            go = on[sm_] & (dq2 < float(os.environ.get("KZ_DJ_CPTOL", "0.5"))) & (spd[sm_] < 1) & (np.abs(wrap(Ye - yaw[sm_])) < 1.5) & (st[sm_, sf["fuser2"]] <= np.minimum(self.Dfu[e] + 10, float(os.environ.get("KZ_DJ_CPFU", "0"))))
            k[sm_] = np.where(go, e + 1, k[sm_] - 1)   # 下面统一 +1：没走准就原地等
        g = r & ~sm_ & on & (k < self.k_off)
        if g.any():   # 地面：在 [k, k+40] 里找离当前位置最近的录像帧
            idx = np.minimum(k[g, None] + np.arange(41)[None], self.k_off - 1)
            dd = np.linalg.norm(self.Dpos[idx, :2] - p[g, None, :2], axis=2)
            k[g] = idx[np.arange(g.sum()), np.argmin(dd, axis=1)]
        lift = r & ~on & (k < self.k_off) & (mem.get("on_prev", on) if len(mem.get("on_prev", on)) == n else on)
        k = np.where(lift, self.k_off, k)   # 刚离开助跑台：对齐录像离台那帧
        mem["on_prev"] = on
        rp = r & ~sm_
        rp_go = sm_.copy(); rp_go[sm_] = go   # 刚走准的这一帧也照录像按（k 已经是站定末尾+1）
        rp |= rp_go
        if rp.any():
            j = np.minimum(np.maximum(k[rp], 0), len(self.Dyaw) - 1)
            want[rp] = wrap(self.Dyaw[j] - yaw[rp])
            act[rp, 1] = self.Dfm[j]; act[rp, 2] = self.Dsm[j]
            act[rp, 3] = np.where(self.Djump[j], 1.0, -1.0); act[rp, 4] = np.where(self.Dduck[j], 1.0, -1.0)
        # 没跳上去（站在比录像这一帧低 10 以上的地方）/ 录像放完了还没到落点：从头再来（回 P0 重跳）
        kc = np.minimum(np.maximum(k, 0), len(self.Dpos) - 1)
        at_cp = self.run_end[kc] >= 0   # 只在录像站定点上判断（跳的途中录像高度和模拟差几帧，不能比）
        fail = r & on & ((at_cp & (p[:, 2] < self.Dpos[kc, 2] - 10)) | (k >= len(self.Dpos) - 1)) & ~done
        k = np.where(fail, -2, k)
        if len(self.via):
            mem["vi"] = np.where(fail, len(self.via), mem["vi"])
        mem["k"] = np.where(r, k + 1, k)
        want = np.clip(want, -10, 10)
        cmd = turn_prev + (want - turn_prev) / lp if 0 < lp < 1 else want
        act[:, 0] = np.clip(cmd / 10.0, -1, 1)
        act[done] = np.array([0, 0, 0, -1, -1, -1], np.float32)
        return act, done
