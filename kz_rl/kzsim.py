"""C++ 模拟器的 ctypes 封装，以及给 Stable-Baselines3 用的批量 VecEnv。"""
import ctypes
import os
from dataclasses import dataclass, astuple

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv

_HERE = os.path.dirname(os.path.abspath(__file__))
_DLL_PATH = os.environ.get("KZSIM_DLL") or os.path.join(_HERE, "sim", "kzsim.dll" if os.name == "nt" else "libkzsim.so")  # Linux 云机：build.sh  # KZSIM_DLL：临时用别的编译版本

_f32p = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
_u8p = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")


def _load():
    if not os.path.exists(_DLL_PATH):
        raise FileNotFoundError(f"找不到 {_DLL_PATH}，请先运行 build.ps1 编译模拟器")
    lib = ctypes.CDLL(_DLL_PATH)
    lib.sim_create.restype = ctypes.c_void_p
    lib.sim_create.argtypes = [ctypes.c_int, _f32p, ctypes.c_uint]
    lib.sim_destroy.argtypes = [ctypes.c_void_p]
    lib.sim_reset_all.argtypes = [ctypes.c_void_p, _f32p]
    lib.sim_step.argtypes = [ctypes.c_void_p, _f32p, _f32p, _f32p, _u8p, _f32p, _f32p]
    lib.sim_get_state.argtypes = [ctypes.c_void_p, ctypes.c_int, _f32p]
    lib.sim_set_state.argtypes = [ctypes.c_void_p, ctypes.c_int, _f32p]
    _i32p = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    lib.sim_load_map.argtypes = [ctypes.c_void_p, _f32p, ctypes.c_int, _i32p, ctypes.c_int,
                                 _f32p, ctypes.c_int, _f32p, ctypes.c_int, _f32p, ctypes.c_float]
    lib.sim_cmd.argtypes = [ctypes.c_void_p, ctypes.c_int, _f32p]
    _ip, _fp = ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_float)
    if hasattr(lib, "sim_set_portals"):
        lib.sim_set_portals.argtypes = [ctypes.c_void_p, _ip, ctypes.c_int]
    if hasattr(lib, "sim_set_residual"):
        lib.sim_set_residual.argtypes = [ctypes.c_void_p, _fp, ctypes.c_int]
    if hasattr(lib, "sim_set_residual_frames"):
        lib.sim_set_residual_frames.argtypes = [ctypes.c_void_p, _fp, ctypes.c_int, _ip, ctypes.c_int, _ip, ctypes.c_int]
    if hasattr(lib, "sim_copy_players"):
        lib.sim_copy_players.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    lib.sim_trace.argtypes = [ctypes.c_void_p, ctypes.c_int, _f32p, _f32p, _f32p]
    lib.sim_teleported.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.sim_teleported.restype = ctypes.c_int
    lib.sim_door_count.argtypes = [ctypes.c_void_p]
    lib.sim_door_count.restype = ctypes.c_int
    lib.sim_door_pos.argtypes = [ctypes.c_void_p, ctypes.c_int, _f32p]
    lib.sim_break_count.argtypes = [ctypes.c_void_p]
    lib.sim_break_count.restype = ctypes.c_int
    lib.sim_break_hp.argtypes = [ctypes.c_void_p, ctypes.c_int, _f32p]
    lib.sim_door_pos_all.argtypes = [ctypes.c_void_p, ctypes.c_int, _f32p]
    lib.sim_aim_all.argtypes = [ctypes.c_void_p, ctypes.c_float, _f32p]
    lib.sim_set_route.argtypes = [ctypes.c_void_p, _f32p, ctypes.c_int, _f32p, ctypes.c_int]
    lib.sim_reset_doors.argtypes = [ctypes.c_void_p, ctypes.c_int]
    if hasattr(lib, "sim_door_state"):
        lib.sim_door_state.argtypes = [ctypes.c_void_p, ctypes.c_int, _f32p]
    if hasattr(lib, "sim_get_rin"):
        lib.sim_get_rin.argtypes = [ctypes.c_void_p, ctypes.c_int, _f32p]
        lib.sim_set_cyaw.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float]
    if hasattr(lib, "sim_set_ladders"):  # 梯子（func_ladder）；旧版 DLL 没有
        lib.sim_set_ladders.argtypes = [ctypes.c_void_p, _f32p, ctypes.c_int]
        if hasattr(lib, "sim_set_ladder_pitches"):
            lib.sim_set_ladder_pitches.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        if hasattr(lib, "sim_set_ladder_pitch"):
            lib.sim_set_ladder_pitch.argtypes = [ctypes.c_float]
        lib.sim_ladder_count.argtypes = [ctypes.c_void_p]
        lib.sim_ladder_count.restype = ctypes.c_int
        lib.sim_set_pitch.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float]
        lib.sim_on_ladder.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.sim_on_ladder.restype = ctypes.c_int
    lib.sim_map_reset_one.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, _f32p]
    lib.sim_map_reset_all.argtypes = [ctypes.c_void_p, _f32p]
    lib.sim_map_step.argtypes = [ctypes.c_void_p, _f32p, _f32p, _f32p, _u8p, _f32p, _f32p]
    lib.sim_map_observe.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, _f32p]
    lib.sim_map_progress.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.sim_map_progress.restype = ctypes.c_float
    lib.sim_pos_all.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
    lib.sim_map_progress_all.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
    lib.sim_map_progress_all.restype = None
    if hasattr(lib, "sim_set_segment"):  # 旧版 DLL 没有这个函数
        lib.sim_set_segment.argtypes = [ctypes.c_void_p, _f32p, ctypes.c_void_p, ctypes.c_int]
    if hasattr(lib, "sim_set_offroute"):
        lib.sim_set_offroute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float, _f32p, ctypes.c_int]
    return lib


_lib = _load()
OBS_DIM = _lib.sim_obs_dim()
MAP_OBS_DIM = _lib.sim_map_obs_dim()
END_REASONS = {1: "超时", 2: "掉坑", 3: "卡住", 4: "到终点", 5: "过关"}
STATE_DIM = _lib.sim_state_dim()
STATE_FIELDS = ["x", "y", "z", "vx", "vy", "vz", "yaw", "onground", "oldjump", "fuser2", "frame", "keys",
                "usehull", "ducking", "induck", "ducktime", "oldduck", "view_ofs"]
ACT_DIM = 6  # 转角 前后 左右 跳 蹲 开枪


# 真实 CS（exe 模式，灵敏度 3）采集到的扰动。视角按鼠标格子 3×0.022=0.066° 取整；跳键状态变化 1.6% 晚一帧。见 analyze_applied.py
# 指令时长 12-15 重新标定（游戏自己定帧时长，直播中 67499 帧 applied_exe*.csv）：10 ms 98.79% / 11 ms 1.19% / 12–18 ms 0.008% /
# 22–36 ms 0.009% / 9 ms 没有。训练取：9 ms 0.5%（留一点余量）、11 ms 1.2%、12–40 ms 长尾 0.2%（约实测 10 倍：直播卡的那几局
# ≥12 ms 能到 0.5%，按坏情况练）。以前是 9 ms 4.7% / 11–20 ms 平均 1.3%
REAL_NOISE = {"msec_short_prob": 0.005, "msec_long_prob": 0.012, "yaw_quant_deg": 0.066, "jump_delay_prob": 0.016, "msec_tail_prob": 0.002}


# 各地图 bhop 方块的起跳宽限（秒），没列的地图为 0（老地图方块慢，一直按一踩就动来模拟）
# 有的地方必须原地等：kzbr_underground 59.5% 的柱子上要等踩沉的方块升回来（约 2 秒，高手等了 5 秒）
STALL_FRAMES = {"kzbr_underground": 300, "vLy_nantu_d": 300, "cd_666": 300}
SLOWDOWN = {}  # 哪些图关掉跳后减速（录像验证过再加）
DOOR_DELAY = {"cd_666": 0.05, "j2s_4tunnels": 0.1, "kzbr_underground": 0.05, "mojito_xiaoheifenbhop": 1e6, "vLy_nantu_d": 1e6}  # MPBHOP：方块不下沉
DOOR_CARRY = {"dyd_bhop": 1.0}  # dyd 74–76% 的柱子是升降台：录像站在上面降下去、再被它托上来（12-12）  # 哪些图打开"站在方块上跟着走"（先用环境变量 KZ_DOOR_CARRY=1 验证）  # 录像里方块被踩后约 5–7 帧才开始下沉，取偏严的 0.05


# 梯子（func_ladder）物理只对这些地图打开。kz_megabhop 也有 2 个 func_ladder，但它的模型是在没有梯子的物理下训练的，
# 先保持不变。环境变量 KZ_LADDERS=1 / 0 可以强制打开 / 关闭（所有地图）
LADDER_MAPS = {"vLy_nantu2_d", "hfr_unshape", "j2s_4floors", "kzray_rocky-bhop", "vLy_nantu_d", "cd_666", "j2s_4tunnels"}
# 梯子上玩家俯仰为 0（训练一直平视）时用的俯仰（度，向下为正；-45 = 抬头 45°，爬得最快，同高手）。
# j2s_4tunnels 40.6% 的梯子平视爬太慢上不去（12-13）。环境变量 KZ_LADDER_PITCH 可覆盖。游戏里插件用俯视头给俯仰，爬梯子时同样是抬头
LADDER_PITCH = {"j2s_4tunnels": -45.0}
# 每个梯子单独的俯仰（度，顺序同 MapData.ladders），比上面的统一值优先。j2s_4tunnels：录像按键逐个梯子试 0…-60°（ladscan.py），
# 取能过且最接近录像俯仰中位数的；都过不了的取录像中位数（游戏里俯视头学的就是录像俯仰）。统一 -45° 时起点梯子卡在 z 116（12-13）
LADDER_PITCH_EACH = {"kzray_rocky-bhop": [-57], "j2s_4tunnels": [-60, -30, -45, -19, -55, -60, -60, -25, -22, -80, -80, -30, -1, -30, -25, -30, 60],
                     # cd_666（12-13）：ladscan 0 号 42.2%、5 号 75.9% 平视上不去（搜索在 40–45%、75–80% 重起 150 次的原因）；3 号录像没碰取 0，4 号都偏取录像中位
                     "cd_666": [-30, -60, -80, 0, -50, -50, 60]}


def ladder_pitches(n, name=None):
    v = LADDER_PITCH_EACH.get(name or os.environ.get("KZ_MAP", "") or "")
    if os.environ.get("KZ_LADDER_PITCH", "") or v is None or len(v) != n:
        return None
    return v


def ladder_pitch_deg(name=None):
    env = os.environ.get("KZ_LADDER_PITCH", "")
    if env:
        return float(env)
    return LADDER_PITCH.get(name or os.environ.get("KZ_MAP", "") or "", 0.0)


def ladder_pitch_rad(name=None):
    return ladder_pitch_deg(name) * 3.14159265358979 / 180.0


def ladders_enabled(map_path):
    env = os.environ.get("KZ_LADDERS", "")
    if env:
        return env not in ("0",)
    name = os.path.splitext(os.path.basename(str(map_path)))[0]
    return name in LADDER_MAPS


# 传送门（录像走过的换关传送，不算掉坑）：(路线点数, n×4 int 数组)。mapenv.Course 建路线时登记，set_route 自动带上
PORTALS = None
# 录像残差（KZ_RESIDUAL=1）：(路线点数, n×6 录像动作表)，mapenv.Course 登记；模拟器把 AI 动作加在表上
RESIDUAL = None


AIRACCEL = {"vLy_nantu2_d": 100.0}   # 12-18：100aa 的图


@dataclass
class Params:
    """顺序必须和 kzsim.cpp 里的 struct Params 一致。"""
    gravity: float = 800.0
    accelerate: float = 5.0
    airaccelerate: float = 10.0  # KZ 服务器标准值（录像里读到的）
    friction: float = 4.0
    stopspeed: float = 75.0
    maxspeed: float = 250.0
    fps: float = 100.0
    bhop_cap: float = 1.0
    episode_frames: float = 400.0
    max_yaw_deg: float = 10.0
    key_speed: float = 400.0
    rand_start_yaw_deg: float = 0.0
    auto_reset: float = 1.0
    rand_start_frac: float = 0.0
    jump_lock_frac: float = 0.0
    edgefriction: float = 2.0
    stepsize: float = 18.0
    bounce: float = 1.0
    # 真实游戏扰动（kzai 插件在真实 CS 里采集；默认关）。设置环境变量 KZ_REAL_NOISE=1 时，没显式给值的都用真实数据
    msec_short_prob: float = -1.0
    msec_long_prob: float = -1.0
    yaw_quant_deg: float = -1.0
    jump_delay_prob: float = -1.0
    # 手的物理限制：每帧转角相对上一帧最多改变多少度（度/帧²），0 = 不限制。
    # 没显式给值时用环境变量 KZ_YAW_JERK（训练、评估、导出都要用同一个值，和插件里一致）
    yaw_jerk: float = -1.0
    # 手的惯性：实际转速每帧只向想要的转速靠近这个比例（0 = 不用）；没显式给值时用环境变量 KZ_YAW_LP
    yaw_lp: float = -1.0
    # bhop 方块被踩后停多少秒再下沉；没显式给值时用环境变量 KZ_DOOR_DELAY，再没有就按地图（DOOR_DELAY）
    door_delay: float = -1.0
    # 开枪打可打碎物体（func_breakable）：USP 一枪 34 血，按下沿开枪，间隔 0.15 秒，沿视角水平方向
    shot_damage: float = 34.0
    shot_range: float = 2048.0
    shot_cooldown: float = 0.15
    shot_penalty: float = 0.0
    shot_cone: float = 90.0  # 开枪自动瞄：视角左右各多少度内算瞄得到。60 时边扫边跳常常正好没对准（underground 23.9% 的玻璃）；以后 exe 会自己转过去瞄
    stall_frames: float = -1.0  # 多少帧没进展算卡住；没给值时按地图（STALL_FRAMES，默认 150）
    land_center: float = 0.0    # 落到会沉的方块上，离中心越近加分越多（正中 +这么多）
    mouse_sens: float = 0.0     # 真实输入模式（exe 用）：鼠标灵敏度；0 = 关
    mouse_myaw: float = 0.022
    real_shot: float = 0.0      # 1 = 开枪要真的瞄得到（exe 转过去瞄），打中那帧松开移动键
    door_carry: float = -1.0    # 1 = 站在移动方块上的玩家跟着走（同游戏）；没给值时按地图（DOOR_CARRY）或环境变量 KZ_DOOR_CARRY
    slowdown: float = -1.0      # 跳后减速（fuser2）：1 开 0 关；没给值时按地图（SLOWDOWN，默认 1）或环境变量 KZ_SLOWDOWN
    door_nosink: float = -1.0   # 12-15：这个比例的环境里 bhop 方块不沉（MpBhop 规则），其余按 door_delay/door_carry；没给值时用 KZ_DOOR_NOSINK，默认 0
    msec_long_span: float = -1.0  # 12-15：长帧 = 11 + [0, span) 毫秒；没给值时用 KZ_MSEC_LONG_SPAN，再没有：KZ_REAL_NOISE=1 时 1（只有 11 ms），否则 10
    msec_tail_prob: float = -1.0  # 12-15：卡顿长尾（12–40 毫秒）的概率；属于 REAL_NOISE（KZ_REAL_NOISE=1 时 0.002），否则 0

    def __post_init__(self):
        if self.airaccelerate == 10.0:   # 12-18：按图的 sv_airaccelerate（vLy_nantu2_d 是 100aa）；KZ_AIRACCEL 环境变量优先
            env = os.environ.get("KZ_AIRACCEL", "")
            self.airaccelerate = float(env) if env else AIRACCEL.get(os.environ.get("KZ_MAP", "bkz_goldbhop") or "bkz_goldbhop", 10.0)
        if self.stall_frames < 0:
            self.stall_frames = float(STALL_FRAMES.get(os.environ.get("KZ_MAP", "bkz_goldbhop") or "bkz_goldbhop", 150))
        if self.door_delay < 0:
            env = os.environ.get("KZ_DOOR_DELAY", "")
            self.door_delay = float(env) if env else DOOR_DELAY.get(os.environ.get("KZ_MAP", "bkz_goldbhop") or "bkz_goldbhop", 0.0)
        if self.door_carry < 0:
            env = os.environ.get("KZ_DOOR_CARRY", "")
            self.door_carry = float(env) if env else DOOR_CARRY.get(os.environ.get("KZ_MAP", "bkz_goldbhop") or "bkz_goldbhop", 0.0)
        if self.door_nosink < 0:
            self.door_nosink = float(os.environ.get("KZ_DOOR_NOSINK", "0") or 0)
        if self.slowdown < 0:
            env = os.environ.get("KZ_SLOWDOWN", "")
            self.slowdown = float(env) if env else SLOWDOWN.get(os.environ.get("KZ_MAP", "bkz_goldbhop") or "bkz_goldbhop", 1.0)
        if self.yaw_lp < 0:
            self.yaw_lp = float(os.environ.get("KZ_YAW_LP", "0") or 0)
        real = os.environ.get("KZ_REAL_NOISE", "0") not in ("", "0")
        for name, v in REAL_NOISE.items():
            if getattr(self, name) < 0:
                ov = os.environ.get("KZ_NOISE_" + name.upper(), "")   # 单项覆盖，如 KZ_NOISE_MSEC_LONG_PROB=0.001（本机录像实测）
                setattr(self, name, float(ov) if (real and ov) else (v if real else 0.0))
        if self.yaw_jerk < 0:
            self.yaw_jerk = float(os.environ.get("KZ_YAW_JERK", "0") or 0)
        if self.msec_long_span < 0:
            env = os.environ.get("KZ_MSEC_LONG_SPAN", "")
            self.msec_long_span = float(env) if env else (1.0 if real else 10.0)

    def array(self):
        a = np.array(astuple(self), dtype=np.float32)
        n = _lib.sim_n_params()
        # 老版模拟器少末尾几个参数：末尾参数是默认值才能去掉（从后往前：msec_tail_prob 0，msec_long_span 10，door_nosink 0，slowdown 1）
        for dv in (0.0, 10.0, 0.0, 1.0):
            if len(a) > n and a[-1] == dv:
                a = a[:-1]
        assert len(a) == n, f"模拟器参数个数 {n} 和 Params {len(a)} 对不上（用了新参数但 dll 是旧版：重新编译）"
        return a


START_DIM = 44   # 开局行：12 列玩家状态 + 8 扇门 ×（槽号 位移 状态 计时）


def pad_starts(starts, force=False):
    """旧的 12 列开局行补成 28 列（门槽号 -1 = 没有）。CPU 的 kzsim.dll 是旧版（没有 sim_door_state，开局行 12 列）时不补，
    除非 force（显卡模拟 kzsim_gpu.cu 每次现编译，总是 28 列）"""
    S = np.asarray(starts, np.float32)
    if not force and not hasattr(_lib, "sim_door_state"):
        return S[:, :12] if S.ndim == 2 and S.shape[1] > 12 else S
    if S.ndim == 2 and S.shape[1] < START_DIM:
        P = np.full((len(S), START_DIM), -1.0, np.float32); P[:, :S.shape[1]] = S
        return P
    return S


class Sim:
    """N 个并行环境，一次 step 推进全部。"""

    def __init__(self, n, params=None, seed=0):
        self.n = n
        self.params = params or Params()
        self._p = self.params.array()
        self.h = _lib.sim_create(n, self._p, seed)
        self.obs = np.zeros((n, OBS_DIM), np.float32)
        self.rew = np.zeros(n, np.float32)
        self.done = np.zeros(n, np.uint8)
        self.term_obs = np.zeros((n, OBS_DIM), np.float32)
        self.ep_x = np.zeros(n, np.float32)
        self._state = np.zeros(STATE_DIM, np.float32)

    def reset(self):
        _lib.sim_reset_all(self.h, self.obs)
        return self.obs

    def step(self, actions):
        act = np.ascontiguousarray(actions, dtype=np.float32).reshape(self.n, ACT_DIM)
        _lib.sim_step(self.h, act, self.obs, self.rew, self.done, self.term_obs, self.ep_x)
        return self.obs, self.rew, self.done

    def state(self, i=0):
        _lib.sim_get_state(self.h, i, self._state)
        return dict(zip(STATE_FIELDS, self._state.tolist()))

    def states(self):
        """所有环境的状态，(n, STATE_DIM) 数组，列顺序同 STATE_FIELDS（比逐个 state() 快）。"""
        out = np.empty((self.n, STATE_DIM), np.float32)
        for i in range(self.n):
            _lib.sim_get_state(self.h, i, self._state)
            out[i] = self._state
        return out

    def set_state(self, i=0, **kw):
        cur = self.state(i)
        cur.update(kw)
        _lib.sim_set_state(self.h, i, np.array([cur[k] for k in STATE_FIELDS], np.float32))

    def load_map(self, md):
        """加载 mapdata.MapData（BSP 碰撞数据）。之后所有环境都在这张图上。"""
        self._map = md  # 保持数组存活
        _E = np.asarray(md.ents, np.float32).reshape(-1, 22)   # 门中心（按槽号）：door_rows 挑离玩家近的门
        self._door_ctr = ((_E[:, 5:7] + _E[:, 8:10]) / 2)[_E[:, 0] == 1]
        _lib.sim_load_map(self.h, md.planes, len(md.planes), md.clip, len(md.clip), md.ents, len(md.ents),
                          md.tele if len(md.tele) else np.zeros((1, 14), np.float32), len(md.tele),
                          md.start, float(md.start_yaw))
        if hasattr(_lib, "sim_set_ladder_pitch"):
            _lib.sim_set_ladder_pitch(ctypes.c_float(ladder_pitch_deg(os.path.splitext(os.path.basename(str(md.name)))[0])))
        lad = getattr(md, "ladders", None)
        if lad is not None and len(lad) and ladders_enabled(md.name):
            if not hasattr(_lib, "sim_set_ladders"):
                raise RuntimeError("这张图有梯子（func_ladder），kzsim.dll 是旧版本：先运行 build.ps1 重新编译")
            self._ladders = np.ascontiguousarray(lad, np.float32)
            _lib.sim_set_ladders(self.h, self._ladders, len(self._ladders))
            pe = ladder_pitches(len(self._ladders), os.path.splitext(os.path.basename(str(md.name)))[0])
            if pe is not None:
                if not hasattr(_lib, "sim_set_ladder_pitches"):
                    raise RuntimeError("kzsim.dll 是旧版本（没有每个梯子的俯仰）：先重新编译")
                self._lad_pitch = np.ascontiguousarray(pe, np.float32)
                _lib.sim_set_ladder_pitches(self.h, self._lad_pitch.ctypes.data_as(ctypes.c_void_p), len(pe))

    def set_pitch(self, deg, i=0):
        """俯仰（度，向下为正），只影响梯子上的移动；训练时一直是 0（平视）。"""
        if hasattr(_lib, "sim_set_pitch"):
            _lib.sim_set_pitch(self.h, i, float(deg))

    def on_ladder(self, i=0):
        return bool(_lib.sim_on_ladder(self.h, i)) if hasattr(_lib, "sim_on_ladder") else False

    def cmd(self, i, yaw_deg, fmove, smove, buttons, msec):
        """用游戏的原始指令推进一帧（录像回放验证用）。"""
        _lib.sim_cmd(self.h, i, np.array([yaw_deg, fmove, smove, buttons, msec], np.float32))

    def trace(self, start, end, i=0):
        out = np.zeros(9, np.float32)
        _lib.sim_trace(self.h, i, np.asarray(start, np.float32), np.asarray(end, np.float32), out)
        return {"fraction": float(out[0]), "endpos": out[1:4].copy(), "normal": out[4:7].copy(),
                "ent": int(out[7]), "startsolid": bool(out[8])}

    def rin(self, i=0):
        out = np.zeros(9, np.float32)
        _lib.sim_get_rin(self.h, i, out)
        return out

    def set_cyaw(self, deg, i=0):
        _lib.sim_set_cyaw(self.h, i, float(deg))

    def door_rows(self, i=0, k=8):
        """玩家 i 现在不在原位的门（最多 k 扇，按离玩家水平距离近排），开局行的第 12–43 列：槽号 位移 状态 计时；没有的填 -1"""
        nd = _lib.sim_door_count(self.h)
        out = np.full(4 * k, -1.0, np.float32)
        if nd <= 0 or not hasattr(_lib, "sim_door_state"):
            return out
        st = np.zeros(nd * 3, np.float32); _lib.sim_door_state(self.h, i, st); st = st.reshape(nd, 3)
        act = np.flatnonzero(st[:, 1] != 0)
        if len(act) > k:
            ctr = getattr(self, "_door_ctr", None)
            if ctr is not None:
                me = self.states()[i, :2] if not hasattr(self, "_xy_cache") else self._xy_cache[i]
                act = act[np.argsort(((ctr[act] - me) ** 2).sum(1), kind="stable")]
            act = act[:k]
        for j, d in enumerate(act):
            out[4 * j:4 * j + 4] = [d, st[d, 0], st[d, 1], st[d, 2]]
        return out

    def reset_doors(self, i=0):
        _lib.sim_reset_doors(self.h, i)

    def teleported(self, i=0):
        return _lib.sim_teleported(self.h, i)

    def door_pos(self, i=0):
        out = np.zeros(max(1, _lib.sim_door_count(self.h)), np.float32)
        _lib.sim_door_pos(self.h, i, out)
        return out[:_lib.sim_door_count(self.h)]

    def door_pos_all(self, d):
        """所有环境里第 d 扇门的下沉距离"""
        out = np.zeros(self.n, np.float32)
        _lib.sim_door_pos_all(self.h, int(d), out)
        return out

    def aim_all(self, maxdist=400.0):
        """每个环境现在开枪能否打中 maxdist 以内没碎的可打碎物体（bool 数组）"""
        out = np.zeros(self.n, np.float32)
        _lib.sim_aim_all(self.h, float(maxdist), out)
        return out > 0.5

    def break_hp(self, i=0):
        """可打碎物体剩余血量（<= 0 = 已经打碎）"""
        n = _lib.sim_break_count(self.h)
        out = np.zeros(max(1, n), np.float32)
        _lib.sim_break_hp(self.h, i, out)
        return out[:n]

    # ---- 地图环境
    def set_route(self, route, starts):
        global PORTALS
        if PORTALS is not None and PORTALS[0] == len(route) and len(PORTALS[1]):
            if not hasattr(_lib, "sim_set_portals"):
                raise RuntimeError("这张图的路线有传送门，kzsim 要重新编译（sim_set_portals）")
            self._portals = np.ascontiguousarray(PORTALS[1], np.int32)
            _lib.sim_set_portals(self.h, self._portals.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), len(self._portals))
        if RESIDUAL is not None and RESIDUAL[0] == len(route):
            if not hasattr(_lib, "sim_set_residual"):
                raise RuntimeError("录像残差模式要重新编译 kzsim（sim_set_residual）")
            if len(RESIDUAL) > 2:  # 按时间跟录像
                if not hasattr(_lib, "sim_set_residual_frames"):
                    raise RuntimeError("录像残差（按时间）要重新编译 kzsim（sim_set_residual_frames）")
                self._rf = np.ascontiguousarray(RESIDUAL[1], np.float32)
                self._rr = np.ascontiguousarray(RESIDUAL[2], np.int32)
                self._rs = np.ascontiguousarray(RESIDUAL[3], np.int32)
                fp, ip = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int)
                _lib.sim_set_residual_frames(self.h, self._rf.ctypes.data_as(fp), len(self._rf), self._rr.ctypes.data_as(ip), len(self._rr),
                                             self._rs.ctypes.data_as(ip), len(self._rs))
            else:
                self._resid = np.ascontiguousarray(RESIDUAL[1], np.float32)
                _lib.sim_set_residual(self.h, self._resid.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(self._resid))
        self._route = np.ascontiguousarray(route, np.float32)
        self._starts = np.ascontiguousarray(pad_starts(starts), np.float32)
        _lib.sim_set_route(self.h, self._route, len(self._route), self._starts, len(self._starts))
        self.mobs = np.zeros((self.n, MAP_OBS_DIM), np.float32)
        self.mterm = np.zeros((self.n, MAP_OBS_DIM), np.float32)
        self.ep_info = np.zeros((self.n, 3), np.float32)

    def map_reset(self):
        _lib.sim_map_reset_all(self.h, self.mobs)
        return self.mobs

    def map_reset_one(self, i, start_index):
        _lib.sim_map_reset_one(self.h, i, start_index, self.mobs[i])
        return self.mobs[i]

    def map_step(self, actions):
        act = np.ascontiguousarray(actions, dtype=np.float32).reshape(self.n, ACT_DIM)
        _lib.sim_map_step(self.h, act, self.mobs, self.rew, self.done, self.mterm, self.ep_info)
        return self.mobs, self.rew, self.done

    def map_observe(self, i, route_idx):
        out = np.zeros(MAP_OBS_DIM, np.float32)
        _lib.sim_map_observe(self.h, i, int(route_idx), out)
        return out

    def map_progress(self, i=0):
        return _lib.sim_map_progress(self.h, i)

    def pos_all(self):
        """所有环境的 (x, y, z, 蹲着=1, 地上正在下蹲=1, 在地上=1)，(n, 6)。"""
        out = np.zeros((self.n, 6), np.float32)
        _lib.sim_pos_all(self.h, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        return out

    def map_progress_all(self):
        out = np.zeros(self.n, np.float32)
        _lib.sim_map_progress_all(self.h, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        return out

    def set_offroute(self, min_z, frames=30, margin=40.0):
        """偏离路线判定：连续 frames 帧比 min_z（每个路线点附近的录像最低高度）低 margin 以上，按掉坑结束（-1）。
        frames=0 关闭。用来抓"掉到没有传送的下层、沿着下层继续拿进度奖励"的情况。"""
        if not hasattr(_lib, "sim_set_offroute"):
            raise RuntimeError("kzsim.dll 是旧版本，先运行 build.ps1 重新编译")
        self._min_z = np.ascontiguousarray(min_z, np.float32)
        _lib.sim_set_offroute(self.h, int(frames), float(margin), self._min_z, len(self._min_z))

    def set_segment_z(self, coef):
        """单段特训的高度跟随扣分（需要新版 DLL）。"""
        _lib.sim_set_segment_z.argtypes = [ctypes.c_void_p, ctypes.c_float]
        _lib.sim_set_segment_z(self.h, float(coef))

    def set_segment(self, goal_s, goal_z, bonus=5.0, lo_s=0.0, hi_s=0.0, speed_coef=0.0,
                    stall_frames=0, max_frames=0, ref_speed=None, on=True):
        """单段特训：进度到 goal_s 且高度 ≥ goal_z 判成功（结束原因 5，奖励 +bonus）。
        进度在 [lo_s, hi_s] 内时，水平速度每偏离高手 100 单位/秒每帧扣 speed_coef（最多扣 speed_coef）。
        stall_frames：多少帧没进展算卡住（0 = 默认 150）；max_frames：每局最多帧数（0 = 不限）。"""
        if not hasattr(_lib, "sim_set_segment"):
            raise RuntimeError("kzsim.dll 是旧版本，先运行 build.ps1 重新编译")
        cfg = np.array([float(on), goal_s, goal_z, bonus, lo_s, hi_s, speed_coef, stall_frames, max_frames], np.float32)
        self._ref_speed = None if ref_speed is None else np.ascontiguousarray(ref_speed, np.float32)
        ptr = None if self._ref_speed is None else self._ref_speed.ctypes.data
        _lib.sim_set_segment(self.h, cfg, ptr, 0 if self._ref_speed is None else len(self._ref_speed))

    def copy_from(self, src, dst_idx, src_idx):
        """把 src（另一个 Sim，地图路线相同）里 src_idx 号玩家的完整状态复制到本模拟器 dst_idx 号（观测行一起复制）。"""
        di = np.ascontiguousarray(dst_idx, np.int32)
        si = np.ascontiguousarray(src_idx, np.int32)
        IP = ctypes.POINTER(ctypes.c_int)
        _lib.sim_copy_players(self.h, di.ctypes.data_as(IP), src.h, si.ctypes.data_as(IP), len(di))
        self.mobs[di] = src.mobs[si]

    def close(self):
        if self.h:
            _lib.sim_destroy(self.h)
            self.h = None

    def __del__(self):
        self.close()


class KZVecEnv(VecEnv):
    """SB3 VecEnv：底层一次 C++ 调用推进所有环境。"""

    def __init__(self, n_envs, params=None, seed=0):
        self.sim = Sim(n_envs, params, seed)
        obs_space = spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        act_space = spaces.Box(-1.0, 1.0, (ACT_DIM,), np.float32)
        super().__init__(n_envs, obs_space, act_space)
        self._actions = None

    def reset(self):
        return self.sim.reset().copy()

    def step_async(self, actions):
        self._actions = actions

    def step_wait(self):
        obs, rew, done = self.sim.step(self._actions)
        infos = [{} for _ in range(self.num_envs)]
        for i in np.flatnonzero(done):
            infos[i]["terminal_observation"] = self.sim.term_obs[i].copy()
            if not np.isnan(self.sim.ep_x[i]):  # 练习局不计成绩
                infos[i]["ep_x"] = float(self.sim.ep_x[i])
        return obs.copy(), rew.copy(), done.astype(bool), infos

    def close(self):
        self.sim.close()

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name)] * len(self._get_indices(indices))

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        raise NotImplementedError

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(self._get_indices(indices))

    def seed(self, seed=None):
        return [None] * self.num_envs
