"""kzsim 的 CUDA 批量版本（地图环境）：一个 GPU 线程跑一个玩家，数据全部留在显存（torch 张量）。

用法和 kzsim.Sim 的地图部分一样：
    from kzsim_gpu import GpuSim
    sim = GpuSim(n, Params(...), seed=1)
    sim.load_map(course.md); sim.set_route(course.route, starts); sim.set_offroute(...)
    obs = sim.map_reset()                       # torch (n, 51)，在显卡上
    obs, rew, done = sim.map_step(actions)      # actions: torch (n, 6)（numpy 也行）；返回的都是显卡张量（每步复用同一块内存）
    sim.ep_info, sim.mterm                      # 同 CPU 版：结束那一步的 [开局进度, 结束进度, 原因] 和终止观测

CUDA 源码 sim/kzsim_gpu.cu 由 NVRTC 在运行时编译（torch 自带的 nvrtc，不需要 nvcc），编译结果缓存在 sim/gpu_cache/。
物理和 kzsim.cpp 逐行对应；对拍见 gpu_parity.py。随机开局用的随机数和 CPU（mt19937）不同。
没有移植：平地环境（sim_step/reset_all）、录像回放 sim_cmd。
"""
import ctypes
import glob
import hashlib
import os
import sys

import numpy as np
import torch

import kzsim
from kzsim import ACT_DIM, MAP_OBS_DIM, STATE_FIELDS, Params

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "sim", "kzsim_gpu.cu")
_CACHE = os.path.join(_HERE, "sim", "gpu_cache")

# Player 结构体的字段（4 字节一个，顺序同 kzsim_gpu.cu）
PLAYER_FIELDS = ["x", "y", "z", "vx", "vy", "vz", "yaw", "groundent", "oldjump", "fuser2", "frame", "keys", "practice",
                 "jump_lock", "usehull", "ducking", "induck", "ducktime", "oldduck", "view_ofs", "yaw_resid", "prev_turn",
                 "jb_prev", "teleported", "att_prev", "shot_cd", "shots", "ground_frames", "cyaw", "cyaw_prev", "cyaw_set",
                 "pending", "mcount", "shot_hit", "aim_x", "aim_y", "aim_z", "pitch", "onladder", "lad_nx", "lad_ny", "lad_nz",
                 "route_idx", "prog", "start_prog", "best_prog", "stall", "demo_k", "low",
                 "nact", "rng_lo", "rng_hi", "pad0", "pad1"]
PW = len(PLAYER_FIELDS)                       # 54
CPU_PW = PLAYER_FIELDS.index("nact")          # CPU 版 Player 的字段数（49，顺序相同）
F = {k: i for i, k in enumerate(PLAYER_FIELDS)}
INT_FIELDS = {"groundent", "oldjump", "frame", "keys", "practice", "jump_lock", "usehull", "ducking", "induck", "oldduck",
              "jb_prev", "teleported", "att_prev", "shots", "ground_frames", "cyaw_set", "pending", "mcount", "shot_hit",
              "onladder", "route_idx", "stall", "demo_k", "low", "nact", "rng_lo", "rng_hi", "pad0", "pad1"}
ENT_W = 28  # EntModel 的字数

# ---------------------------------------------------------------- NVRTC + CUDA driver（ctypes）


def _load_nvrtc():
    cands = []
    tl = os.path.join(os.path.dirname(torch.__file__), "lib")
    if os.name == "nt":
        cands += [f for f in sorted(glob.glob(os.path.join(tl, "nvrtc64_*.dll"))) if ".alt." not in f]
        cp = os.environ.get("CUDA_PATH")
        if cp:
            cands += sorted(glob.glob(os.path.join(cp, "bin", "nvrtc64_*.dll")))
    else:
        for sp in sys.path:
            cands += sorted(glob.glob(os.path.join(sp, "nvidia", "cuda_nvrtc", "lib", "libnvrtc.so.*")))
        cands += [f for f in sorted(glob.glob(os.path.join(tl, "libnvrtc*.so*"))) if "builtins" not in f and ".alt." not in f]
        cands += ["/usr/local/cuda/lib64/libnvrtc.so", "libnvrtc.so"]
    cands = [c for c in cands if "builtins" not in os.path.basename(c) and ".alt." not in os.path.basename(c)]
    err = None
    for c in cands:
        try:
            if os.name == "nt":
                os.add_dll_directory(os.path.dirname(c))
            return ctypes.CDLL(c)
        except OSError as e:
            err = e
    raise RuntimeError(f"找不到 NVRTC（torch 自带的 nvrtc 库）：{cands} {err}")


def _load_cuda():
    return ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")


_nvrtc = _cuda = None
_modules = {}  # (stack, arch) -> (module, {name: function})


def _check(r, what):
    if r != 0:
        msg = ctypes.c_char_p()
        if _cuda is not None and what.startswith("cu"):
            _cuda.cuGetErrorString(r, ctypes.byref(msg))
        raise RuntimeError(f"{what} 失败：{r} {msg.value.decode() if msg.value else ''}")


def trig_mode():
    """GPU 三角函数实现：glibc（照搬云机 glibc 2.35 的 sinf/cosf/atan2f，和 Linux CPU 版逐位一致）或 exact（双精度舍入）。
    环境变量 KZ_GPU_TRIG 指定；默认 Linux 用 glibc，Windows 用 exact（mingw 的 cosf 是 x87 指令，哪种都对不上 0.1% 的值）"""
    m = os.environ.get("KZ_GPU_TRIG", "") or ("exact" if os.name == "nt" else "glibc")
    if m not in ("glibc", "exact"):
        raise ValueError("KZ_GPU_TRIG 只能是 glibc 或 exact")
    return m


def _compile(stack, arch):
    global _nvrtc
    src = open(_SRC, "rb").read()
    opts = [f"--gpu-architecture=sm_{arch}", "--fmad=false", "--std=c++17", f"-DKZ_STACK={stack}",
            f"-DKZ_TRIG={1 if trig_mode() == 'glibc' else 0}"]
    lp = kzsim.ladder_pitch_rad()
    if lp != 0.0:
        opts.append(f"-DKZ_LADDER_PITCH={repr(float(np.float32(lp)))}f")   # 梯子上平视时用的俯仰（kzsim.LADDER_PITCH）
    key = hashlib.sha1(src + " ".join(opts).encode()).hexdigest()[:16]
    os.makedirs(_CACHE, exist_ok=True)
    path = os.path.join(_CACHE, f"kzsim_gpu_{key}.cubin")
    if os.path.exists(path):
        return open(path, "rb").read()
    if _nvrtc is None:
        _nvrtc = _load_nvrtc()
    prog = ctypes.c_void_p()
    _check(_nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src, b"kzsim_gpu.cu", 0, None, None), "nvrtcCreateProgram")
    copts = (ctypes.c_char_p * len(opts))(*[o.encode() for o in opts])
    r = _nvrtc.nvrtcCompileProgram(prog, len(opts), copts)
    sz = ctypes.c_size_t()
    _nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(sz))
    log = ctypes.create_string_buffer(sz.value)
    _nvrtc.nvrtcGetProgramLog(prog, log)
    if r != 0:
        raise RuntimeError("NVRTC 编译 kzsim_gpu.cu 失败：\n" + log.value.decode(errors="replace"))
    _check(_nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(sz)), "nvrtcGetCUBINSize")
    buf = ctypes.create_string_buffer(sz.value)
    _check(_nvrtc.nvrtcGetCUBIN(prog, buf), "nvrtcGetCUBIN")
    _nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    data = buf.raw
    tmp = path + f".{os.getpid()}.tmp"
    open(tmp, "wb").write(data)
    os.replace(tmp, path)
    return data


KERNELS = ["k_map_step", "k_map_reset", "k_map_observe", "k_aim_all", "k_trace", "k_seed", "k_sizes", "k_trig_test"]


def _module(stack):
    global _cuda
    torch.cuda.init()
    dev = torch.cuda.current_device()
    maj, mi = torch.cuda.get_device_capability(dev)
    arch = f"{maj}{mi}"
    k = (stack, arch, dev, trig_mode())
    if k in _modules:
        return _modules[k]
    if _cuda is None:
        _cuda = _load_cuda()
        _cuda.cuGetErrorString.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        _cuda.cuLaunchKernel.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                                         ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p,
                                         ctypes.c_void_p]
        _cuda.cuModuleLoadData.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        _cuda.cuModuleGetFunction.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p]
        _cuda.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]
        _cuda.cuDevicePrimaryCtxRetain.argtypes = [ctypes.c_void_p, ctypes.c_int]
        _cuda.cuFuncSetCacheConfig.argtypes = [ctypes.c_void_p, ctypes.c_int]
        _check(_cuda.cuInit(0), "cuInit")
    torch.zeros(1, device="cuda")  # 让 torch 建好主上下文
    ctx = ctypes.c_void_p()
    cudev = ctypes.c_int()
    _check(_cuda.cuDeviceGet(ctypes.byref(cudev), dev), "cuDeviceGet")
    _check(_cuda.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), cudev.value), "cuDevicePrimaryCtxRetain")
    _check(_cuda.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")
    data = _compile(stack, arch)
    mod = ctypes.c_void_p()
    _check(_cuda.cuModuleLoadData(ctypes.byref(mod), data), "cuModuleLoadData")
    fns = {}
    for name in KERNELS:
        f = ctypes.c_void_p()
        _check(_cuda.cuModuleGetFunction(ctypes.byref(f), mod, name.encode()), "cuModuleGetFunction " + name)
        _cuda.cuFuncSetCacheConfig(f, 2)  # CU_FUNC_CACHE_PREFER_L1：局部内存（碰撞栈、玩家结构体）走 L1
        fns[name] = f
    _modules[k] = (mod, fns)
    return _modules[k]


def _ptr(t):
    return ctypes.c_uint64(0 if t is None else t.data_ptr())


def _launch(fn, n, args, block=128):
    """args: ctypes 对象列表（按内核参数顺序）"""
    if n <= 0:
        return
    holders = [a if isinstance(a, ctypes._SimpleCData) or isinstance(a, ctypes.Structure) else a for a in args]
    arr = (ctypes.c_void_p * len(holders))(*[ctypes.cast(ctypes.pointer(h), ctypes.c_void_p) for h in holders])
    grid = (n + block - 1) // block
    stream = torch.cuda.current_stream().cuda_stream
    _check(_cuda.cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, ctypes.c_void_p(stream), arr, None), "cuLaunchKernel")


class _Params(ctypes.Structure):
    _fields_ = [(f, ctypes.c_float) for f in Params.__dataclass_fields__]


P = ctypes.c_uint64
I = ctypes.c_int
Fl = ctypes.c_float


class _Ctx(ctypes.Structure):
    _fields_ = [("p", _Params),
                ("planes", P), ("clip", P), ("ents", P), ("nents", I), ("tele", P), ("ntele", I),
                ("ladders", P), ("nladders", I), ("breaks", P), ("nbreaks", I), ("n_doors", I), ("nslot", I),
                ("start", Fl * 3),
                ("route", P), ("nroute", I), ("starts", P), ("nstarts", I), ("cand_off", P), ("cand", P),
                ("portals", P), ("nportals", I), ("resid", P), ("nresid", I), ("rframes", P), ("nrframes", I),
                ("rroute", P), ("nrroute", I), ("rstart", P), ("nrstart", I),
                ("seg_on", I), ("seg_goal_s", Fl), ("seg_goal_z", Fl), ("seg_bonus", Fl), ("seg_lo_s", Fl), ("seg_hi_s", Fl),
                ("seg_speed_coef", Fl), ("seg_stall_frames", I), ("seg_max_frames", I),
                ("seg_z_coef", Fl), ("seg_ref_speed", P), ("seg_nref", I), ("seg_window", Fl), ("seg_stops", P), ("seg_nstops", I), ("seg_stop_speed", Fl), ("seg_chain", I),
                ("off_frames", I), ("off_margin", Fl), ("off_min_z", P), ("off_nmin", I),
                ("pl", P), ("doors", P), ("act_doors", P), ("forced_start", P), ("n", I)]


def _bsp_depth(clip, heads):
    """各根节点往下的最大深度（迭代），决定碰撞栈大小"""
    clip = np.asarray(clip)
    n = len(clip)
    depth = np.zeros(n, np.int32)
    # 子节点下标可能比父节点大也可能小：用记忆化 DFS
    best = 0
    memo = {}
    for h in heads:
        if h < 0 or h >= n:
            continue
        stack = [(int(h), 0)]
        while stack:
            node, state = stack.pop()
            if node < 0:
                continue
            if node in memo:
                continue
            if state == 0:
                stack.append((node, 1))
                for ch in clip[node, 1:3]:
                    if ch >= 0 and ch not in memo:
                        stack.append((int(ch), 0))
            else:
                d = 1 + max([memo.get(int(ch), 0) for ch in clip[node, 1:3] if ch >= 0] + [0])
                memo[node] = d
        best = max(best, memo.get(int(h), 0))
    del depth
    return best


class GpuSim:
    """N 个并行环境（地图环境），全部在显卡上推进。接口尽量和 kzsim.Sim 一样，返回 torch 张量。"""

    def __init__(self, n, params=None, seed=0, device="cuda"):
        self.n = int(n)
        self.params = params or Params()
        self.dev = torch.device(device)
        self.seed = int(seed)
        self._pf = np.asarray([getattr(self.params, f) for f in Params.__dataclass_fields__], np.float32)
        self._cpar = _Params(*[float(v) for v in self._pf])
        n_ = self.n
        self.pl = torch.zeros((n_, PW), dtype=torch.int32, device=self.dev)
        self.plf = self.pl.view(torch.float32)
        self.forced = torch.full((n_,), -1, dtype=torch.int32, device=self.dev)
        self.mobs = torch.zeros((n_, MAP_OBS_DIM), device=self.dev)
        self.mterm = torch.zeros((n_, MAP_OBS_DIM), device=self.dev)
        self.ep_info = torch.zeros((n_, 3), device=self.dev)
        self.rew = torch.zeros(n_, device=self.dev)
        self.done = torch.zeros(n_, dtype=torch.uint8, device=self.dev)
        self._seg = dict(on=0, goal_s=0.0, goal_z=0.0, bonus=0.0, lo_s=0.0, hi_s=0.0, speed_coef=0.0, stall_frames=150,
                         max_frames=0, z_coef=0.0, ref=None)
        self._off = dict(frames=0, margin=40.0, min_z=None)
        self._route = self._starts = self._cand_off = self._cand = None
        self._portals = self._resid = self._rframes = self._rroute = self._rstart = None
        self._load_flat()
        self._mod = None
        self._seeded = False

    # ---- 地图
    def _upload_map(self, planes, clip, ents_rows, tele, ladders, start, start_yaw):
        dv = self.dev
        pl = np.zeros((len(planes), 5), np.int32)
        pl[:, :4] = np.asarray(planes, np.float32)[:, :4].view(np.int32)
        pl[:, 4] = np.asarray(planes)[:, 4].astype(np.int32)
        self.t_planes = torch.from_numpy(pl).to(dv)
        self.t_clip = torch.from_numpy(np.ascontiguousarray(clip, np.int32)).to(dv)
        E = np.asarray(ents_rows, np.float32).reshape(-1, 22)
        ne = len(E)
        kind = E[:, 0].astype(np.int32)
        n_doors = int((kind == 1).sum())
        breaks = np.flatnonzero(kind == 2).astype(np.int32)
        slot = np.full(ne, -1, np.int32)
        slot[kind == 1] = np.arange(n_doors, dtype=np.int32)
        slot[breaks] = n_doors + np.arange(len(breaks), dtype=np.int32)
        ew = np.zeros((ne, ENT_W), np.int32)
        ewf = ew.view(np.float32)
        ew[:, 0] = kind
        ew[:, 1:5] = E[:, 1:5].astype(np.int32)
        ewf[:, 5:8] = E[:, 5:8]
        ewf[:, 8:11] = E[:, 8:11]
        ewf[:, 11:14] = E[:, 11:14]
        ewf[:, 14:17] = E[:, 14:17]
        # 门移动范围的包围盒（粗筛，保守地多放 1 单位）
        mv = E[:, 11:14].astype(np.float64) * np.where(kind == 1, E[:, 14], 0.0)[:, None]
        mins, maxs = E[:, 5:8].astype(np.float64), E[:, 8:11].astype(np.float64)
        ewf[:, 17:20] = (mins + np.minimum(mv, 0) - 1.0).astype(np.float32)
        ewf[:, 20:23] = (maxs + np.maximum(mv, 0) + 1.0).astype(np.float32)
        ew[:, 23] = slot
        self.t_ents = torch.from_numpy(ew).to(dv)
        self.ents_np = E
        self.ent_kind, self.ent_slot = kind, slot
        T = np.asarray(tele, np.float32).reshape(-1, 14)
        tw = np.zeros((max(1, len(T)), 14), np.int32)
        if len(T):
            tw[:len(T), :10] = T[:, :10].view(np.int32)
            tw[:len(T), 10:14] = T[:, 10:14].astype(np.int32)
        self.t_tele, self.ntele = torch.from_numpy(tw).to(dv), len(T)
        L = np.asarray(ladders, np.float32).reshape(-1, 10) if ladders is not None else np.zeros((0, 10), np.float32)
        self._set_ladders_np(L)
        self.n_doors, self.breaks = n_doors, breaks
        self.nslot = n_doors + len(breaks)
        self.t_breaks = torch.from_numpy(np.concatenate([breaks, np.zeros(1, np.int32)])).to(dv)
        self.start = np.asarray(start, np.float32)
        self.start_yaw = float(start_yaw)
        self.doors = torch.zeros((self.n, max(1, self.nslot), 3), dtype=torch.int32, device=dv)
        self.doorsf = self.doors.view(torch.float32)
        self.act_doors = torch.zeros((self.n, max(1, n_doors)), dtype=torch.int32, device=dv)
        heads = np.unique(np.concatenate([E[:, 1:5].astype(np.int64).ravel(), T[:, 10:14].astype(np.int64).ravel(),
                                          L[:, 6:10].astype(np.int64).ravel()]))
        depth = _bsp_depth(clip, heads)
        self.stack = max(32, int(np.ceil((depth + 2) / 16.0)) * 16)
        self._mod = None
        self._break_hp0 = torch.from_numpy(E[breaks, 14].astype(np.float32)).to(dv) if len(breaks) else None
        self._reset_doors_all()

    def _set_ladders_np(self, L):
        lw = np.zeros((max(1, len(L)), 11), np.int32)
        if len(L):
            lw[:len(L), :6] = np.ascontiguousarray(L[:, :6], np.float32).view(np.int32)
            lw[:len(L), 6:10] = L[:, 6:10].astype(np.int32)
            pe = kzsim.ladder_pitches(len(L))   # 每个梯子自己的俯仰（kzsim.LADDER_PITCH_EACH），同 CPU 版
            if pe is not None:
                lw[:len(L), 10] = (np.asarray(pe, np.float32) * np.float32(3.14159265358979) / np.float32(180)).astype(np.float32).view(np.int32)
        self.t_ladders, self.nladders = torch.from_numpy(lw).to(self.dev), len(L)

    def _load_flat(self):
        planes = np.array([[0, 0, 1, 36, 2], [0, 0, 1, 18, 2]], np.float32)
        clip = np.array([[0, -1, -2], [1, -1, -2]], np.int32)
        e = np.zeros((1, 22), np.float32)
        e[0, 1:5] = [0, 0, 0, 1]
        e[0, 5:8] = -1e9
        e[0, 8:11] = 1e9
        self._upload_map(planes, clip, e, np.zeros((0, 14), np.float32), None, [0, 0, 36], 0.0)

    def load_map(self, md):
        """加载 mapdata.MapData。梯子按 kzsim.ladders_enabled（LADDER_MAPS / KZ_LADDERS）决定，同 CPU 版。"""
        lad = getattr(md, "ladders", None)
        use_lad = lad is not None and len(lad) and kzsim.ladders_enabled(md.name)
        self._upload_map(md.planes, md.clip, md.ents, md.tele, lad if use_lad else None, md.start, md.start_yaw)
        self.forced.fill_(-1)

    def _reset_doors_all(self):
        self.doors.zero_()
        if self._break_hp0 is not None:
            self.doorsf[:, self.n_doors:self.nslot, 2] = self._break_hp0
        self.pl[:, F["nact"]] = 0

    # ---- 路线
    def set_route(self, route, starts):
        dv = self.dev
        route = np.ascontiguousarray(route, np.float32)
        starts = np.ascontiguousarray(kzsim.pad_starts(starts, force=True), np.float32)
        nr = len(route)
        if kzsim.PORTALS is not None and kzsim.PORTALS[0] == nr and len(kzsim.PORTALS[1]):
            self._portals = torch.from_numpy(np.ascontiguousarray(kzsim.PORTALS[1], np.int32)).to(dv)
        if kzsim.RESIDUAL is not None and kzsim.RESIDUAL[0] == nr:
            R = kzsim.RESIDUAL
            if len(R) > 2:
                self._rframes = torch.from_numpy(np.ascontiguousarray(R[1], np.float32)).to(dv)
                self._rroute = torch.from_numpy(np.ascontiguousarray(R[2], np.int32)).to(dv)
                self._rstart = torch.from_numpy(np.ascontiguousarray(R[3], np.int32)).to(dv)
            else:
                self._resid = torch.from_numpy(np.ascontiguousarray(R[1], np.float32)).to(dv)
        self._route = torch.from_numpy(route).to(dv)
        self._starts = torch.from_numpy(starts).to(dv)
        self.nroute, self.nstarts = nr, len(starts)
        self.route_np = route
        self.forced.fill_(-1)
        # 每个路线点的候选门（同 CPU sim_set_route；float32 逐步计算）
        E, kind = self.ents_np, self.ent_kind
        doors = [e for e in range(1, len(E)) if kind[e] == 1 and E[e, 14] > 0]
        s = route[:, 3]
        thr = (s + np.float32(400)) + np.float32(64)
        qmax = np.searchsorted(s, thr, side="right")  # 路线进度单调不减：q < qmax 的点满足 s[q] <= thr
        cand_lists = [[] for _ in range(nr)]
        for e in doors:
            mins, maxs = E[e, 5:8], E[e, 8:11]
            dx = np.maximum(np.maximum(mins[0] - route[:, 0], np.float32(0)), route[:, 0] - maxs[0])
            dy = np.maximum(np.maximum(mins[1] - route[:, 1], np.float32(0)), route[:, 1] - maxs[1])
            near = (dx * dx + dy * dy) < np.float32(64 * 64)
            cs = np.concatenate([[0], np.cumsum(near)])
            hit = (cs[np.maximum(qmax, np.arange(nr))] - cs[np.arange(nr)]) > 0
            for j in np.flatnonzero(hit):
                cand_lists[j].append(e)
        off = np.zeros(nr + 1, np.int32)
        off[1:] = np.cumsum([len(c) for c in cand_lists])
        flat = np.array([e for c in cand_lists for e in c] or [0], np.int32)
        self._cand_off = torch.from_numpy(off).to(dv)
        self._cand = torch.from_numpy(flat).to(dv)

    def set_segment(self, goal_s, goal_z, bonus=5.0, lo_s=0.0, hi_s=0.0, speed_coef=0.0,
                    stall_frames=0, max_frames=0, ref_speed=None, on=True, window=0.0, stops=None, stop_speed=60.0, chain=0):
        self._seg.update(on=int(bool(on)), goal_s=float(goal_s), goal_z=float(goal_z), bonus=float(bonus), lo_s=float(lo_s),
                         hi_s=float(hi_s), speed_coef=float(speed_coef), window=float(window), stop_speed=float(stop_speed), chain=int(chain),
                         stops=None if stops is None else torch.from_numpy(np.ascontiguousarray(stops, np.float32)).to(self.dev),
                         stall_frames=int(np.float32(stall_frames)) if np.float32(stall_frames) > 0 else 150,
                         max_frames=int(np.float32(max_frames)),
                         ref=None if ref_speed is None else torch.from_numpy(np.ascontiguousarray(ref_speed, np.float32)).to(self.dev))

    def set_segment_z(self, coef):
        self._seg["z_coef"] = float(coef)

    def set_offroute(self, min_z, frames=30, margin=40.0):
        self._off.update(frames=int(frames), margin=float(margin),
                         min_z=torch.from_numpy(np.ascontiguousarray(min_z, np.float32)).to(self.dev))

    def set_portals(self, data):
        self._portals = torch.from_numpy(np.ascontiguousarray(data, np.int32).reshape(-1, 4)).to(self.dev)

    def set_residual(self, data):
        self._resid = None if data is None or len(data) == 0 else torch.from_numpy(np.ascontiguousarray(data, np.float32)).to(self.dev)

    # ---- 内核调用
    def _fns(self):
        if self._mod is None:
            self._mod = _module(self.stack)
            if not self._seeded:
                _launch(self._mod[1]["k_seed"], self.n, [self._ctx(), ctypes.c_uint(self.seed)])
                self._seeded = True
        return self._mod[1]

    def _ctx(self):
        c = _Ctx()
        c.p = self._cpar
        c.planes, c.clip, c.ents, c.nents = _ptr(self.t_planes), _ptr(self.t_clip), _ptr(self.t_ents), len(self.ent_kind)
        c.tele, c.ntele, c.ladders, c.nladders = _ptr(self.t_tele), self.ntele, _ptr(self.t_ladders), self.nladders
        c.breaks, c.nbreaks, c.n_doors, c.nslot = _ptr(self.t_breaks), len(self.breaks), self.n_doors, max(1, self.nslot)
        for k in range(3):
            c.start[k] = float(self.start[k])
        if self._route is not None:
            c.route, c.nroute, c.starts, c.nstarts = _ptr(self._route), self.nroute, _ptr(self._starts), self.nstarts
            c.cand_off, c.cand = _ptr(self._cand_off), _ptr(self._cand)
        if self._portals is not None:
            c.portals, c.nportals = _ptr(self._portals), len(self._portals)
        if self._rframes is not None:
            c.rframes, c.nrframes = _ptr(self._rframes), len(self._rframes)
            c.rroute, c.nrroute = _ptr(self._rroute), len(self._rroute)
            c.rstart, c.nrstart = _ptr(self._rstart), len(self._rstart)
        elif self._resid is not None:
            c.resid, c.nresid = _ptr(self._resid), len(self._resid)
        sg = self._seg
        c.seg_on, c.seg_goal_s, c.seg_goal_z, c.seg_bonus = sg["on"], sg["goal_s"], sg["goal_z"], sg["bonus"]
        c.seg_lo_s, c.seg_hi_s, c.seg_speed_coef = sg["lo_s"], sg["hi_s"], sg["speed_coef"]
        c.seg_stall_frames, c.seg_max_frames, c.seg_z_coef = sg["stall_frames"], sg["max_frames"], sg["z_coef"]
        c.seg_window = sg.get("window", 0.0)
        if sg.get("stops") is not None:
            c.seg_stops, c.seg_nstops, c.seg_stop_speed = _ptr(sg["stops"]), len(sg["stops"]), sg["stop_speed"]
            c.seg_chain = sg.get("chain", 0)
        if sg["ref"] is not None:
            c.seg_ref_speed, c.seg_nref = _ptr(sg["ref"]), len(sg["ref"])
        of = self._off
        c.off_frames, c.off_margin = of["frames"], of["margin"]
        if of["min_z"] is not None:
            c.off_min_z, c.off_nmin = _ptr(of["min_z"]), len(of["min_z"])
        c.pl, c.doors, c.act_doors, c.forced_start, c.n = _ptr(self.pl), _ptr(self.doors), _ptr(self.act_doors), _ptr(self.forced), self.n
        return c

    def struct_sizes(self):
        out = torch.zeros(9, dtype=torch.int32, device=self.dev)
        _launch(self._fns()["k_sizes"], 1, [_ptr(out)])
        return out.tolist()

    def trig_test(self, x, y, x2):
        """三角函数自检：返回 (n, 9) = [cos, sin, atan2(y, x2)] × [glibc FMA, glibc 非 FMA, 双精度舍入]"""
        xs = [torch.as_tensor(np.ascontiguousarray(v, np.float32), device=self.dev) for v in (x, y, x2)]
        out = torch.zeros((len(xs[0]), 9), device=self.dev)
        _launch(self._fns()["k_trig_test"], len(xs[0]), [_ptr(xs[0]), _ptr(xs[1]), _ptr(xs[2]), I(len(xs[0])), _ptr(out)])
        return out.cpu().numpy()

    def map_reset(self):
        _launch(self._fns()["k_map_reset"], self.n, [self._ctx(), _ptr(None), I(0), _ptr(self.mobs)])
        return self.mobs

    def map_reset_one(self, i, start_index):
        return self.map_reset_some([i], [start_index])[0]

    def map_reset_some(self, idx, start_index):
        """一次重置多个环境（idx 不能重复），start_index 为每个的开局（-1 = 随机）。返回它们的观测"""
        idx_t = torch.as_tensor(np.asarray(idx, np.int32) if not torch.is_tensor(idx) else idx, dtype=torch.int32, device=self.dev)
        st = torch.as_tensor(np.asarray(start_index, np.int32) if not torch.is_tensor(start_index) else start_index,
                             dtype=torch.int32, device=self.dev)
        self.forced[idx_t.long()] = st.expand_as(idx_t) if st.numel() == 1 else st
        _launch(self._fns()["k_map_reset"], len(idx_t), [self._ctx(), _ptr(idx_t), I(len(idx_t)), _ptr(self.mobs)])
        return self.mobs[idx_t.long()]

    def map_step(self, actions):
        if torch.is_tensor(actions):
            act = actions.to(self.dev, torch.float32).reshape(self.n, ACT_DIM).contiguous()
        else:
            act = torch.from_numpy(np.ascontiguousarray(actions, np.float32).reshape(self.n, ACT_DIM)).to(self.dev)
        self._act = act  # 保持存活直到内核跑完
        _launch(self._fns()["k_map_step"], self.n,
                [self._ctx(), _ptr(act), _ptr(self.mobs), _ptr(self.rew), _ptr(self.done), _ptr(self.mterm), _ptr(self.ep_info)])
        return self.mobs, self.rew, self.done

    def map_observe(self, i, route_idx):
        out = torch.zeros((1, MAP_OBS_DIM), device=self.dev)
        idx = torch.tensor([i], dtype=torch.int32, device=self.dev)
        ri = torch.tensor([int(route_idx)], dtype=torch.int32, device=self.dev)
        _launch(self._fns()["k_map_observe"], 1, [self._ctx(), _ptr(idx), _ptr(ri), I(1), _ptr(out)])
        return out[0]

    def aim_all(self, maxdist=400.0):
        out = torch.zeros(self.n, device=self.dev)
        _launch(self._fns()["k_aim_all"], self.n, [self._ctx(), Fl(maxdist), _ptr(out)])
        return out > 0.5

    def trace(self, start, end, i=0):
        se = torch.tensor(np.concatenate([np.asarray(start, np.float32), np.asarray(end, np.float32)]), device=self.dev)
        out = torch.zeros(9, device=self.dev)
        _launch(self._fns()["k_trace"], 1, [self._ctx(), I(i), _ptr(se), _ptr(out)])
        o = out.cpu().numpy()
        return {"fraction": float(o[0]), "endpos": o[1:4].copy(), "normal": o[4:7].copy(), "ent": int(o[7]), "startsolid": bool(o[8])}

    # ---- 状态读写（直接读写显存里的 Player 数组）
    def states(self):
        """(n, 18) 张量，列同 kzsim.STATE_FIELDS"""
        f, q = self.plf, self.pl
        cols = [f[:, 0], f[:, 1], f[:, 2], f[:, 3], f[:, 4], f[:, 5], f[:, F["yaw"]],
                (q[:, F["groundent"]] != -1).float(), q[:, F["oldjump"]].float(), f[:, F["fuser2"]], q[:, F["frame"]].float(),
                q[:, F["keys"]].float(), q[:, F["usehull"]].float(), q[:, F["ducking"]].float(), q[:, F["induck"]].float(),
                f[:, F["ducktime"]], q[:, F["oldduck"]].float(), f[:, F["view_ofs"]]]
        return torch.stack(cols, 1)

    def state(self, i=0):
        return dict(zip(STATE_FIELDS, self.states()[i].tolist()))

    def set_state(self, i=0, **kw):
        cur = self.state(i)
        cur.update(kw)
        v = [cur[k] for k in STATE_FIELDS]
        row = self.pl[i]
        rf = self.plf[i]
        for k in range(6):
            rf[k] = float(np.float32(v[k]))
        rf[F["yaw"]] = float(np.float32(v[6]))
        row[F["groundent"]] = 0 if np.float32(v[7]) > 0.5 else -1
        row[F["oldjump"]] = int(np.float32(v[8]))
        rf[F["fuser2"]] = float(np.float32(v[9]))
        row[F["frame"]] = int(np.float32(v[10]))
        row[F["keys"]] = int(np.float32(v[11]))
        row[F["usehull"]] = int(np.float32(v[12]))
        row[F["ducking"]] = int(np.float32(v[13]))
        row[F["induck"]] = int(np.float32(v[14]))
        rf[F["ducktime"]] = float(np.float32(v[15]))
        row[F["oldduck"]] = int(np.float32(v[16]))
        rf[F["view_ofs"]] = float(np.float32(v[17]))
        rf[F["prev_turn"]] = 0.0

    def pos_all(self):
        """(n, 6)：x y z 蹲着 地上正在下蹲 在地上"""
        f, q = self.plf, self.pl
        return torch.stack([f[:, 0], f[:, 1], f[:, 2], q[:, F["usehull"]].float(), q[:, F["induck"]].float(),
                            (q[:, F["groundent"]] != -1).float()], 1)

    def map_progress_all(self):
        return self.plf[:, F["prog"]].clone()

    def map_progress(self, i=0):
        return float(self.plf[i, F["prog"]])

    def door_pos_all(self, d):
        return self.doorsf[:, int(d), 0].clone()

    def door_pos(self, i=0):
        return self.doorsf[i, :self.n_doors, 0].cpu().numpy()

    def break_hp(self, i=0):
        return self.doorsf[i, self.n_doors:self.nslot, 2].cpu().numpy()

    def reset_doors(self, i=0):
        self.doors[i].zero_()
        if self._break_hp0 is not None:
            self.doorsf[i, self.n_doors:self.nslot, 2] = self._break_hp0
        self.pl[i, F["nact"]] = 0

    def teleported(self, i=0):
        return int(self.pl[i, F["teleported"]])

    def on_ladder(self, i=0):
        return bool(self.pl[i, F["onladder"]])

    def set_pitch(self, deg, i=0):
        self.plf[i, F["pitch"]] = float(np.float32(np.float32(deg) * np.float32(3.14159265358979) / np.float32(180)))

    def set_ladders(self, lad):
        self._set_ladders_np(np.asarray(lad, np.float32).reshape(-1, 10))

    def copy_from(self, src, dst_idx, src_idx):
        """把 src（另一个 GpuSim，地图路线相同）里 src_idx 号玩家的完整状态复制到本模拟器 dst_idx 号（观测行一起复制）"""
        di = torch.as_tensor(np.asarray(dst_idx, np.int64) if not torch.is_tensor(dst_idx) else dst_idx, device=self.dev).long()
        si = torch.as_tensor(np.asarray(src_idx, np.int64) if not torch.is_tensor(src_idx) else src_idx, device=self.dev).long()
        keep = self.pl[di, F["rng_lo"]:F["rng_hi"] + 1].clone()  # 随机数状态各自保留（CPU 也是）
        self.pl[di] = src.pl[si]
        self.pl[di, F["rng_lo"]:F["rng_hi"] + 1] = keep
        self.doors[di] = src.doors[si]
        self.act_doors[di] = src.act_doors[si]
        self.mobs[di] = src.mobs[si]

    # ---- 原始状态（对拍用）
    def raw_get(self):
        return self.pl.cpu().numpy(), self.doors.cpu().numpy(), self.act_doors.cpu().numpy()

    def raw_set(self, i, pl_words, doors, act, nact):
        """把 CPU 版（kzsim_ref）第 i 个玩家的原始状态写进来：pl_words 49 个字，doors (nslot,3) int32，act 活动门列表"""
        self.pl[i, :CPU_PW] = torch.as_tensor(np.asarray(pl_words, np.int32), device=self.dev)
        self.pl[i, F["nact"]] = int(nact)
        if self.nslot:
            self.doors[i] = torch.as_tensor(np.asarray(doors, np.int32).reshape(-1, 3), device=self.dev)
        if self.n_doors:
            a = np.zeros(self.n_doors, np.int32)
            a[:nact] = np.asarray(act, np.int32)[:nact]
            self.act_doors[i] = torch.as_tensor(a, device=self.dev)

    def close(self):
        pass
