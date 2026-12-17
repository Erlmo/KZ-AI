"""精简版 GPU PPO：替代 Stable-Baselines3，用于在 KZ 地图上大规模训练。

和 SB3 版的区别：
  - 缓冲区预分配在 GPU 上，C++ 每步把 1024 个环境的观测写进同一块内存，整批搬到 GPU 推理
  - 局结束的处理全部向量化，没有逐环境的 Python 循环
  - 观测归一化（滑动均值/方差）、回报尺度归一化
  - 模仿学习：训练开始前先拟合高手录像（行为克隆），PPO 过程中保留一个逐渐减弱的"贴近高手"辅助损失
  - 价值网络预热：开头几轮只训练价值网络，避免把模仿来的策略冲掉
日志、直播数据（viewer/map_live.json、map_eval.json）的格式与 train_map.py 相同。

用法：python ppo.py --steps 500e6 --out runs/ppo1
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

from bc import build_dataset, pitch_targets
from kzsim import ACT_DIM, MAP_OBS_DIM, Params, Sim
from mapenv import MAP_NAME, Course, run_from_start
from train_map import LIVE_DIR, write_course_file, write_json

BC_WEIGHTS = torch.tensor([3.0, 1.0, 1.0, 2.0, 2.0, 2.0])  # 转角、跳、蹲、开枪更重要


def os_path_name(p):
    return os.path.splitext(os.path.basename(p))[0]


class RunningNorm(nn.Module):
    """观测归一化：滑动均值/方差（并行 Welford）。保存在模型里，评估和回放时用同一套参数。"""

    def __init__(self, dim):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))

    @torch.no_grad()
    def update(self, x):
        bm, bv, bc = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        delta = bm - self.mean
        tot = self.count + bc
        new_var = (self.var * self.count + bv * bc + delta ** 2 * self.count * bc / tot) / tot
        # 一律原地更新：CUDA Graph 记录的是张量地址，换成新张量会让图一直读旧值
        self.mean += delta * bc / tot
        self.var.copy_(new_var)
        self.count.copy_(tot)

    def forward(self, x):
        # 方差几乎为 0 的维度（旧模型里恒定的输入，如第 9 维）按标准差 0.1 算，新出现的值不会爆到 ±10
        std = torch.where(self.var < 1e-6, torch.full_like(self.var, 0.1), torch.sqrt(self.var + 1e-8))
        return ((x - self.mean) / std).clamp(-10, 10)


def mlp(i, o, h):
    return nn.Sequential(nn.Linear(i, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, o))


def pad_act(a):
    """旧的 5 维动作数据（没有开枪）补第 6 维 = -1（不开枪）。"""
    a = np.asarray(a, np.float32)
    if a.shape[1] < ACT_DIM:
        a = np.concatenate([a, -np.ones((len(a), ACT_DIM - a.shape[1]), np.float32)], axis=1)
    return a


def pad_opt_state(opt):
    """优化器状态的形状和参数对不上（动作维度扩展过）时，按参数形状补 0。"""
    for g in opt.param_groups:
        for p in g["params"]:
            st = opt.state.get(p, {})
            for k, v in list(st.items()):
                if torch.is_tensor(v) and v.dim() == p.dim() and v.shape != p.shape:
                    nv = torch.zeros_like(p)
                    nv[tuple(slice(0, n) for n in v.shape)] = v
                    st[k] = nv


class Agent(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=256, log_std=-1.0):
        super().__init__()
        self.norm = RunningNorm(obs_dim)
        self.actor = mlp(obs_dim, act_dim, hidden)
        self.critic = mlp(obs_dim, 1, hidden)
        self.log_std = nn.Parameter(torch.full((act_dim,), log_std))
        nn.init.orthogonal_(self.actor[-1].weight, 0.01)
        nn.init.zeros_(self.actor[-1].bias)
        # 俯视（俯仰角）：不影响移动物理（引擎算移动时会去掉视角的上下分量），奖励学不到，
        # 所以不参与 PPO，只用高手录像监督。输出 tanh × PITCH_MAX 度，向下为正
        self.pitch = mlp(obs_dim, 1, 64)

    PITCH_MAX = 89.0

    def pitch_deg(self, x_norm):
        return torch.tanh(self.pitch(x_norm).squeeze(-1)) * self.PITCH_MAX

    def main_parameters(self):
        """PPO 优化的参数（不含俯视头），顺序和旧检查点的优化器状态一致。"""
        return [p for n, p in self.named_parameters() if not n.startswith("pitch.")]

    def load_compat(self, sd):
        """加载检查点；旧检查点没有俯视头时保留随机初始化，返回是否缺俯视头。
        旧检查点只有 5 维动作（没有开枪）时，补上第 6 维：权重 0、偏置 -1（默认不开枪），探索幅度 log_std = -1。"""
        sd = dict(sd)
        n_in = self.actor[0].in_features
        if sd["actor.0.weight"].shape[1] < n_in:   # 旧检查点观测维度少：新加的输入权重为 0，归一化均值 0 方差 1
            k = n_in - sd["actor.0.weight"].shape[1]
            for name in ("actor.0.weight", "critic.0.weight", "pitch.0.weight"):
                if name in sd:
                    sd[name] = torch.cat([sd[name], sd[name].new_zeros(sd[name].shape[0], k)], 1)
            sd["norm.mean"] = torch.cat([sd["norm.mean"], sd["norm.mean"].new_zeros(k)])
            sd["norm.var"] = torch.cat([sd["norm.var"], sd["norm.var"].new_ones(k)])
            print(f"旧检查点 {n_in - k} 维观测 → 补到 {n_in} 维（新加的输入权重为 0）")
        w = sd.get("actor.4.weight")
        n_new = self.actor[-1].out_features
        if w is not None and w.shape[0] < n_new:
            k = n_new - w.shape[0]
            sd["actor.4.weight"] = torch.cat([w, w.new_zeros(k, w.shape[1])])
            sd["actor.4.bias"] = torch.cat([sd["actor.4.bias"], sd["actor.4.bias"].new_full((k,), -1.0)])
            sd["log_std"] = torch.cat([sd["log_std"], sd["log_std"].new_full((k,), -1.0)])
            print(f"旧检查点 {w.shape[0]} 维动作 → 补到 {n_new} 维（新加的开枪默认不按）")
        missing, unexpected = self.load_state_dict(sd, strict=False)
        bad = [m for m in missing if not m.startswith("pitch.")]
        if bad or unexpected:
            raise RuntimeError(f"检查点不匹配：缺 {bad}，多 {unexpected}")
        return bool(missing)

    @torch.no_grad()
    def pitch_from_obs(self, obs_np):
        dev = self.log_std.device
        x = self.norm(torch.as_tensor(obs_np, dtype=torch.float32, device=dev))
        return self.pitch_deg(x).cpu().numpy()

    def dist(self, x):
        return torch.distributions.Normal(self.actor(x), self.log_std.exp())

    def value(self, x):
        return self.critic(x).squeeze(-1)

    @torch.no_grad()
    def act_deterministic(self, obs_np):
        dev = self.log_std.device
        x = self.norm(torch.as_tensor(obs_np, dtype=torch.float32, device=dev))
        return self.actor(x).clamp(-1, 1).cpu().numpy()


class GraphedPolicy:
    """把一次采样推理（归一化 → 策略采样 → 对数概率 → 价值）录成 CUDA Graph，每步只发起一次显卡调用。

    Windows 上小模型推理的主要开销是十几次显卡指令的发起和同步，而不是计算本身；
    录成图后每步推理从约 2.2ms 降到约 1ms。参数、归一化统计量都是原地更新的，图会读到最新值。
    """
    LOG2PI = math.log(2 * math.pi)

    def __init__(self, agent, n, obs_dim, act_dim):
        self.agent = agent
        dev = agent.log_std.device
        self.inp = torch.zeros(n, obs_dim, device=dev)
        self.host_in = torch.zeros(n, obs_dim).pin_memory()
        self.host_act = torch.zeros(n, act_dim).pin_memory()

        def fwd():
            x = agent.norm(self.inp)
            mu = agent.actor(x)
            std = agent.log_std.exp()
            a = mu + std * torch.randn_like(mu)
            lp = (-0.5 * ((a - mu) / std) ** 2 - agent.log_std - 0.5 * self.LOG2PI).sum(-1)
            return x, a, lp, agent.value(x)

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.no_grad(), torch.cuda.stream(s):
            for _ in range(3):
                fwd()
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(self.graph):
            self.x, self.a, self.lp, self.v = fwd()

    def launch(self, obs_np):
        """异步：拷入观测、回放图、把动作拷回内存。返回后 GPU 还在算，调用 wait() 拿结果。"""
        self.host_in.numpy()[:] = obs_np
        self.inp.copy_(self.host_in, non_blocking=True)
        self.graph.replay()
        self.host_act.copy_(self.a.clamp(-1, 1), non_blocking=True)
        self.event = torch.cuda.Event()
        self.event.record()

    def wait(self):
        self.event.synchronize()
        return self.host_act.numpy()


def _no_power_throttle():
    """Windows 笔记本（大小核）：后台进程会被系统节能限速、挪到能效核上，训练速度忽高忽低（147k → 78k 步/秒）。
    只对本进程关掉节能限速，并把优先级调到"高于正常"。不改任何系统设置。"""
    if os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes

    class _PPT(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE   # 64 位上默认按 int 返回会截断句柄
        k32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        h = k32.GetCurrentProcess()
        st = _PPT(1, 0x1, 0)   # PROCESS_POWER_THROTTLING_EXECUTION_SPEED，状态 0 = 不限速
        ok = k32.SetProcessInformation(h, 4, ctypes.byref(st), ctypes.sizeof(st))   # 4 = ProcessPowerThrottling
        k32.SetPriorityClass(h, 0x8000)   # ABOVE_NORMAL_PRIORITY_CLASS
        print("已关闭本进程的节能限速，优先级：高于正常" if ok else "关闭节能限速失败（不影响训练）")
    except Exception as e:
        print("关闭节能限速失败（不影响训练）：", e)


def jitter_starts(st, spec, course, seed=0):
    """给开局状态加随机扰动（位置、速度大小和方向、视角），扰动后卡进墙里的恢复原状。

    开局列：x y z vx vy vz yaw onground fuser2 oldjump route_idx ducked
    """
    dpos, dspeed, dang = (float(v) for v in spec.split(","))
    rng = np.random.default_rng(seed)
    out = st.copy()
    n = len(out)
    out[:, 0] += rng.uniform(-dpos, dpos, n)
    out[:, 1] += rng.uniform(-dpos, dpos, n)
    scale = rng.uniform(1 - dspeed, 1 + dspeed, n)
    rot = np.radians(rng.uniform(-dang * 0.6, dang * 0.6, n))
    vx, vy = out[:, 3].copy(), out[:, 4].copy()
    out[:, 3] = (vx * np.cos(rot) - vy * np.sin(rot)) * scale
    out[:, 4] = (vx * np.sin(rot) + vy * np.cos(rot)) * scale
    out[:, 6] += np.radians(rng.uniform(-dang, dang, n))
    probe = Sim(1, Params())
    probe.load_map(course.md)
    bad = 0
    for i in range(n):
        probe.set_state(usehull=float(out[i, 11] > 0.5))
        p = out[i, :3]
        if probe.trace(p, p)["startsolid"]:
            out[i] = st[i]
            bad += 1
    probe.close()
    return out


def bc_loss(agent, X, Y, w=None):
    m = agent.actor(agent.norm(X))
    return ((m - Y) ** 2 * (BC_WEIGHTS if w is None else w).to(X.device)).mean()


BC_NO_ATTACK = BC_WEIGHTS * torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 0.0])  # 老数据没有开枪记录：这一维不约束


def main():
    if os.environ.get("KZ_TF32", "1") not in ("", "0"):
        # 矩阵乘法用 TF32 张量核心（30 系以上显卡；精度约 3 位有效数字，对强化学习够用）：大网络的更新快几倍
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print("矩阵乘法：TF32 张量核心")
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=float, default=500e6)
    ap.add_argument("--envs", type=int, default=int(os.environ.get("KZ_ENVS", "16384")))  # 云机核多：KZ_ENVS 调大
    ap.add_argument("--horizon", type=int, default=128, help="每轮每个环境收集多少步")
    ap.add_argument("--minibatch", type=int, default=int(os.environ.get("KZ_MINIBATCH", "65536")))
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--ep-frames", type=int, default=1000)
    ap.add_argument("--bc-pretrain", type=int, default=150, help="开训前行为克隆多少轮（0 = 不用录像）")
    ap.add_argument("--bc-coef", type=float, default=1.0, help="PPO 中模仿损失的初始权重")
    ap.add_argument("--bc-resume", type=int, default=0, help="接着旧模型训练时（如换地图），先照本图录像模仿多少轮（0 = 不做）")
    ap.add_argument("--bc-decay", type=float, default=200e6, help="模仿损失在多少步内线性降到 0")
    ap.add_argument("--teacher-bc", default="",
                    help="老师示范数据（蒸馏时存的 npz，含 obs/act），逗号分隔的通配符；PPO 每次更新都加一项"
                         "'动作别离老师太远'的损失（不衰减），防止从蒸馏底座起练时打法跑偏")
    ap.add_argument("--teacher-bc-coef", type=float, default=0.5)
    ap.add_argument("--freeze-norm", action="store_true",
                    help="不更新观测归一化统计（多图底座在单张图上练时，统计会往这张图漂，别的图的输入就变了）")
    ap.add_argument("--pitch-lam", type=float, default=20.0, help="俯视头平滑：相邻帧俯仰角差²的权重（按 度² 算，0 = 关）")
    ap.add_argument("--pitch-acc", type=float, default=60.0, help="俯视头平滑：二阶差²的权重，压细碎的来回小抖")
    ap.add_argument("--critic-warmup", type=int, default=5, help="开头几轮只训练价值网络")
    ap.add_argument("--ckpt-every", type=int, default=10, help="每多少轮更新存一次检查点（独立评估进程据此评估）")
    ap.add_argument("--no-eval-worker", action="store_true", help="不自动启动独立评估进程")
    ap.add_argument("--lock-clocks", default="",
                    help="训练期间锁定显卡核心频率，如 1500,2100（需要管理员权限；训练结束自动恢复）。"
                         "笔记本显卡在训练时利用率低，会被驱动按'空闲'降到几百 MHz，拖慢 2–3 倍")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="runs/ppo1")
    ap.add_argument("--resume", default="")
    ap.add_argument("--focus", default="",
                    help="区域专项训练：路线进度百分比区间，如 '0-2,52.5-55'。这些区间的录像帧会被加权作为开局")
    ap.add_argument("--focus-frac", type=float, default=0.6, help="从专项区间开局的比例（其余从全图随机开局，防止遗忘）")
    ap.add_argument("--reset-noise", type=float, default=0.0,
                    help="续训时把探索噪声（动作标准差）重置成这个值，如 0.15。训练后期噪声会降得很低，AI 几乎不再尝试新动作")
    ap.add_argument("--focus-event-weight", type=float, default=1.0,
                    help="专项模仿里，高手按跳/按蹲的帧被抽到的权重倍数。这些动作往往只持续一两帧，平均误差会把它们抹平")
    ap.add_argument("--focus-jitter", default="",
                    help="专项开局扰动：'位置,速度比例,角度'，如 '8,0.05,5' = 位置 ±8、速度 ±5%%、视角 ±5°（速度方向 ±3°）")
    ap.add_argument("--focus-bc", type=float, default=0.5,
                    help="专项区间的模仿损失权重（不随训练衰减），让 AI 学高手在这些地方的具体动作")
    ap.add_argument("--segment", default="",
                    help="单段特训：'开局起-止,目标'（路线进度百分比），如 '56.5-58.3,59.7'。"
                         "只从开局区间开局，到达目标进度且高度够了就判过关并结束这一局（不跑全图）")
    ap.add_argument("--seg-copies", type=int, default=8, help="单段特训：开局帧复制几份（复制的加 --focus-jitter 扰动）")
    ap.add_argument("--seg-bonus", type=float, default=5.0, help="单段特训：过关奖励")
    ap.add_argument("--seg-speed", type=float, default=0.005,
                    help="单段特训：段内速度参考奖励权重（每帧，水平速度每偏离高手 100 扣这么多，最多扣这么多）")
    ap.add_argument("--seg-ref-other", action="store_true",
                    help="单段特训的速度参考用 --best-of 那份录像（如世界纪录），而不是主录像")
    ap.add_argument("--ground-penalty", type=float, default=0.0,
                    help="落地停留惩罚：连续在地上第 3 帧起，每帧扣这么多（逼 AI 落地马上起跳、连跳）")
    ap.add_argument("--ground-free", default="",
                    help="这些路段不扣落地停留分（要在地上助跑加速、等跳跃体力恢复再满高度起跳的长跳）："
                         "'auto' = 自动取高手录像里连续在地上 ≥ 40 帧的路段；或写进度百分比 '4.5-5.6,6.3-7.5'")
    ap.add_argument("--ground-force", default="",
                    help="和 --ground-free auto 一起用：这些录像时间段（秒，如 '13-21,36-42'）里高手的助跑段不免扣，"
                         "逼 AI 连跳过去（需要高跳的地方自己用蹲跳攒体力）")
    ap.add_argument("--seg-zcoef", type=float, default=0.0, help="单段特训：高度跟随扣分（和高手同一路线点高度差超过 8 开始扣，每帧最多扣这么多）")
    ap.add_argument("--seg-stall", type=int, default=80, help="单段特训：多少帧没进展算卡住（全图默认 150）")
    ap.add_argument("--seg-speed-min", type=float, default=0.0,
                    help="单段特训速度参考的下限（如 250：上楼梯也要像 goldbhop 那样带速连跳，不照录像停下来）")
    ap.add_argument("--seg-chain", type=int, default=0, help="和 --seg-stops 一起用：到站给奖励后不结束，接着练到再下一站（练从自己停下的状态出发），一局最多 --seg-frames 帧")
    ap.add_argument("--seg-stops", type=float, default=0.0, help="停顿点模式（站稳速度上限，如 60）：开局放在高手每次站住的位置，目标 = 下一个站住点且站稳；段段独立，一个模型同时练（只支持显卡模拟）")
    ap.add_argument("--seg-window", type=float, default=0.0, help="单段特训窗口模式（%%）：每局目标 = 开局进度 + 这么多，开局区间可以很长，一个模型同时练整段（只支持显卡模拟）")
    ap.add_argument("--seg-frames", type=int, default=700, help="单段特训：每局最多多少帧（按超时处理，用价值补后续回报）")
    ap.add_argument("--seg-zmargin", type=float, default=40.0, help="单段特训：过关要求高度 ≥ 高手在目标处的高度减这么多")
    ap.add_argument("--offroute", default="",
                    help="偏离路线判定：'帧数,高度差'，如 '30,40' = 连续 0.3 秒比路线附近最低点低 40 以上就按掉坑结束。"
                         "有些下层没有传送，掉下去还能沿下层拿进度奖励，失误要几秒后撞墙才体现")
    ap.add_argument("--smooth-yaw", type=float, default=0.0,
                    help="视角平滑惩罚：每帧扣 系数 × (这帧转角 - 上帧转角)²（单位度）。0.001 时差 3° 扣 0.009，约为正常前进奖励的 1/3")
    ap.add_argument("--turn-cap", type=float, default=0.0,
                    help="持续转向上限（度/帧，约 25 帧滑动平均，带方向）：超过的部分按 --turn-penalty 扣分。"
                         "WR 99%% 时间在 2.8 以内；防止原地猛转圈（小跳会清零每跳计数，管不到）")
    ap.add_argument("--turn-free", default="",
                    help="这些路段不扣持续转向分（录像里高手本身就要急转的弯）：'auto' = 自动取录像 25 帧平均转速超过 --turn-cap 的路段"
                         "（前放 40、后放 150 单位，因为转向滑动平均要过一会儿才降下来）；或写进度百分比 '32.2-32.7,74.3-75.2'")
    ap.add_argument("--climb-zones", default="",
                    help="攀岩路段（12-15 按类型给分）：这些路段里只给'超过本局最远进度'的进度分，往回退助跑不扣分（也不会来回刷分）。"
                         "'auto' = 读 runs/types/<图>_plan.json 里的攀岩跳（起点再往前放 160 单位给助跑）；或写进度百分比 '5.7-6.3,9.0-9.4'。只支持显卡模拟")
    ap.add_argument("--climb-stall", type=float, default=2.0,
                    help="攀岩路段里'卡住'判定放宽（退步助跑要时间）：> 1 = 放宽到约 2 倍（隔帧不计），≤ 1 = 不放宽")
    ap.add_argument("--land-bonus", type=float, default=0.0,
                    help="落台奖励（12-15）：攀岩跳 / 梯子跳落到录像的目标台子（route_types 的落脚范围，高差 < 24）并连站 3 帧，每个目标每局给一次这么多分。"
                         "读 runs/types/<图>_plan.json（KZ_MAP），只支持显卡模拟；建议 1")
    ap.add_argument("--ladder-zones", default="",
                    help="爬梯路段（12-15）：'auto' = 读 runs/types/<图>_plan.json 的爬梯段；在这些段里离开梯子时既不在地上、"
                         "高度又离录像出梯高度 > 48（= 中途掉梯 / 跳早太多），扣 --ladder-slip 分。只支持显卡模拟")
    ap.add_argument("--ladder-slip", type=float, default=0.5, help="中途掉梯扣分，默认 0.5")
    ap.add_argument("--door-nosink", type=float, default=-1.0,
                    help="两种方块规则混练（12-15）：这个比例的环境里 bhop 方块不沉（MpBhop 规则），其余按 KZ_DOOR_DELAY/KZ_DOOR_CARRY。"
                         "同环境变量 KZ_DOOR_NOSINK；有方块的图建议 0.5（另外设 KZ_DOOR_DELAY=0 KZ_DOOR_CARRY=1）")
    ap.add_argument("--zone", default="",
                    help="区域专项奖励：'x0,x1,y0,y1,z0,z1,落地扣分,蹲着每帧加分[,站着每帧扣分]'（z 是玩家原点高度）。"
                         "在区域内每落地一次扣分、蹲着每帧加分，且不受持续转向上限约束。用于低天花板平台蹲跳绕弯")
    ap.add_argument("--tap-zone", default="",
                    help="点蹲专项 'x0,x1,y0,y1,z0,z1,起跳x' 或 'x0,x1,y0,y1,z0,z1,ex,ey,D,Dj'（助跑+DCJ）：区域内在地上且 x<起跳x 时点蹲（刚落地那帧按蹲、下一帧松开），"
                         "空中松开蹲；x≥起跳x 的落地起跳")
    ap.add_argument("--tap-force", type=float, default=0.0, help="点蹲专项里强制照做的环境比例（0–1）")
    ap.add_argument("--wait-zone", default="",
                    help="等方块：'x0,x1,y0,y1,z0,z1,门序号'。站在这个区域的地上、这扇门还没升回原位时不许起跳"
                         "（kzbr_underground 60%%：柱子上等刚踩沉的 40 号方块升回来）")
    ap.add_argument("--wait-bc", type=float, default=1.0, help="等方块区域里跳键往不按约束的权重")
    ap.add_argument("--wait-force", type=float, default=0.3, help="等方块区域里强制不起跳的环境比例（0–1）")
    ap.add_argument("--land-center", type=float, default=0.0,
                    help="落到会沉的方块上离中心越近加分（正中 +这么多；压边 0）。带噪声容易掉的窄方块靠它留余量")
    ap.add_argument("--wait-go", type=float, default=0.0,
                    help="方块升回来后还在柱子上时，前进 + 起跳的约束权重（0 = 不用：会让 AI 把开局原地站着也学成马上起跳）")
    ap.add_argument("--tap-bc", type=float, default=0.0, help="点蹲专项区域内跳/蹲两个键的模仿权重")
    ap.add_argument("--attack-bc", type=float, default=1.0,
                    help="开枪键单独模仿录像（全程，一半样本取高手按开枪的帧），地图上没有可打碎物体时不用")
    ap.add_argument("--aim-dist", type=float, default=400.0,
                    help="AI 自己的状态里，开枪能打中这么近的没碎玻璃时，开枪键往按下约束（权重同 --attack-bc）；0 = 不用")
    ap.add_argument("--no-start-box", default="",
                    help="这些区域不开局：'x0,x1,y0,y1,z0,z1'，多个用分号隔开")
    ap.add_argument("--stall-frames", type=int, default=-1, help="全图训练：多少帧没进展算卡住（-1 = 按地图，kzsim.STALL_FRAMES）")
    ap.add_argument("--shot-penalty", type=float, default=0.01, help="每开一枪扣的奖励")
    ap.add_argument("--zone-force-duck", type=float, default=0.0,
                    help="在 --zone 区域内强制按住蹲的环境比例（0–1）：让 AI 先学会蹲着时怎么走，"
                         "否则它一蹲就掉坑、永远学不到蹲跳")
    ap.add_argument("--zone-duck-bc", type=float, default=0.0,
                    help="区域内教 AI 自己按住蹲（蹲键均值往 +1 拉）的损失权重")
    ap.add_argument("--turn-penalty", type=float, default=0.1, help="持续转向每超上限 1°/帧，每帧扣这么多")
    ap.add_argument("--strafe-penalty", type=float, default=0.0,
                    help="每跳左右换向超过 --max-strafes 次后，每多换一次扣这么多（如 0.05，约一帧半的前进奖励）")
    ap.add_argument("--max-strafes", type=int, default=4, help="每跳允许的左右换向次数（4 = 左右交替摆 5 下）")
    ap.add_argument("--min-sway", type=float, default=0.0,
                    help="每下左右摆动至少转多少度（腾空时，需要同时开 --strafe-penalty），小了按差多少扣分")
    ap.add_argument("--sway-penalty", type=float, default=0.05, help="摆幅不够时，每差 10° 扣这么多")
    ap.add_argument("--time-penalty", type=float, default=0.0,
                    help="每帧扣的时间分，鼓励更快跑完。进度奖励约每帧 0.025–0.03（250–300 单位/秒），"
                         "建议 0.003–0.006；太大会让 AI 冒险，掉坑变多")
    ap.add_argument("--extra-starts", default="",
                    help="额外开局（.npy，由 make_fail_starts.py 生成：AI 自己掉坑前 0.5–2 秒的状态）")
    ap.add_argument("--extra-frac", type=float, default=0.3, help="额外开局在所有开局中的比例")
    ap.add_argument("--no-start-pct", default="",
                    help="这些进度区间（如 '31.7-32.75'）里不开局：开局时方块全部复位成升起，"
                         "而正常跑到这里时前面踩过的方块已经沉了（dyd_bhop 32.5%% 绕回来落在刚踩沉的方块上）")
    ap.add_argument("--route-dev", default="",
                    help="'起-止,系数,免罚' 进度区间里离参考路线（同进度的路线点）水平超过 免罚 单位的部分，每 100 单位每帧扣 系数（只 GPU 模拟）。"
                         "dyd_bhop 方块环：模型抄内道早到，方块还没升回来")
    ap.add_argument("--chain-starts", default="", help="接力搜索路线上的开局（.npy，make_chain_starts.py 生成；逗号分隔多个）")
    ap.add_argument("--chain-frac", type=float, default=0.4, help="接力搜索开局在所有开局中的比例")
    ap.add_argument("--jump-penalty", type=float, default=0.0, help="每跳按跳跃键超过 --max-jump-presses 次后，每多按一次扣多少")
    ap.add_argument("--max-jump-presses", type=int, default=4)
    ap.add_argument("--best-of", default="",
                    help="分段取长：另一份高手录像（.dem）。两份按每 5%% 路段比快慢，专项模仿每段只用更快那位的动作，"
                         "两份录像的状态都当开局。需要配合 --focus-bc（权重）使用")
    args = ap.parse_args()

    dev = torch.device(args.device)
    torch.set_num_threads(int(os.environ.get("KZ_TORCH_THREADS", "4")))  # 云机：和模拟器共用 OpenMP 线程池，要调大
    _no_power_throttle()
    if args.lock_clocks:
        import atexit
        import subprocess
        r = subprocess.run(["nvidia-smi", "-lgc", args.lock_clocks], capture_output=True, text=True)
        print("锁定显卡频率", args.lock_clocks, "MHz：", (r.stdout or r.stderr).strip())
        if r.returncode == 0:
            # 正常结束或 Ctrl+C 时恢复；如果进程被强制杀掉，需要手动运行 nvidia-smi -rgc
            atexit.register(lambda: print("恢复显卡默认频率：", subprocess.run(
                ["nvidia-smi", "-rgc"], capture_output=True, text=True).stdout.strip()))
    os.makedirs(args.out, exist_ok=True)
    course = Course()
    print(course.summary())
    N, T = args.envs, args.horizon

    # 区域专项训练：把专项区间里的开局帧复制多份，让它们被抽中的概率达到 focus_frac（C++ 里是均匀抽取）
    starts = course.starts
    focus_ranges = []
    if args.focus:
        focus_ranges = [tuple(float(v) / 100 * course.length for v in r.split("-")) for r in args.focus.split(",")]
        in_focus = np.zeros(len(course.start_s), bool)
        for lo, hi in focus_ranges:
            in_focus |= (course.start_s >= lo) & (course.start_s <= hi)
        nf, nr = int(in_focus.sum()), int((~in_focus).sum())
        rep = max(1, int(round(args.focus_frac / max(1e-6, 1 - args.focus_frac) * nr / max(1, nf))))
        copies = [course.starts[in_focus].copy() for _ in range(rep - 1)]
        if args.focus_jitter and copies:
            copies = [jitter_starts(c_, args.focus_jitter, course, seed=k) for k, c_ in enumerate(copies)]
        starts = np.concatenate([course.starts] + copies)
        share = nf * rep / (nf * rep + nr)
        print(f"专项区间 {args.focus}%：{nf} 个录像开局帧，复制 {rep} 份，开局中占 {share * 100:.0f}%"
              + (f"，复制的开局加扰动 {args.focus_jitter}" if args.focus_jitter else ""))

    # 单段特训：开局只用区间内的录像帧（原样 1 份 + 扰动 seg_copies-1 份），到达目标就结束
    seg = None
    if args.segment:
        if args.focus:
            raise SystemExit("--segment 和 --focus 不能同时用")
        rng_txt, goal_txt = args.segment.split(",")
        lo, hi = (float(v) / 100 * course.length for v in rng_txt.split("-"))
        goal_s = float(goal_txt) / 100 * course.length
        m = (course.start_s >= lo) & (course.start_s <= hi)
        if not m.any():
            raise SystemExit(f"开局区间 {rng_txt}% 里没有可用的录像开局帧")
        base = course.starts[m]
        copies = [base.copy() for _ in range(max(0, args.seg_copies - 1))]
        if args.focus_jitter and copies:
            copies = [jitter_starts(c_, args.focus_jitter, course, seed=k) for k, c_ in enumerate(copies)]
        starts = np.concatenate([base] + copies)
        kg = int(np.searchsorted(course.demo_s, goal_s))
        goal_z = float(course.D["org"][course.k0 + kg][2]) - args.seg_zmargin
        seg = dict(goal_s=goal_s, goal_z=goal_z, bonus=args.seg_bonus, lo_s=lo, hi_s=goal_s,
                   speed_coef=args.seg_speed, stall_frames=args.seg_stall, max_frames=args.seg_frames,
                   ref_speed=np.maximum(course.route_speed, args.seg_speed_min).astype(np.float32))
        if args.seg_stops > 0:
            # 高手站住（水平速 < 30、竖直速 0，连续 ≥ 3 帧）的位置：既当开局，也当下一段的目标
            v_ = course.D["vel"][course.k0:course.k1]; hs_ = np.hypot(v_[:, 0], v_[:, 1])
            still_ = (hs_ < 30) & (np.abs(v_[:, 2]) < 1)
            runs_, j_ = [], 0
            while j_ < len(still_):
                if still_[j_]:
                    e_ = j_
                    while e_ < len(still_) and still_[e_]: e_ += 1
                    if e_ - j_ >= 3: runs_.append((j_, e_))
                    j_ = e_
                else: j_ += 1
            ds_ = course.demo_s
            stops_ = np.unique(np.array([ds_[min((a_ + b_) // 2, len(ds_) - 1)] for a_, b_ in runs_], np.float32))
            fr_ = np.asarray(course.start_frames) - course.k0
            ms_ = np.zeros(len(fr_), bool)
            for a_, b_ in runs_:
                ms_ |= (fr_ >= a_) & (fr_ < b_)
            ms_ &= (course.start_s >= lo) & (course.start_s <= hi)
            base_ = course.starts[ms_]
            cps_ = [jitter_starts(base_.copy(), args.focus_jitter, course, seed=50 + k) if args.focus_jitter else base_.copy() for k in range(max(0, args.seg_copies - 1))]
            starts = np.concatenate([base_] + cps_)
            seg.update(window=1.0, stops=stops_, stop_speed=args.seg_stops, goal_z=args.seg_zmargin, hi_s=goal_s, chain=args.seg_chain)
            print(f"停顿点模式：录像共 {len(stops_)} 个站住点；区间内站住开局帧 {int(ms_.sum())} 个 × {len(cps_) + 1} 份；"
                  f"每局目标 = 下一个站住点且水平速 < {args.seg_stops:.0f}")
        elif args.seg_window > 0:
            seg.update(window=args.seg_window / 100 * course.length, goal_z=args.seg_zmargin, hi_s=goal_s)
            print(f"窗口模式：每局从开局处再推进 {args.seg_window}% 且高度 ≥ 目标处路线高度 - {args.seg_zmargin:.0f} 算过关")
        # 专项模仿：开局区间到目标这一段的高手动作
        focus_ranges = [(lo, goal_s)]
        print(f"单段特训：从 {rng_txt}%（录像 {(course.start_frames[np.flatnonzero(m)[0]] - course.k0) / 100:.2f}–"
              f"{(course.start_frames[np.flatnonzero(m)[-1]] - course.k0) / 100:.2f} 秒，{int(m.sum())} 个开局帧 × {len(copies) + 1} 份）"
              f"开局，到 {goal_txt}%（录像 {kg / 100:.2f} 秒）且高度 ≥ {goal_z:.0f} 算过关；"
              f"每局最多 {args.seg_frames / 100:.1f} 秒，{args.seg_stall / 100:.1f} 秒没进展算卡住，速度参考权重 {args.seg_speed}")

    # 分段取长：另一份录像的开局也加进来
    bo = None
    if args.best_of:
        from bestof import best_of
        bo = best_of(course, args.best_of)
        st2 = bo["starts2"]
        if focus_ranges:  # 只加专项区间里的开局（其他路段 AI 自己更快，不用另一位高手的状态去干扰）
            keep2 = np.zeros(len(st2), bool)
            for lo, hi in focus_ranges:
                keep2 |= (bo["start_s2"] >= lo) & (bo["start_s2"] <= hi)
            st2 = st2[keep2]
            bo["starts2"] = st2
        if seg is not None and len(st2):
            # 单段特训：另一份录像的开局和主录像一样复制 seg_copies 份（复制的加扰动），不然占比太小
            cps = [st2.copy() for _ in range(max(0, args.seg_copies - 1))]
            if args.focus_jitter and cps:
                cps = [jitter_starts(c_, args.focus_jitter, course, seed=100 + k) for k, c_ in enumerate(cps)]
            st2 = np.concatenate([st2] + cps)
        import functools as _ft; from kzsim import pad_starts as _ps0; _ps0 = _ft.partial(_ps0, force=True)
        starts = np.concatenate([_ps0(starts), _ps0(st2)])
        if seg is not None and args.seg_ref_other:
            # 单段特训的速度参考换成另一份录像（如世界纪录）：它每一帧的水平速度，按投影到主路线上的进度插值到每个路线点
            o_ = bo["other"]
            hs2 = np.hypot(o_.D["vel"][o_.k0:o_.k1 + 1, 0], o_.D["vel"][o_.k0:o_.k1 + 1, 1])
            s2 = np.maximum.accumulate(bo["s2"])
            seg["ref_speed"] = np.interp(course.route[:, 3], s2, hs2).astype(np.float32)
            a_, b_ = np.searchsorted(course.route[:, 3], [seg["lo_s"], seg["goal_s"]])
            print(f"单段特训速度参考改用 {os_path_name(args.best_of)}：段内平均 {seg['ref_speed'][a_:b_].mean():.0f}"
                  f"（主录像 {course.route_speed[a_:b_].mean():.0f}）")
        print(f"分段取长（在两人状态接近处切段，共 {len(bo['winner'])} 段）：主录像快 {int((bo['winner'] == 0).sum())} 段，"
              f"{os_path_name(args.best_of)} 快 {int(bo['winner'].sum())} 段；加入它的 {len(bo['starts2'])} 个开局")
        print("  各段起点%:用时（主/另一份）：" + " ".join(
            f"{b0 / course.length * 100:.1f}:{a:.2f}/{b:.2f}{'*' if w else ''}"
            for b0, a, b, w in zip(bo["bounds"][:-1], bo["d1"], bo["d2"], bo["winner"])))

    # 失败前状态开局：按比例复制进开局表（C++ 里均匀抽取）
    if args.extra_starts:
        ex = np.load(args.extra_starts).astype(np.float32)
        # 自检：开局位置必须在所记路线点附近，否则"前方路线点"观测全错，会把观测归一化统计搅乱、把模型练坏
        ri = np.clip(ex[:, 10].astype(int), 0, len(course.route) - 1)
        off = np.linalg.norm(ex[:, :3] - course.route[ri, :3], axis=1) > 150
        if off.mean() > 0.05:
            raise SystemExit(f"额外开局里 {off.mean() * 100:.0f}% 的位置和路线点对不上，拒绝训练")
        ex = ex[~off]
        want = int(round(args.extra_frac / max(1e-6, 1 - args.extra_frac) * len(starts)))  # 达到目标比例需要的个数
        if want < len(ex):  # 收集到的比需要的多：随机抽一部分，不能让它们占比超标
            ex = ex[np.random.default_rng(0).choice(len(ex), max(1, want), replace=False)]
            rep = 1
        else:
            rep = max(1, int(round(want / max(1, len(ex)))))
        import functools as _ft; from kzsim import pad_starts as _ps0; _ps0 = _ft.partial(_ps0, force=True)
        starts = np.concatenate([_ps0(starts)] + [_ps0(ex)] * rep)
        print(f"失败前状态开局：{len(ex)} 个（{args.extra_starts}），复制 {rep} 份，开局中占 "
              f"{len(ex) * rep / len(starts) * 100:.0f}%")

    if args.chain_starts:
        import functools as _ft; from kzsim import pad_starts as _ps0; _ps0 = _ft.partial(_ps0, force=True)
        cs = np.concatenate([_ps0(np.load(f).astype(np.float32)) for f in args.chain_starts.split(",")])
        ri = np.clip(cs[:, 10].astype(int), 0, len(course.route) - 1)
        cs = cs[np.linalg.norm(cs[:, :3] - course.route[ri, :3], axis=1) <= 150]
        rep = max(1, int(round(args.chain_frac / max(1e-6, 1 - args.chain_frac) * len(starts) / max(1, len(cs)))))
        starts = np.concatenate([_ps0(starts)] + [cs] * rep)
        print(f"接力搜索开局：{len(cs)} 个，复制 {rep} 份，开局中占 {len(cs) * rep / len(starts) * 100:.0f}%")

    if args.no_start_pct:
        ri_ = np.clip(starts[:, 10].astype(int), 0, len(course.route) - 1)
        pc_ = course.route[ri_, 3] / course.length * 100
        bad_ = np.zeros(len(starts), bool)
        for r_ in args.no_start_pct.split(","):
            l_, h_ = map(float, r_.split("-")); bad_ |= (pc_ >= l_) & (pc_ <= h_)
        starts = starts[~bad_]
        print(f"不开局区间 {args.no_start_pct}%：去掉 {int(bad_.sum())} 个开局，剩 {len(starts)}")

    if args.no_start_box:
        # 这些区域里不开局：开局时所有方块都复位成升起，在这里开局会教错（例如 kzbr_underground 59.5% 的柱子上
        # 必须等刚踩沉的方块升回来，从柱子开局时方块总是升着的，AI 就学成"落地马上跳"）
        bad = np.zeros(len(starts), bool)
        for bx in args.no_start_box.split(";"):
            b = [float(v) for v in bx.split(",")]
            bad |= ((starts[:, 0] >= b[0]) & (starts[:, 0] <= b[1]) & (starts[:, 1] >= b[2]) & (starts[:, 1] <= b[3])
                    & (starts[:, 2] >= b[4]) & (starts[:, 2] <= b[5]))
        starts = starts[~bad]
        print(f"不开局区域：去掉 {int(bad.sum())} 个开局，剩 {len(starts)} 个")

    # 两组环境（各 N/2）：显卡推理一组的同时，CPU 在另一个线程模拟另一组（ctypes 调用会释放 Python 全局锁）
    # KZ_GPU_SIM=1：改用显卡模拟（kzsim_gpu.GpuSim），一组 N 个环境，数据全程留在显存
    _gpu_sim = os.environ.get("KZ_GPU_SIM", "1") not in ("", "0")
    if args.door_nosink >= 0:
        os.environ["KZ_DOOR_NOSINK"] = str(args.door_nosink)
    if float(os.environ.get("KZ_DOOR_NOSINK", "0") or 0) > 0:
        print(f"两种方块规则混练：{float(os.environ['KZ_DOOR_NOSINK']) * 100:.0f}% 的环境方块不沉，其余按 "
              f"KZ_DOOR_DELAY={os.environ.get('KZ_DOOR_DELAY', '按地图')} KZ_DOOR_CARRY={os.environ.get('KZ_DOOR_CARRY', '按地图')}")
    if (args.climb_zones or args.ladder_zones or args.land_bonus > 0) and not _gpu_sim:
        raise SystemExit("--climb-zones / --ladder-zones / --land-bonus 只支持显卡模拟（KZ_GPU_SIM=1）")
    if _gpu_sim:
        from kzsim_gpu import GpuSim, trig_mode, F as _GPU_F
        F_STALL = _GPU_F["stall"]; F_ONLAD = _GPU_F["onladder"]; F_GF = _GPU_F["ground_frames"]; F_GE = _GPU_F["groundent"]
        bad = [o for o, v in (("--zone", args.zone), ("--tap-zone", args.tap_zone), ("--wait-zone", args.wait_zone)) if v]
        if bad:
            raise SystemExit(f"KZ_GPU_SIM=1 还不支持这些选项：{bad}")
        print(f"显卡模拟：{N} 个环境（kzsim_gpu，三角函数 {trig_mode()}）")
    H = N if _gpu_sim else N // 2
    sims = []
    for k in range(1 if _gpu_sim else 2):
        s_ = (GpuSim if _gpu_sim else Sim)(H, Params(episode_frames=args.ep_frames, shot_penalty=args.shot_penalty,
                                                     stall_frames=args.stall_frames, land_center=args.land_center), seed=1 + k)
        s_.load_map(course.md)
        s_.set_route(course.route, starts)
        if seg:
            s_.set_segment(**seg)
            if args.seg_zcoef > 0:
                s_.set_segment_z(args.seg_zcoef)
        if args.offroute:
            of, om = args.offroute.split(",")
            s_.set_offroute(course.route_min_z, int(of), float(om))
        sims.append(s_)
    if args.offroute:
        print(f"偏离路线判定：连续 {int(of) / 100:.2f} 秒比路线附近最低点低 {om} 以上，按掉坑处理")
    sim = sims[0]
    _resid = os.environ.get("KZ_RESIDUAL", "0") not in ("", "0")
    agent = Agent(MAP_OBS_DIM, ACT_DIM, args.hidden, log_std=-1.6 if _resid else -1.0).to(dev)  # 残差模式：一开始就是照录像跑，探索小一点
    if _resid:
        print("录像残差模式：动作 = 录像底子 + AI 修正量（模仿目标也换成修正量）")
    opt = torch.optim.Adam(agent.main_parameters(), lr=args.lr, eps=1e-5)
    pitch_opt = torch.optim.Adam(agent.pitch.parameters(), lr=1e-3)

    # ---- 录像数据（行为克隆；俯视头一直要用，所以总是加载）
    X, Y = build_dataset(course)
    Xd, Yd = torch.tensor(X, device=dev), torch.tensor(Y, device=dev)
    Pd = torch.tensor(pitch_targets(course), device=dev)
    att_idx = None
    if args.attack_bc > 0 and len(course.md.breaks_info) > 0 and (Yd[:, 5] > 0).any():
        att_idx = torch.nonzero(Yd[:, 5] > 0).squeeze(1)
        print(f"开枪模仿：{len(course.md.breaks_info)} 个可打碎物体，录像里按开枪 {len(att_idx)} 帧，权重 {args.attack_bc}")

    def pitch_step(n=1, bs=2048, O=None, Dn=None):
        """俯视头：贴近高手俯仰角 + 平滑（相邻帧差²、二阶差²）。O/Dn：本轮收集的连续帧（已归一化的观测、结束标记），
        在 AI 自己的状态上约束平滑，模型输出本身就不抖，不需要后期滤波（见 pitch_smooth.py）。"""
        for _ in range(n):
            k = torch.randint(0, len(Xd) - 1, (bs,), device=dev)
            with torch.no_grad():
                xn, xn1 = agent.norm(Xd[k]), agent.norm(Xd[k + 1])
            p0 = agent.pitch_deg(xn)
            fit = ((p0 - Pd[k]) / Agent.PITCH_MAX).pow(2).mean()
            sm = 0.5 * (p0 - agent.pitch_deg(xn1)).pow(2).mean()
            acc = torch.zeros((), device=dev)
            if O is not None:
                t = torch.randint(0, O.shape[0] - 2, (bs,), device=dev)
                i = torch.randint(0, O.shape[1], (bs,), device=dev)
                ok = ((Dn[t, i] == 0) & (Dn[t + 1, i] == 0)).float()
                a0, a1, a2 = (agent.pitch_deg(O[t + d, i]) for d in (0, 1, 2))
                cnt = ok.sum().clamp(min=1)
                sm = sm + ((a1 - a0).pow(2) * ok).sum() / cnt
                acc = ((a2 - 2 * a1 + a0).pow(2) * ok).sum() / cnt
            loss = fit + (args.pitch_lam * sm + args.pitch_acc * acc) / Agent.PITCH_MAX ** 2
            pitch_opt.zero_grad()
            loss.backward()
            pitch_opt.step()
        return fit.item() ** 0.5 * Agent.PITCH_MAX  # 贴近高手的均方根误差（度）
    Xt = Yt = None
    if args.teacher_bc:
        import glob as _glob
        fs = sorted(f for g in args.teacher_bc.split(",") for f in _glob.glob(g))
        if not fs:
            raise SystemExit(f"--teacher-bc 没找到文件：{args.teacher_bc}")
        _o = [np.load(f)["obs"].astype(np.float32) for f in fs]   # 旧数据观测维度少：补 0
        _o = np.concatenate([np.pad(x, ((0, 0), (0, MAP_OBS_DIM - x.shape[1]))) for x in _o])
        _raw = [np.load(f)["act"] for f in fs]
        t_w = BC_NO_ATTACK if any(r.shape[1] < ACT_DIM for r in _raw) else None
        _a = np.concatenate([pad_act(r) for r in _raw]).astype(np.float32)
        Xt, Yt = torch.tensor(_o, device=dev), torch.tensor(np.clip(_a, -1, 1), device=dev)
        print(f"老师示范约束：{len(fs)} 个文件 {len(Xt) / 1e6:.2f}M 帧，权重 {args.teacher_bc_coef}（不衰减）")
    # 专项区间的录像动作（第 j 条数据对应录像第 k0+1+j 帧）
    Xf = Yf = None
    if focus_ranges and args.focus_bc > 0:
        if Xd is None:
            X, Y = build_dataset(course)
            Xd, Yd = torch.tensor(X, device=dev), torch.tensor(Y, device=dev)
        s_of = course.demo_s[1:len(Xd) + 1]
        m = np.zeros(len(Xd), bool)
        for lo, hi in focus_ranges:
            m |= (s_of >= lo) & (s_of <= hi)
        if bo is not None:  # 分段取长：主录像只留它快的路段；另一份录像只留它快的路段
            from bestof import segment_of
            m &= bo["winner"][segment_of(s_of, bo["bounds"])] == 0
            o = bo["other"]
            X2, Y2 = build_dataset(course, demo=(o.D, o.k0, o.k1, bo["s2"]))
            s2f = bo["s2"][1:len(X2) + 1]
            m2 = bo["winner"][segment_of(s2f, bo["bounds"])] == 1
            in2 = np.zeros(len(m2), bool)  # 另一份录像也只取专项区间里的帧
            for lo, hi in focus_ranges:
                in2 |= (s2f >= lo) & (s2f <= hi)
            m2 &= in2
            Xf = torch.cat([Xd[torch.from_numpy(m).to(dev)], torch.tensor(X2[m2], device=dev)])
            Yf = torch.cat([Yd[torch.from_numpy(m).to(dev)], torch.tensor(Y2[m2], device=dev)])
            print(f"分段取长模仿：主录像 {int(m.sum())} 帧 + 另一份 {int(m2.sum())} 帧")
            m = np.ones(len(Xf), bool)
        else:
            Xf, Yf = Xd[torch.from_numpy(m).to(dev)], Yd[torch.from_numpy(m).to(dev)]
        # 关键帧（按跳、按蹲）提高被抽到的概率
        event = (Yf[:, 3] > 0) | (Yf[:, 4] > 0) | (Yf[:, 5] > 0)
        wf = torch.ones(len(Yf), device=dev) + (args.focus_event_weight - 1) * event.float()
        print(f"专项模仿：{int(m.sum())} 帧高手动作，权重 {args.focus_bc}（不衰减）；"
              f"其中按跳/按蹲 {int(event.sum())} 帧，抽样权重 ×{args.focus_event_weight}")
    resume_ck = None
    if args.resume:
        resume_ck = torch.load(args.resume, map_location=dev, weights_only=False)
        no_pitch = agent.load_compat(resume_ck["agent"])
        if "opt" in resume_ck:
            opt.load_state_dict(resume_ck["opt"])
            pad_opt_state(opt)
        if "pitch_opt" in resume_ck:
            pitch_opt.load_state_dict(resume_ck["pitch_opt"])
            pad_opt_state(pitch_opt)
        if no_pitch:
            err = pitch_step(3000)
            print(f"旧检查点没有俯视头：先用录像训练 3000 步，俯仰角误差（均方根）{err:.1f}°")
        if args.reset_noise > 0:
            with torch.no_grad():
                old = agent.log_std.exp().mean().item()
                agent.log_std.fill_(math.log(args.reset_noise))
            print(f"探索噪声 {old:.3f} → {args.reset_noise}")
        print(f"从 {args.resume} 继续（已训练 {resume_ck.get('steps', 0) / 1e6:.1f}M 步）")
        if args.bc_resume > 0:
            # 换地图：接着旧模型，先照新图的高手录像模仿几轮（只动动作网络），再交给 PPO；观测归一化统计也用新图数据更新
            obs0 = torch.as_tensor(sim.map_reset(), device=dev)
            agent.norm.update(torch.cat([Xd, obs0]))
            bopt = torch.optim.Adam(agent.actor.parameters(), lr=3e-4)
            for ep in range(args.bc_resume):
                perm = torch.randperm(len(Xd), device=dev)
                for b in range(0, len(Xd), 512):
                    j = perm[b:b + 512]
                    loss = bc_loss(agent, Xd[j], Yd[j])
                    bopt.zero_grad()
                    loss.backward()
                    bopt.step()
            pitch_step(3000)
            res = run_from_start(course, agent.act_deterministic)
            print(f"换图模仿 {args.bc_resume} 轮：损失 {loss.item():.4f}；从起点自己跑：{res['reason']}，全程 {res['frac'] * 100:.1f}%")
    elif Xd is not None:
        obs0 = torch.as_tensor(sim.map_reset(), device=dev)
        agent.norm.update(torch.cat([Xd, obs0]))
        if args.bc_pretrain > 0:
            bopt = torch.optim.Adam(agent.actor.parameters(), lr=1e-3)
            for ep in range(args.bc_pretrain):
                perm = torch.randperm(len(Xd), device=dev)
                for b in range(0, len(Xd), 512):
                    j = perm[b:b + 512]
                    loss = bc_loss(agent, Xd[j], Yd[j])
                    bopt.zero_grad()
                    loss.backward()
                    bopt.step()
            pitch_step(3000)
            res = run_from_start(course, agent.act_deterministic)
            print(f"行为克隆预训练 {args.bc_pretrain} 轮：损失 {loss.item():.4f}；从起点自己跑：{res['reason']}，"
                  f"全程 {res['frac'] * 100:.1f}%")

    # ---- GPU 缓冲区
    obs_buf = torch.zeros(T, N, MAP_OBS_DIM, device=dev)
    act_buf = torch.zeros(T, N, ACT_DIM, device=dev)
    logp_buf = torch.zeros(T, N, device=dev)
    val_buf = torch.zeros(T, N, device=dev)
    rew_buf = torch.zeros(T, N, device=dev)
    done_buf = torch.zeros(T, N, device=dev)
    ret_rms = RunningNorm(1)  # 回报尺度（在 CPU 上算，避免收集数据时等显卡）
    disc_ret = np.zeros(N, np.float32)
    rew_cpu = np.zeros((T, N), np.float32)
    zmask_cpu = np.zeros((T, N), bool)  # 这一步开始时在 --zone 区域内
    amask_cpu = np.zeros((T, N), bool)
    g_amask = None
    wmask_cpu = np.zeros((T, N), bool)
    gmask_cpu = np.zeros((T, N), bool)
    tmask_cpu = np.zeros((T, N), bool); tj_cpu = np.zeros((T, N), np.float32); td_cpu = np.zeros((T, N), np.float32)
    tzone = [float(v) for v in args.tap_zone.split(",")] if args.tap_zone else None
    wzone = [float(v) for v in args.wait_zone.split(",")] if args.wait_zone else None
    if wzone:
        print(f"等方块：{args.wait_zone}，强制 {args.wait_force}，模仿 {args.wait_bc}")
    done_cpu = np.zeros((T, N), np.float32)

    obs_np = [s_.map_reset().clone() if _gpu_sim else s_.map_reset().copy() for s_ in sims]
    if _gpu_sim:
        # 开枪瞄准掩码：这一步模拟前瞄得到没碎的玻璃（和 CPU 版一样在 map_step 之前算）
        g_amask = torch.zeros(T, N, dtype=torch.bool, device=dev) if att_idx is not None and args.aim_dist > 0 else None
        pols = None
        g_obs = sims[0].mobs.clone()
        g_raw = torch.zeros(T, N, MAP_OBS_DIM, device=dev)
        g_info = torch.zeros(T, N, 3, device=dev)
        g_tval = torch.zeros(T, N, device=dev)
        g_rew = torch.zeros(T, N, device=dev)
        g_disc = torch.zeros(N, device=dev)
        g_prev_yaw = torch.zeros(N, device=dev)
        g_prev_ok = torch.zeros(N, dtype=torch.bool, device=dev)
        g_ground = torch.zeros(N, dtype=torch.int32, device=dev)
        # 风格惩罚（和 CPU 版同样的规则）：每跳换向次数/摆幅下限、每跳按跳次数
        g_last_sgn = torch.zeros(N, dtype=torch.int32, device=dev)
        g_turn_ema = torch.zeros(N, device=dev)   # 持续转向上限用：带方向的转角滑动平均
        g_rev_cnt = torch.zeros(N, dtype=torch.int32, device=dev)
        g_sway = torch.zeros(N, device=dev)
        g_jprev = torch.zeros(N, dtype=torch.bool, device=dev)
        g_jcnt = torch.zeros(N, dtype=torch.int32, device=dev)
        g_onprev = torch.zeros(N, dtype=torch.bool, device=dev)
        gf_lo_t = gf_hi_t = None
        tf_lo_t = tf_hi_t = None
        cz_lo_t = cz_hi_t = None
        land_tt = lad_tt = g_lastk = None
        g_cbest = None                                   # 攀岩路段给分用：本局最远进度
        g_cpar = torch.zeros((), dtype=torch.bool, device=dev)
        roll_graph = None
        graph_roll = dev.type == "cuda" and os.environ.get("KZ_GRAPH_ROLL", "1") not in ("", "0")
    else:
        pols = [GraphedPolicy(agent, H, MAP_OBS_DIM, ACT_DIM) for _ in range(2)] if dev.type == "cuda" else None
    if pols is None and not _gpu_sim:
        raise SystemExit("流水线收集需要 CUDA 显卡")
    write_course_file(course)
    steps, update = 0, 0
    bc_from = 0
    if resume_ck:
        steps = int(resume_ck.get("steps", 0))
        bc_from = steps if args.bc_resume > 0 else 0  # 换图模仿：模仿权重从接着训练那一刻开始衰减
        update = int(resume_ck.get("update", steps // (N * T)))  # 旧检查点没存轮数：按步数推算
        if "ret_rms" in resume_ck:
            ret_rms.load_state_dict({k: v.cpu() for k, v in resume_ck["ret_rms"].items()})
    steps0 = steps
    upd_start = update
    t0 = time.perf_counter()
    ep_prog, ep_reason = [], []
    train_stats = {}
    total_updates = int(args.steps // (N * T))
    ck_path = os.path.join(args.out, "last.pt")
    sum_path = os.path.join(args.out, "eval_summary.json")
    done_flag = os.path.join(args.out, "DONE")
    if os.path.exists(done_flag):
        os.remove(done_flag)

    # 独立评估进程：盯着 last.pt，在 CPU 上从起点跑，训练不用停下来等
    worker = None
    if not args.no_eval_worker:
        import subprocess
        import sys
        log = open(os.path.join(args.out, "eval_log.txt"), "a", encoding="utf-8")
        worker = subprocess.Popen([sys.executable, "-W", "ignore", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   "eval_worker.py"), "--run", args.out, "--hidden", str(args.hidden)],
                                  stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        print(f"已启动独立评估进程（pid {worker.pid}），日志：{os.path.join(args.out, 'eval_log.txt')}")

    def save_checkpoint():
        ck = {"agent": agent.state_dict(), "opt": opt.state_dict(), "pitch_opt": pitch_opt.state_dict(), "ret_rms": ret_rms.state_dict(),
              "args": vars(args), "steps": steps, "update": update, "train_stats": train_stats}
        tmp = ck_path + ".tmp"
        torch.save(ck, tmp)
        for _ in range(40):  # 评估进程可能正在读
            try:
                os.replace(tmp, ck_path)
                return
            except PermissionError:
                time.sleep(0.05)

    def read_summary():
        try:
            return json.load(open(sum_path, encoding="utf-8"))
        except Exception:
            return {"history": [], "last_eval": None}

    prev_yaw = [np.zeros(H, np.float32), np.zeros(H, np.float32)]  # 视角平滑惩罚用：每个环境上一帧的转角
    prev_ok = [np.zeros(H, bool), np.zeros(H, bool)]
    turn_ema = [np.zeros(H, np.float32), np.zeros(H, np.float32)]
    zone = [float(v) for v in args.zone.split(",")] if args.zone else None
    zone_prev_on = [np.ones(H, bool), np.ones(H, bool)]  # 持续转向上限用：带方向的转角滑动平均
    last_sgn = [np.zeros(H, np.int8), np.zeros(H, np.int8)]  # 每跳换向次数限制用
    rev_cnt = [np.zeros(H, np.int32), np.zeros(H, np.int32)]
    sway_acc = [np.zeros(H, np.float32), np.zeros(H, np.float32)]  # 当前这一下摆动累计转了多少度
    ground_run = [np.zeros(H, np.int32), np.zeros(H, np.int32)]  # 连续在地上的帧数
    jump_prev = [np.zeros(H, bool), np.zeros(H, bool)]  # 跳跃键按法用：上一帧是否按着跳
    jump_cnt = [np.zeros(H, np.int32), np.zeros(H, np.int32)]  # 本跳（上次起跳以来）按下跳跃键的次数
    on_prev = [np.zeros(H, bool), np.zeros(H, bool)]
    if args.jump_penalty > 0:
        print(f"跳跃键按法：每跳最多按 {args.max_jump_presses} 次（世界记录约 4 次），超过后每多按一次扣 {args.jump_penalty}")
    ground_free = []  # [(起, 止)]，路线距离
    if args.ground_free == "auto" and os.environ.get("KZ_NOTES", "1") not in ("", "0"):
        # 3D 回放里标成"录像失误 / 可以优化"的路段：高手在那里的停顿不免扣（不学他的失误）
        try:
            from notes import avoid_ranges
            nr = avoid_ranges(course, MAP_NAME)
            if nr:
                args.ground_force = ",".join([r for r in args.ground_force.split(",") if r] + [f"{t0:.2f}-{t1:.2f}" for _, _, t0, t1 in nr])
                print(f"标注的录像失误段（停顿不免扣）：" + ", ".join(f"{p0:.1f}-{p1:.1f}%" for p0, p1, _, _ in nr))
        except Exception as e:
            print(f"读标注失败（不影响训练）：{e}")
    if args.ground_free == "auto":
        og = course.D["og"][course.k0:course.k1 + 1].astype(bool)
        i = 0
        while i < len(og):
            j = i
            while j < len(og) and og[j]:
                j += 1
            forced = any(lo_ * 100 <= j and i <= hi_ * 100 for lo_, hi_ in
                         (tuple(float(v) for v in r.split("-")) for r in args.ground_force.split(",") if r))
            if j - i >= 40 and not forced:
                ds = course.demo_s
                ground_free.append((float(ds[min(i, len(ds) - 1)]) - 40.0, float(ds[min(j, len(ds) - 1)]) + 40.0))
            i = max(j, i + 1)
    elif args.ground_free:
        ground_free = [tuple(float(v) / 100 * course.length for v in r.split("-")) for r in args.ground_free.split(",")]
    turn_free = []  # [(起, 止)]，路线距离
    if args.turn_free == "auto" and args.turn_cap > 0:
        yd = np.asarray(course.D["yaw"][course.k0:course.k1 + 1], np.float64)
        dy = (np.diff(yd) + 180.0) % 360.0 - 180.0
        avg = np.abs(np.convolve(dy, np.ones(25) / 25, "same"))
        ds = course.demo_s
        i = 0
        while i < len(avg):
            if avg[i] > args.turn_cap:
                j = i
                while j < len(avg) and avg[j] > args.turn_cap:
                    j += 1
                a_, b_ = float(ds[min(i, len(ds) - 1)]) - 40.0, float(ds[min(j, len(ds) - 1)]) + 150.0
                if turn_free and a_ <= turn_free[-1][1]:
                    turn_free[-1] = (turn_free[-1][0], max(turn_free[-1][1], b_))
                else:
                    turn_free.append((a_, b_))
                i = j
            else:
                i += 1
    elif args.turn_free:
        turn_free = [tuple(float(v) / 100 * course.length for v in r.split("-")) for r in args.turn_free.split(",")]
    tf_lo = np.array([a_ for a_, _ in turn_free], np.float32)
    tf_hi = np.array([b_ for _, b_ in turn_free], np.float32)
    climb_zones = []  # [(起, 止)]，路线距离
    _plan_items = None
    if "auto" in (args.climb_zones, args.ladder_zones) or args.land_bonus > 0:
        import json as _json
        _pj = f"runs/types/{os.environ.get('KZ_MAP', '')}_plan.json"
        if not os.path.exists(_pj):
            raise SystemExit(f"--climb-zones / --ladder-zones auto / --land-bonus 要先有 {_pj}：KZ_MAP=图名 python map_prep.py")
        _plan_items = _json.load(open(_pj, encoding="utf-8"))["items"]
    # 落台目标（攀岩跳 + 梯子跳）：每行 进度窗口起 止（路线距离） 落脚 xmin ymin xmax ymax 落点 z
    land_t = np.array([(it["lo"] / 100 * course.length, it["hi"] / 100 * course.length, *it["box"], it["land"][2])
                       for it in (_plan_items or []) if it["kind"] in ("攀岩", "梯子跳") and "box" in it] if args.land_bonus > 0 else [],
                      np.float32).reshape(-1, 7)
    land_t = land_t[np.argsort(land_t[:, 1], kind="stable")] if len(land_t) else land_t
    if args.land_bonus > 0:
        if not len(land_t):
            raise SystemExit("--land-bonus：计划里没有带落脚范围的攀岩跳 / 梯子跳（重新跑 map_prep.py）")
        print(f"落台奖励：{len(land_t)} 个目标台子，落上去连站 3 帧每个每局给 {args.land_bonus:g}")
    # 爬梯段：每行 起 止（路线距离，止往后放 64 包住出梯那一下） 出梯高度 z
    lad_t = np.array([(it["lo"] / 100 * course.length, it["hi"] / 100 * course.length + 64.0, it["exit_z"])
                      for it in (_plan_items or []) if it["kind"] == "爬梯" and it.get("exit") != "接传送"] if args.ladder_zones == "auto" else [],
                     np.float32).reshape(-1, 3)
    if args.ladder_zones and args.ladder_zones != "auto":
        raise SystemExit("--ladder-zones 目前只支持 auto")
    if args.ladder_zones:
        if not len(lad_t):
            raise SystemExit("--ladder-zones auto：计划里没有爬梯段（重新跑 map_prep.py）")
        print(f"爬梯路段 {len(lad_t)} 段：中途掉梯（离梯时不在地上、离录像出梯高度 > 48）扣 {args.ladder_slip:g}")
    if args.climb_zones == "auto":
        for it in _plan_items:
            if it["kind"] == "攀岩":
                a_, b_ = max(0.0, it["lo"] / 100 * course.length - 160.0), it["hi"] / 100 * course.length + 16.0
                if climb_zones and a_ <= climb_zones[-1][1]:
                    climb_zones[-1] = (climb_zones[-1][0], max(climb_zones[-1][1], b_))
                else:
                    climb_zones.append((a_, b_))
    elif args.climb_zones:
        climb_zones = [tuple(float(v) / 100 * course.length for v in r_.split("-")) for r_ in args.climb_zones.split(",")]
    cz_lo = np.array([a_ for a_, _ in climb_zones], np.float32)
    cz_hi = np.array([b_ for _, b_ in climb_zones], np.float32)
    if climb_zones:
        print(f"攀岩路段 {len(climb_zones)} 段（只给超过本局最远进度的分，退步助跑不扣分，卡住判定 ×{args.climb_stall:g}），"
              f"共 {100 * float((cz_hi - cz_lo).sum()) / course.length:.1f}% 路线")
    if turn_free:
        print(f"这些路段不扣持续转向分（录像本身急转，共 {len(turn_free)} 段）：" +
              ", ".join(f"{100 * a_ / course.length:.1f}-{100 * b_ / course.length:.1f}%" for a_, b_ in turn_free))
    gf_lo = np.array([a_ for a_, _ in ground_free], np.float32)
    gf_hi = np.array([b_ for _, b_ in ground_free], np.float32)
    if args.ground_penalty > 0:
        print(f"落地停留惩罚：连续在地上第 3 帧起每帧扣 {args.ground_penalty}")
        if ground_free:
            print(f"  这些路段不扣（助跑长跳，共 {len(ground_free)} 段）：" +
                  ", ".join(f"{100 * a_ / course.length:.1f}-{100 * b_ / course.length:.1f}%" for a_, b_ in ground_free))
    if args.strafe_penalty > 0:
        print(f"每跳左右换向上限 {args.max_strafes} 次，超过后每多换一次扣 {args.strafe_penalty}")
        if args.min_sway > 0:
            print(f"每下摆动至少 {args.min_sway}°，不够的每差 10° 扣 {args.sway_penalty}")
    with torch.no_grad():
        agent.norm.var[9].clamp_(min=0.01)
    if args.tap_zone:
        print(f"点蹲专项：{args.tap_zone}，强制 {args.tap_force}，模仿 {args.tap_bc}")
    if args.zone:
        print(f"区域专项：{args.zone}（区域内每落地扣分、蹲着每帧加分，不受转向上限约束）")
    if args.turn_cap > 0:
        print(f"持续转向上限：25 帧平均转速超过 {args.turn_cap}°/帧，每超 1° 每帧扣 {args.turn_penalty}")
    if args.smooth_yaw > 0:
        print(f"视角平滑惩罚：每帧扣 {args.smooth_yaw} × (这帧转角 - 上帧转角)²（度）")
    # ---------------- 显卡模拟模式：把一个小批的"损失 + 反向"录成 CUDA Graph（数学和下面的普通写法一样）
    # 小批的计算只要几毫秒，Python 逐个发起几百个显卡指令反而更慢（CPU 被占满时尤其明显）。
    # 和普通写法的区别：对数概率手写（torch 的 Normal 每次检查参数会让 CPU 等显卡）、
    # focus 抽样用累计和二分（不用 multinomial）——同分布，随机数序列不同。KZ_GRAPH_UPD=0 关掉
    upd_graphs, graph_upd = {}, False
    if _gpu_sim and dev.type == "cuda" and os.environ.get("KZ_GRAPH_UPD", "1") not in ("", "0"):
        if (N * T) % args.minibatch:
            print(f"小批 {args.minibatch} 不能整除每轮样本数 {N * T}：更新不录图")
        else:
            _M = args.minibatch
            u_j = torch.zeros(_M, dtype=torch.long, device=dev)
            u_adv = torch.zeros(N * T, device=dev)
            u_ret = torch.zeros(N * T, device=dev)
            u_bcw = torch.zeros((), device=dev)
            u_bw = BC_WEIGHTS.to(dev)
            u_tw = (t_w if Xt is not None and t_w is not None else BC_WEIGHTS).to(dev)
            u_cwf = wf.cumsum(0) if Xf is not None else None
            u_params = agent.main_parameters()
            _LOG_SQRT_2PI = math.log(math.sqrt(2 * math.pi))

            def upd_fb(bc_on):
                j = u_j
                ob = obs_buf.view(N * T, -1)[j]
                v = agent.value(ob)
                v_loss = ((v - u_ret[j]) ** 2).mean()
                mu = agent.actor(ob)
                sc = agent.log_std.exp()   # 和 Normal.log_prob 同一个公式
                lp = -((act_buf.view(N * T, -1)[j] - mu) ** 2) / (2 * sc ** 2) - sc.log() - _LOG_SQRT_2PI
                ratio = (lp.sum(-1) - logp_buf.view(N * T)[j]).exp()
                a = u_adv[j]
                a = (a - a.mean()) / (a.std() + 1e-8)
                pg = -torch.min(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a).mean()
                loss = pg + 0.5 * v_loss
                if bc_on:
                    k = torch.randint(0, len(Xd), (min(4096, len(Xd)),), device=dev)
                    loss = loss + u_bcw * bc_loss(agent, Xd[k], Yd[k], u_bw)
                if Xt is not None:
                    k = torch.randint(0, len(Xt), (4096,), device=dev)
                    loss = loss + args.teacher_bc_coef * bc_loss(agent, Xt[k], Yt[k], u_tw)
                if att_idx is not None:
                    k = torch.cat([att_idx[torch.randint(0, len(att_idx), (512,), device=dev)],
                                   torch.randint(0, len(Xd), (512,), device=dev)])
                    mu5 = agent.actor(agent.norm(Xd[k]))[:, 5]
                    loss = loss + args.attack_bc * torch.relu(1.0 - Yd[k, 5] * mu5).pow(2).mean()
                    if g_amask is not None:   # AI 自己瞄得到没碎的玻璃 → 开枪；普通写法里没有这种帧时跳过 = 这里加 0
                        m = g_amask.view(N * T)[j].float()
                        loss = loss + args.attack_bc * (torch.relu(1.0 - mu[:, 5]).pow(2) * m).sum() / m.sum().clamp(min=1)
                if Xf is not None:
                    u = torch.rand(min(2048, len(Xf)), device=dev) * u_cwf[-1]
                    k = torch.searchsorted(u_cwf, u, right=True).clamp_(max=len(Xf) - 1)
                    loss = loss + args.focus_bc * bc_loss(agent, Xf[k], Yf[k], u_bw)
                loss.backward()

            def upd_graph(bc_on):
                """按"带不带录像模仿项"各录一张图，第一次用到时录。返回 (图, 图里的梯度张量)。"""
                if bc_on not in upd_graphs:
                    gs_ = torch.cuda.Stream()
                    gs_.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(gs_):
                        for _ in range(3):   # 预热（只算梯度，不更新参数）
                            for p in u_params:
                                p.grad = None
                            upd_fb(bc_on)
                    torch.cuda.current_stream().wait_stream(gs_)
                    for p in u_params:
                        p.grad = None
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        upd_fb(bc_on)
                    upd_graphs[bc_on] = (g, [p.grad for p in u_params])
                return upd_graphs[bc_on]
            graph_upd = True
            print(f"更新录成 CUDA Graph（小批 {_M}）")
    while steps < args.steps:
        if _gpu_sim:
            # ---------------- 显卡模拟：推理和模拟都在显卡上，循环里不和 CPU 同步
            agent.eval()
            t_roll = time.perf_counter()
            gs = sims[0]
            if gf_lo_t is None:
                gf_lo_t, gf_hi_t = torch.from_numpy(gf_lo).to(dev), torch.from_numpy(gf_hi).to(dev)
            if tf_lo_t is None:
                tf_lo_t, tf_hi_t = torch.from_numpy(tf_lo).to(dev), torch.from_numpy(tf_hi).to(dev)
            if len(land_t) and land_tt is None:
                land_tt = torch.from_numpy(land_t).to(dev)
                _p0 = gs.map_progress_all()
                g_lastk = (land_tt[None, :, 1] <= _p0[:, None] + 16.0).sum(1).int() - 1   # 开局点之前的目标不给
            if len(lad_t) and lad_tt is None:
                lad_tt = torch.from_numpy(lad_t).to(dev)
            if len(cz_lo) and cz_lo_t is None:
                cz_lo_t, cz_hi_t = torch.from_numpy(cz_lo).to(dev), torch.from_numpy(cz_hi).to(dev)
                g_cbest = gs.map_progress_all()
            if args.route_dev and "rd_route" not in globals():
                _r = args.route_dev.split(","); _lo, _hi = (float(v) / 100 * course.length for v in _r[0].split("-"))
                globals().update(rd_route=torch.from_numpy(np.asarray(course.route, np.float32)).to(dev), rd_lo=_lo, rd_hi=_hi,
                                 rd_coef=float(_r[1]), rd_free=float(_r[2]) if len(_r) > 2 else 0.0)
                print(f"离路线惩罚：{_r[0]}%，每 100 单位每帧 {rd_coef}，{rd_free} 单位内免罚")

            def roll_body():
                std = agent.log_std.exp()
                for t in range(T):
                    g_raw[t] = g_obs
                    x = agent.norm(g_obs)
                    mu = agent.actor(x)
                    a = mu + std * torch.randn_like(mu)
                    obs_buf[t] = x
                    act_buf[t] = a
                    logp_buf[t] = (-0.5 * ((a - mu) / std) ** 2 - agent.log_std - 0.5 * GraphedPolicy.LOG2PI).sum(-1)
                    val_buf[t] = agent.value(x)
                    ac = a.clamp(-1, 1)
                    if g_amask is not None:
                        g_amask[t] = gs.aim_all(args.aim_dist)
                    if cz_lo_t is not None:
                        cz_pv = gs.map_progress_all()
                    if lad_tt is not None:
                        lz_pv = gs.map_progress_all(); lz_on = gs.pl[:, F_ONLAD] != 0
                    o, r, d = gs.map_step(ac)
                    db = d.bool()
                    rew = r - args.time_penalty
                    if cz_lo_t is not None:
                        # 攀岩路段：进度分换成"超过本局最远进度的部分"（往回退不扣、回来不重复给）
                        cz_np = gs.map_progress_all()
                        inz = ((cz_pv[:, None] >= cz_lo_t) & (cz_pv[:, None] <= cz_hi_t)).any(1) & ~db & ((cz_np - cz_pv).abs() < 64)
                        corr = ((cz_np - g_cbest).clamp(min=0) - (cz_np - cz_pv)) * 0.01
                        rew = rew + corr * inz.float()
                        g_cbest.copy_(torch.where(db, cz_np, torch.maximum(g_cbest, cz_np)))
                    if land_tt is not None:
                        # 落台奖励：在某个目标台子的落脚范围里连站第 3 帧（站稳），这个目标比本局已拿过的都靠后 → 给分
                        lp = gs.plf
                        x_, y_, z_ = lp[:, 0:1], lp[:, 1:2], lp[:, 2:3]
                        pr_ = gs.map_progress_all()[:, None]
                        hit = ((x_ >= land_tt[None, :, 2]) & (x_ <= land_tt[None, :, 4]) & (y_ >= land_tt[None, :, 3]) & (y_ <= land_tt[None, :, 5])
                               & ((z_ - land_tt[None, :, 6]).abs() < 24.0) & (pr_ >= land_tt[None, :, 0] - 64.0) & (pr_ <= land_tt[None, :, 1] + 256.0))
                        kk = torch.arange(land_tt.shape[0], device=dev)[None, :]
                        hit &= (kk > g_lastk[:, None]) & ((gs.pl[:, F_GF] == 3) & ~db)[:, None]
                        got = hit.any(1)
                        kmax = torch.where(hit, kk.expand_as(hit), torch.full_like(hit, -1, dtype=torch.long)).max(1).values.int()
                        rew = rew + args.land_bonus * got.float()
                        g_lastk.copy_(torch.where(got, kmax, g_lastk))
                        g_lastk.copy_(torch.where(db, (land_tt[None, :, 1] <= pr_[:, 0:1] + 16.0).sum(1).int() - 1, g_lastk))
                    if lad_tt is not None:
                        # 中途掉梯：上一帧在梯子上、这一帧不在梯子上也不在地上，在爬梯段里，高度离录像出梯高度 > 48
                        off = lz_on & (gs.pl[:, F_ONLAD] == 0) & (gs.pl[:, F_GE] == -1) & ~db
                        inl = (lz_pv[:, None] >= lad_tt[None, :, 0]) & (lz_pv[:, None] <= lad_tt[None, :, 1])
                        far = (gs.plf[:, 2:3] - lad_tt[None, :, 2]).abs() > 48.0
                        slip = off & (inl & far).any(1)
                        rew = rew - args.ladder_slip * slip.float()
                    if cz_lo_t is not None:
                        if args.climb_stall > 1:   # 卡住计数在攀岩路段里每 climb_stall 帧才长 1（先只支持 2：隔帧减回去）
                            g_cpar.logical_not_()
                            st = gs.pl[:, F_STALL]
                            st.sub_((inz & g_cpar & (st > 0)).int())
                    if args.smooth_yaw > 0:
                        yaw = ac[:, 0] * 10.0
                        jerk = torch.where(g_prev_ok, yaw - g_prev_yaw, torch.zeros_like(yaw))
                        rew = rew - args.smooth_yaw * jerk * jerk
                        g_prev_yaw.copy_(yaw)
                        g_prev_ok.copy_(~db)
                    if args.ground_penalty > 0:
                        on = o[:, 4] > 0.5
                        g_ground.copy_(torch.where(on & ~db, g_ground + 1, torch.zeros_like(g_ground)))
                        pen = g_ground >= 3
                        if len(gf_lo):
                            pr = gs.map_progress_all()
                            pen &= ~((pr[:, None] >= gf_lo_t) & (pr[:, None] <= gf_hi_t)).any(1)
                        rew = rew - args.ground_penalty * pen.float()
                    if args.turn_cap > 0:
                        # 持续转向上限（同 CPU 版，没有 --zone）：转角滑动平均超过 turn_cap 的部分扣分
                        g_turn_ema.add_((ac[:, 0] * 10.0 - g_turn_ema) / 25.0)
                        tpen = (g_turn_ema.abs() - args.turn_cap).clamp(min=0)
                        if len(tf_lo):
                            prt = gs.map_progress_all()
                            tpen = tpen * (~((prt[:, None] >= tf_lo_t) & (prt[:, None] <= tf_hi_t)).any(1)).float()
                        rew = rew - args.turn_penalty * tpen
                        g_turn_ema.masked_fill_(db, 0.0)
                    if args.route_dev:
                        prr = gs.map_progress_all(); inr = (prr >= rd_lo) & (prr <= rd_hi)
                        ri = torch.searchsorted(rd_route[:, 3].contiguous(), prr.contiguous()).clamp(0, len(rd_route) - 1)
                        dxy = (gs.pos_all()[:, :2] - rd_route[ri, :2]).norm(dim=1)
                        rew = rew - rd_coef * ((dxy - rd_free).clamp(min=0) / 100.0) * inr.float()
                    if args.strafe_penalty > 0:
                        # 每跳左右换向次数上限 + 摆幅下限（同 CPU 版）：腾空时转向方向（超过 0.5° 才算）和上次相反算一次换向
                        yaw = ac[:, 0] * 10.0
                        sgn = (yaw > 0.5).int() - (yaw < -0.5).int()
                        rev = (sgn != 0) & (g_last_sgn != 0) & (sgn != g_last_sgn)
                        g_rev_cnt.add_(rev.int())
                        rew = rew - args.strafe_penalty * (rev & (g_rev_cnt > args.max_strafes)).float()
                        if args.min_sway > 0:
                            short = (args.min_sway - g_sway).clamp(min=0) / 10.0
                            rew = rew - args.sway_penalty * short * rev.float()
                            g_sway.copy_(torch.where(rev, torch.zeros_like(g_sway), g_sway) + torch.where(sgn != 0, yaw.abs(), torch.zeros_like(yaw)))
                        g_last_sgn.copy_(torch.where(sgn != 0, sgn, g_last_sgn))
                        reset = db | (o[:, 4] > 0.5)   # 落地（下一状态在地上）或这一局结束
                        g_rev_cnt.masked_fill_(reset, 0)
                        g_last_sgn.masked_fill_(reset, 0)
                        g_sway.masked_fill_(reset, 0.0)
                    if args.jump_penalty > 0:
                        # 跳跃键按法（同 CPU 版）：本跳按下次数超过 --max-jump-presses 的每一下扣分；起跳或新一局清零
                        jb = ac[:, 3] > 0
                        press = jb & ~g_jprev
                        g_jcnt.add_(press.int())
                        rew = rew - args.jump_penalty * (press & (g_jcnt > args.max_jump_presses)).float()
                        on = o[:, 4] > 0.5
                        takeoff = g_onprev & ~on
                        g_jcnt.masked_fill_(takeoff | db, 0)
                        g_jprev.copy_(jb & ~db)
                        g_onprev.copy_(on & ~db)
                    g_rew[t] = rew
                    done_buf[t] = d.float()
                    g_info[t] = gs.ep_info
                    to = db & (gs.ep_info[:, 2] == 1)   # 超时：用终止观测的价值补上后续回报
                    g_tval[t] = torch.where(to, agent.value(agent.norm(gs.mterm)), torch.zeros_like(rew))
                    g_obs.copy_(o)

            with torch.no_grad():
                if roll_graph is not None:
                    roll_graph.replay()
                elif graph_roll and update > upd_start:
                    # 第二轮起把整轮收集（推理 + 模拟 + 奖励整形，T 步）录成一张 CUDA Graph，每轮只发起一次；
                    # 第一轮照常跑，顺便当预热。录图时不执行，录完再 replay 一次
                    roll_graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(roll_graph):
                        roll_body()
                    roll_graph.replay()
                else:
                    roll_body()
            torch.cuda.synchronize()   # 只为计时准确（录图后调用是异步的）
            steps += N * T
            roll_time = time.perf_counter() - t_roll
            with torch.no_grad():
                rets = []
                for t in range(T):
                    g_disc.copy_(g_disc * args.gamma * (1 - done_buf[t]) + g_rew[t])
                    rets.append(g_disc.clone())
                rets = torch.stack(rets).cpu()
            for t in range(T):
                ret_rms.update(rets[t][:, None])
            ret_std = math.sqrt(ret_rms.var.item() + 1e-8)
            rew_buf.copy_((g_rew + args.gamma * g_tval * ret_std) / ret_std)
            dm = done_buf.bool()
            inf = g_info[dm].cpu().numpy()
            ep_prog.extend((inf[:, 1] - inf[:, 0]).tolist())
            ep_reason.extend(inf[:, 2].astype(int).tolist())
            if not args.freeze_norm:
                agent.norm.update(g_raw.view(-1, MAP_OBS_DIM))
                agent.norm.var[9].clamp_(min=0.01)
        else:
            # ---------------- 收集数据（两组流水线：显卡推理一组时，CPU 模拟另一组）
            # 循环里不做任何会等显卡的操作（.item()、普通内存拷到显卡等），奖励等先存在 CPU，一轮结束再一起拷
            agent.eval()
            t_roll = time.perf_counter()
            raw_obs = []
            timeouts = []  # (t, 全局环境号, 终止观测)：超时不是真正结束，事后用价值补上后续回报

            def stash(t, k):  # 把第 k 组这一步的推理结果写进 GPU 缓冲区（排在显卡队列里，不等待）
                sl = slice(k * H, (k + 1) * H)
                obs_buf[t, sl] = pols[k].x
                act_buf[t, sl] = pols[k].a
                logp_buf[t, sl] = pols[k].lp
                val_buf[t, sl] = pols[k].v

            if "wz_cnt" not in globals():
                globals()["wz_cnt"] = [np.zeros(H, np.int32) for _ in sims]
            wz_cnt = globals()["wz_cnt"]
            if "wz_prev" not in globals():
                globals()["wz_prev"] = [np.zeros(H, np.float32) for _ in sims]
            wz_prev = globals()["wz_prev"]

            def step_half(t, k, a):
                s_ = sims[k]
                if att_idx is not None and args.aim_dist > 0:
                    amask_cpu[t, k * H:(k + 1) * H] = s_.aim_all(args.aim_dist)
                if zone is not None:
                    ps0 = s_.pos_all()
                    zin0 = ((ps0[:, 0] >= zone[0]) & (ps0[:, 0] <= zone[1]) & (ps0[:, 1] >= zone[2]) & (ps0[:, 1] <= zone[3])
                            & (ps0[:, 2] >= zone[4]) & (ps0[:, 2] <= zone[5]))
                    zmask_cpu[t, k * H:(k + 1) * H] = zin0
                    if args.zone_force_duck > 0:
                        fm = zin0 & (np.arange(len(zin0)) < int(args.zone_force_duck * len(zin0)))
                        if fm.any():
                            a = a.copy(); a[fm, 4] = np.maximum(a[fm, 4], 1.0)
                if tzone is not None:
                    q = s_.pos_all()
                    tin = ((q[:, 0] >= tzone[0]) & (q[:, 0] <= tzone[1]) & (q[:, 1] >= tzone[2]) & (q[:, 1] <= tzone[3])
                           & (q[:, 2] >= tzone[4]) & (q[:, 2] <= tzone[5]))
                    onq = q[:, 5] > 0.5
                    if len(tzone) >= 10:   # 助跑 + DCJ：离起跳点 (ex,ey) 距离 > D 只跑不跳不蹲；D 以内落地点蹲；Dj 以内落地起跳
                        dd = np.hypot(q[:, 0] - tzone[6], q[:, 1] - tzone[7])
                        past = dd <= tzone[9]; tapz = (dd <= tzone[8]) & ~past
                    else:
                        past = q[:, 0] >= tzone[6]; tapz = ~past
                    tj = np.where(onq & past, 1.0, -1.0); td = np.where(onq & (q[:, 4] < 0.5) & tapz, 1.0, -1.0)
                    tmask_cpu[t, k * H:(k + 1) * H] = tin; tj_cpu[t, k * H:(k + 1) * H] = tj; td_cpu[t, k * H:(k + 1) * H] = td
                    if args.tap_force > 0:
                        fm = tin & (np.arange(len(tin)) < int(args.tap_force * len(tin)))
                        if fm.any():
                            a = a.copy(); a[fm, 3] = tj[fm]; a[fm, 4] = td[fm]
                if wzone is not None:
                    q = s_.pos_all()
                    inz = ((q[:, 0] >= wzone[0]) & (q[:, 0] <= wzone[1]) & (q[:, 1] >= wzone[2]) & (q[:, 1] <= wzone[3])
                           & (q[:, 2] >= wzone[4]) & (q[:, 2] <= wzone[5]) & (q[:, 5] > 0.5))
                    dpos = s_.door_pos_all(int(wzone[6]))
                    rising = dpos < wz_prev[k] - 1e-3          # 方块正在往上升：可以起跳了（ug_r2 就是这时跳，落下时方块正好升到位）
                    wz_prev[k] = dpos.copy()
                    sunk = (dpos > 0.5) & ~rising
                    wz_cnt[k] = np.where(inz, wz_cnt[k] + 1, 0)   # 在柱子上连续站了几帧
                    win, gin = inz & sunk, inz & ~sunk & (wz_cnt[k] >= 100)   # 方块没升回来：等；升回来且站够 1 秒：走
                    # （"站够 1 秒"这个条件让 AI 不会把开局原地站着也学成马上走/跳：观测里有"在地上站了多久"）
                    wmask_cpu[t, k * H:(k + 1) * H] = win
                    gmask_cpu[t, k * H:(k + 1) * H] = gin
                    if args.wait_force > 0:
                        fr = np.arange(len(win)) < int(args.wait_force * len(win))
                        fm, fg = win & fr, gin & fr
                        if fm.any() or fg.any():
                            a = a.copy()
                            a[fm, 3] = -1.0; a[fm, 1] = 0.0; a[fm, 2] = 0.0   # 不跳、不走：原地站着等
                            if args.wait_go > 0:
                                a[fg, 1] = 1.0; a[fg, 3] = 1.0                 # 方块升回来了：前进 + 起跳（走下去不跳会掉）
                o, r, d = s_.map_step(a)
                sl = slice(k * H, (k + 1) * H)
                rew_cpu[t, sl] = r - args.time_penalty
                if args.smooth_yaw > 0:
                    # 视角平滑：这一帧和上一帧"转多少度"之差的平方（度²）。来回小抖动差值大、被重罚；
                    # 平顺的左右摆动（同步加速）差值小、几乎不罚。新一局的第一帧不算
                    yaw = np.clip(a[:, 0], -1, 1) * 10.0
                    jerk = np.where(prev_ok[k], yaw - prev_yaw[k], 0.0)
                    rew_cpu[t, sl] -= args.smooth_yaw * jerk * jerk
                    prev_yaw[k] = yaw
                    prev_ok[k] = ~d.astype(bool)
                in_zone = np.zeros(len(r), bool)
                if zone is not None:
                    ps = s_.pos_all()
                    in_zone = ((ps[:, 0] >= zone[0]) & (ps[:, 0] <= zone[1]) & (ps[:, 1] >= zone[2]) & (ps[:, 1] <= zone[3])
                               & (ps[:, 2] >= zone[4]) & (ps[:, 2] <= zone[5]))
                    on_z = o[:, 4] > 0.5
                    landed = on_z & ~zone_prev_on[k] & in_zone
                    rew_cpu[t, sl] -= zone[6] * landed
                    rew_cpu[t, sl] += zone[7] * (in_zone & (ps[:, 3] > 0.5))
                    if len(zone) > 8:
                        rew_cpu[t, sl] -= zone[8] * (in_zone & (ps[:, 3] < 0.5))   # 区域内站着每帧扣分
                    zone_prev_on[k] = on_z | d.astype(bool)
                if args.turn_cap > 0:
                    yaw_t = np.clip(a[:, 0], -1, 1) * 10.0
                    turn_ema[k] += (yaw_t - turn_ema[k]) / 25.0
                    tfree = np.zeros(len(a), bool)
                    if len(tf_lo):
                        prc = s_.map_progress_all()
                        tfree = ((prc[:, None] >= tf_lo) & (prc[:, None] <= tf_hi)).any(1)
                    rew_cpu[t, sl] -= args.turn_penalty * np.clip(np.abs(turn_ema[k]) - args.turn_cap, 0, None) * ~in_zone * ~tfree
                    turn_ema[k][d.astype(bool)] = 0.0
                if args.ground_penalty > 0:
                    # 落地停留：连续在地上的帧数（下一状态在地上就 +1，腾空或新一局清零），第 3 帧起每帧扣分
                    on = o[:, 4] > 0.5
                    ground_run[k] = np.where(on & ~d.astype(bool), ground_run[k] + 1, 0)
                    pen = ground_run[k] >= 3
                    if len(gf_lo):
                        pr = s_.map_progress_all()
                        pen &= ~((pr[:, None] >= gf_lo) & (pr[:, None] <= gf_hi)).any(1)
                    rew_cpu[t, sl] -= args.ground_penalty * pen
                if args.strafe_penalty > 0:
                    # 每跳左右换向次数上限：腾空时转向方向（超过 0.5° 才算）和上次相反算一次换向，
                    # 超过 --max-strafes 次后每多换一次扣 strafe_penalty；落地或新一局清零。让 AI 少而大地摆
                    yaw = np.clip(a[:, 0], -1, 1) * 10.0
                    sgn = np.where(yaw > 0.5, 1, np.where(yaw < -0.5, -1, 0)).astype(np.int8)
                    rev = (sgn != 0) & (last_sgn[k] != 0) & (sgn != last_sgn[k])
                    rev_cnt[k] += rev
                    rew_cpu[t, sl] -= args.strafe_penalty * (rev & (rev_cnt[k] > args.max_strafes))
                    if args.min_sway > 0:
                        # 摆幅下限：换向时，刚结束的那一下摆动总共转了多少度；小于 min_sway 就按差多少扣（差 10° 扣 sway_penalty）
                        short = np.clip(args.min_sway - sway_acc[k], 0, None) / 10.0
                        rew_cpu[t, sl] -= args.sway_penalty * short * rev
                        sway_acc[k] = np.where(rev, 0.0, sway_acc[k])
                        sway_acc[k] += np.where(sgn != 0, np.abs(yaw), 0.0)
                    last_sgn[k] = np.where(sgn != 0, sgn, last_sgn[k])
                    reset = d.astype(bool) | (o[:, 4] > 0.5)  # 落地（下一状态在地上）或这一局结束
                    rev_cnt[k][reset] = 0
                    last_sgn[k][reset] = 0
                    sway_acc[k][reset] = 0.0
                if args.jump_penalty > 0:
                    # 跳跃键按法：按下（这帧按、上帧没按）记一次；起跳（上一状态在地上、这一状态离地）或新一局清零。
                    # 世界记录像滚轮那样落地前点约 4 下；超过 --max-jump-presses 次的每一下扣分，避免狂点
                    jb = a[:, 3] > 0
                    press = jb & ~jump_prev[k]
                    jump_cnt[k] += press
                    rew_cpu[t, sl] -= args.jump_penalty * (press & (jump_cnt[k] > args.max_jump_presses))
                    on = o[:, 4] > 0.5
                    dd = d.astype(bool)
                    takeoff = on_prev[k] & ~on
                    jump_cnt[k][takeoff | dd] = 0
                    jump_prev[k] = jb & ~dd
                    on_prev[k] = on & ~dd
                done_cpu[t, sl] = d
                fin = np.flatnonzero(d)
                if len(fin):
                    info = s_.ep_info
                    reason = info[fin, 2]
                    ep_prog.extend((info[fin, 1] - info[fin, 0]).tolist())
                    ep_reason.extend(reason.astype(int).tolist())
                    for i in fin[reason == 1]:
                        timeouts.append((t, k * H + i, s_.mterm[i].copy()))
                obs_np[k] = o.copy()

            pols[0].launch(obs_np[0])
            a0 = pols[0].wait()
            for t in range(T):
                raw_obs.append(obs_np[0]); raw_obs.append(obs_np[1])
                stash(t, 0)
                pols[1].launch(obs_np[1])            # 显卡：第 1 组推理
                step_half(t, 0, a0)                  # CPU：同时模拟第 0 组
                a1 = pols[1].wait()
                stash(t, 1)
                if t < T - 1:
                    pols[0].launch(obs_np[0])        # 显卡：第 0 组下一步推理
                step_half(t, 1, a1)                  # CPU：同时模拟第 1 组
                if t < T - 1:
                    a0 = pols[0].wait()
            steps += N * T
            roll_time = time.perf_counter() - t_roll

            # 回报尺度（CPU 上算）+ 超时补值，然后一次性拷到显卡
            for t in range(T):
                disc_ret = disc_ret * args.gamma * (1 - done_cpu[t]) + rew_cpu[t]
                ret_rms.update(torch.from_numpy(disc_ret[:, None]))
            ret_std = math.sqrt(ret_rms.var.item() + 1e-8)
            r_all = rew_cpu.copy()
            if timeouts:
                with torch.no_grad():
                    tv = agent.value(agent.norm(torch.from_numpy(np.stack([x[2] for x in timeouts])).to(dev))).cpu().numpy()
                for (t, i, _), v in zip(timeouts, tv):
                    r_all[t, i] += args.gamma * v * ret_std
            rew_buf.copy_(torch.from_numpy(r_all / ret_std))
            done_buf.copy_(torch.from_numpy(done_cpu))
            if not args.freeze_norm:
                agent.norm.update(torch.from_numpy(np.concatenate(raw_obs)).to(dev))
                agent.norm.var[9].clamp_(min=0.01)  # 第 9 维（地上正在下蹲）旧模型里恒为 0.5、方差 0：别让它归一化后爆到 ±10

        # ---------------- GAE
        with torch.no_grad():
            next_val = agent.value(agent.norm(g_obs if _gpu_sim else torch.from_numpy(np.concatenate(obs_np)).to(dev)))
            adv = torch.zeros_like(rew_buf)
            gae = torch.zeros(N, device=dev)
            for t in reversed(range(T)):
                nv = next_val if t == T - 1 else val_buf[t + 1]
                nonterm = 1 - done_buf[t]
                delta = rew_buf[t] + args.gamma * nv * nonterm - val_buf[t]
                gae = delta + args.gamma * args.lam * nonterm * gae
                adv[t] = gae
            ret = adv + val_buf

        # ---------------- 更新
        agent.train()
        t_upd = time.perf_counter()
        B = N * T
        b_obs, b_act, b_logp = obs_buf.view(B, -1), act_buf.view(B, -1), logp_buf.view(B)
        b_adv, b_ret = adv.view(B), ret.view(B)
        b_zm = torch.from_numpy(zmask_cpu.reshape(B)).to(dev)
        b_tm = torch.from_numpy(tmask_cpu.reshape(B)).to(dev)
        b_am = g_amask.view(B) if g_amask is not None else torch.from_numpy(amask_cpu.reshape(B)).to(dev)
        b_wm = torch.from_numpy(wmask_cpu.reshape(B)).to(dev)
        b_gm = torch.from_numpy(gmask_cpu.reshape(B)).to(dev)
        if update % 10 == 0 and wzone is not None:
            _a = act_buf.cpu().numpy()
            print(f"  柱子上等方块的帧 {int(wmask_cpu.sum())}，其中按了跳 {int((wmask_cpu & (_a[:, :, 3] > 0)).sum())}，"
                  f"按了移动 {int((wmask_cpu & ((np.abs(_a[:, :, 1]) > 0.33) | (np.abs(_a[:, :, 2]) > 0.33))).sum())}；"
                  f"升回来后还在柱子上 {int(gmask_cpu.sum())}，其中按前进 {int((gmask_cpu & (_a[:, :, 1] > 0.33)).sum())}")
        if update % 10 == 0 and att_idx is not None and args.aim_dist > 0:
            _am = b_am.view(T, N).cpu().numpy()
            print(f"  瞄得到玻璃的帧 {int(_am.sum())}，其中按了开枪 {int((_am & (act_buf[:, :, 5] > 0).cpu().numpy()).sum())}")
        b_tj = torch.from_numpy(tj_cpu.reshape(B)).to(dev); b_td = torch.from_numpy(td_cpu.reshape(B)).to(dev)
        frac = update / max(1, total_updates)
        for g in opt.param_groups:
            g["lr"] = args.lr * max(0.05, 1 - frac)
        bc_w = args.bc_coef * max(0.0, 1 - (steps - bc_from) / args.bc_decay) if Xd is not None else 0.0
        warm = update < args.critic_warmup
        use_graph = graph_upd and not warm
        if use_graph:
            u_adv.copy_(b_adv); u_ret.copy_(b_ret); u_bcw.fill_(bc_w)
            g_, g_grads = upd_graph(bc_w > 0)
            for _ in range(args.epochs):
                perm = torch.randperm(B, device=dev)
                for s0 in range(0, B, args.minibatch):
                    u_j.copy_(perm[s0:s0 + args.minibatch])
                    for p, gr in zip(u_params, g_grads):
                        if p.grad is not gr:   # 别处把梯度清成 None 或换了张量：挂回图里的梯度
                            p.grad = gr
                    g_.replay()
                    nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                    opt.step()
        for _ in range(0 if use_graph else args.epochs):
            perm = torch.randperm(B, device=dev)
            for s0 in range(0, B, args.minibatch):
                j = perm[s0:s0 + args.minibatch]
                v = agent.value(b_obs[j])
                v_loss = ((v - b_ret[j]) ** 2).mean()
                if warm:
                    loss = 0.5 * v_loss
                else:
                    d = agent.dist(b_obs[j])
                    ratio = (d.log_prob(b_act[j]).sum(-1) - b_logp[j]).exp()
                    a = b_adv[j]
                    a = (a - a.mean()) / (a.std() + 1e-8)
                    pg = -torch.min(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a).mean()
                    loss = pg + 0.5 * v_loss
                    if bc_w > 0:
                        k = torch.randint(0, len(Xd), (min(4096, len(Xd)),), device=dev)
                        loss = loss + bc_w * bc_loss(agent, Xd[k], Yd[k])
                    if Xt is not None:
                        k = torch.randint(0, len(Xt), (4096,), device=dev)
                        loss = loss + args.teacher_bc_coef * bc_loss(agent, Xt[k], Yt[k], t_w)
                    if att_idx is not None:
                        k = torch.cat([att_idx[torch.randint(0, len(att_idx), (512,), device=dev)],
                                       torch.randint(0, len(Xd), (512,), device=dev)])
                        mu = agent.actor(agent.norm(Xd[k]))[:, 5]
                        loss = loss + args.attack_bc * torch.relu(1.0 - Yd[k, 5] * mu).pow(2).mean()
                        amj = b_am[j]
                        if amj.any():   # AI 自己的状态：瞄得到没碎的玻璃 → 开枪
                            mu = agent.actor(b_obs[j][amj])[:, 5]
                            loss = loss + args.attack_bc * torch.relu(1.0 - mu).pow(2).mean()
                    if Xf is not None:
                        k = torch.multinomial(wf, min(2048, len(Xf)), replacement=True)
                        loss = loss + args.focus_bc * bc_loss(agent, Xf[k], Yf[k])
                    if wzone is not None and args.wait_bc > 0:
                        wmj = b_wm[j]
                        if wmj.any():   # 方块还没升回来：跳键不按，前后左右也不按（不然会走下柱子掉下去）
                            mu = agent.actor(b_obs[j][wmj])
                            loss = loss + args.wait_bc * (torch.relu(1.0 + mu[:, 3]).pow(2)
                                                          + torch.relu(mu[:, 1].abs() - 0.15).pow(2)
                                                          + torch.relu(mu[:, 2].abs() - 0.15).pow(2)).mean()
                        gmj = b_gm[j]
                        if args.wait_go > 0 and gmj.any():   # 方块升回来了还站在柱子上：前进键按下（确定性策略不然会一直站着，判卡住）
                            mu = agent.actor(b_obs[j][gmj])
                            loss = loss + args.wait_go * (torch.relu(1.0 - mu[:, 1]).pow(2) + torch.relu(1.0 - mu[:, 3]).pow(2)).mean()
                    if args.tap_bc > 0:
                        tjm = b_tm[j]
                        if tjm.any():
                            mu = agent.actor(b_obs[j][tjm])
                            loss = loss + args.tap_bc * (torch.relu(1.0 - b_tj[j][tjm] * mu[:, 3]).pow(2)
                                                         + torch.relu(1.0 - b_td[j][tjm] * mu[:, 4]).pow(2)).mean()
                    if args.zone_duck_bc > 0:
                        zj = b_zm[j]
                        if zj.any():
                            mu = agent.actor(b_obs[j][zj])[:, 4]
                            loss = loss + args.zone_duck_bc * torch.relu(1.0 - mu).pow(2).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                opt.step()
        pitch_err = pitch_step(4, O=obs_buf, Dn=done_buf)  # 俯视头：观测归一化在变，一直跟着用录像校准；同时约束平滑
        upd_time = time.perf_counter() - t_upd
        update += 1

        # ---------------- 日志、检查点、直播数据（评估由独立进程做）
        el = time.perf_counter() - t0
        kfps = (steps - steps0) / el / 1e3  # 本次运行的速度（续训时不算之前的步数）
        status = {"steps_m": steps / 1e6, "total_m": args.steps / 1e6, "minutes": el / 60, "kfps": kfps}
        swarm = []
        if _gpu_sim:
            swarm = sims[0].states()[::max(1, N // 256), :3].round().int().tolist()
        else:
            for i in range(0, N, max(1, N // 256)):
                st = sims[i // H].state(i % H)
                swarm.append([round(st["x"]), round(st["y"]), round(st["z"])])
        summary = read_summary()
        if update % args.ckpt_every == 0 and ep_prog:
            prog = float(np.mean(ep_prog[-4000:]))
            rs = np.array(ep_reason[-4000:])
            fell, stall, fin_n = np.mean(rs == 2) * 100, np.mean(rs == 3) * 100, int(np.sum(rs == 4))
            goal_pct = float(np.mean(rs == 5) * 100)
            ep_prog, ep_reason = [], []
            train_stats = {"avg_progress": prog, "fell": float(fell), "stall": float(stall), "finished": fin_n}
            if seg:
                train_stats["goal"] = goal_pct
            save_checkpoint()
            le = summary.get("last_eval")
            ev = (f"| 评估 {le['progress']:7.1f} | 全程 {le['frac'] * 100:5.1f}% （{le['reason']}，{le['seconds']:.1f}s，"
                  f"{le['steps_m']:.1f}M 步时）") if le else "| 评估 等待中"
            std = agent.log_std.exp().mean().item()
            print(f"步数 {steps / 1e6:6.2f}M | 平均距离 {prog:7.1f} | {kfps:5.1f}k 步/秒 | {el / 60:4.1f} 分钟 {ev} "
                  f"| 掉坑 {fell:4.1f}% 卡住 {stall:4.1f}% 到终点 {fin_n}"
                  + (f" 过关 {goal_pct:4.1f}%" if seg else "") + f" | 俯仰误差 {pitch_err:4.1f}° | 噪声 {std:.3f} | 模仿权重 {bc_w:.2f} "
                  f"| 收集 {roll_time:.2f}s 更新 {upd_time:.2f}s", flush=True)
        write_json(os.path.join(LIVE_DIR, "map_live.json"),
                   {"status": status, "history": summary.get("history", []), "swarm": swarm,
                    "eval": summary.get("last_eval"), "length": course.length, "map": MAP_NAME, "done": False})

    save_checkpoint()
    open(done_flag, "w").close()  # 通知评估进程：评估完最后一个检查点就退出
    if worker:
        try:
            worker.wait(timeout=300)
        except Exception:
            worker.terminate()
    summary = read_summary()
    write_json(os.path.join(LIVE_DIR, "map_live.json"),
               {"status": status, "history": summary.get("history", []), "swarm": swarm,
                "eval": summary.get("last_eval"), "length": course.length, "map": MAP_NAME, "done": True})
    print("训练完成，模型保存在", args.out)


if __name__ == "__main__":
    main()
