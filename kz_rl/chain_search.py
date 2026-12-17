"""全图接力搜索：从开局一段一段往前搜，每段从上一段搜出来的真实状态（不是录像状态）接着搜，
得到在模拟器里真能从头跑到尾的完整操作，存成老师示范（ppo.py --teacher-bc 能直接用）。

每一块（--chunk 帧）：
  1. 工作模拟器的 P 个玩家从当前束（--beam 个状态）复制出来；
  2. 底子动作（--policy 模型，或照录像跟踪）+ 扰动跑 chunk 帧，到块尾把状态存进存档模拟器；
  3. 只用底子再往前看 --look 帧，按"活着走到多远"打分，留下最好的 beam 个块尾状态当新束。
全军覆没 → 扰动加大重搜；连续失败 → 退回前几块的束。每推进 --save-every 块存一次当前最好的完整轨迹。

用法：KZ_MAP=xxx python chain_search.py --out runs/search/moj_chain.npz [--policy runs/x/last.pt] [--start 0] [--goal 100]
"""
import argparse
import os
import time

import numpy as np

from kzsim import Params, Sim, STATE_FIELDS, END_REASONS
from mapenv import Course
from track import Tracker

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--start", type=float, default=0.0, help="从录像这个进度（%%）的开局点开始")
ap.add_argument("--goal", type=float, default=100.0, help="搜到这个进度（%%）停")
ap.add_argument("--pop", type=int, default=1024)
ap.add_argument("--beam", type=int, default=32)
ap.add_argument("--chunk", type=int, default=40)
ap.add_argument("--look", type=int, default=150)
ap.add_argument("--hist", type=int, default=16, help="存档保留最近几块的束（失败时往回退）")
ap.add_argument("--policy", default="")
ap.add_argument("--policy-noise", type=float, default=0.0, help="模型底子额外加的高斯噪声（乘模型 std）")
ap.add_argument("--save-every", type=int, default=25)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max-hours", type=float, default=48)
ap.add_argument("--key-lead", type=int, default=1, help="照录像底子：按键取对齐帧往后第几帧（nantu 的 srb 录像按键早一帧，用 0）")
ap.add_argument("--reanchor", type=int, default=3, help="同一处退回这么多次还过不去：从这里稍前的录像状态重起一段（0 = 不重起）")
ap.add_argument("--resume", default="", help="从之前存的 npz 接着搜（重放最后一段恢复状态）")
ap.add_argument("--from-states", default="", help="从任意状态开局（.npy，行格式同 Course.starts，例如模型失败前的状态）；配合 --from-row --gain")
ap.add_argument("--from-row", type=int, default=0)
ap.add_argument("--prefix", default="", help="--from-states 时：开局后先照这些动作走（npz 的 a<行号>），再开始搜。"
                "开局会把方块全部复位，先从方块没踩过的地方开局、重放模型自己的动作走到卡点前，方块状态就和真的一样")
ap.add_argument("--gain", type=float, default=0.0, help="--from-states 时：从开局往前搜这么多（%%）就停")
ap.add_argument("--zero-fuser2", action="store_true", help="开局清掉跳后减速计时（录像中途开局带着上一跳的减速，真实从头跑不一定有）")
ap.add_argument("--demo-zones", default="", help="按时间跟录像的路段（%%，如 '9.2-9.7,10.4-10.85'）：候选一进段，底子改成从对齐帧起逐帧照录像按键走"
                "（不按进度对齐），直到录像走到段尾那帧。给录像'落地→停住→往回退→助跑→起跳'这种进度不涨、按进度挑的束搜索永远不会往回退的地方用")
ap.add_argument("--zone-look", type=int, default=400, help="束里有候选在 --demo-zones 段内时，往前看多少帧打分（助跑要等它跳过去才看得出好坏）")
a = ap.parse_args()
YI = STATE_FIELDS.index("yaw")
rng = np.random.default_rng(a.seed)

c = Course()
tr = Tracker(c)
L = c.length
AG = None
if a.policy:
    import torch
    from eval_spots import load
    torch.set_num_threads(int(os.environ.get("KZ_TORCH_THREADS", "8")))
    AG = load(a.policy)[0]


def base_actions(obs, st, prog, prev_turn, klead=None):
    if AG is not None:
        import torch
        with torch.no_grad():
            x = torch.as_tensor(obs, device=AG.log_std.device)
            return AG.actor(AG.norm(x)).cpu().numpy().astype(np.float32)
    act = tr.action(tr.frame_at(prog), st[:, YI], prev_turn)
    if klead is not None or a.key_lead != 1:
        ld = a.key_lead if klead is None else klead
        act[:, 1:5] = tr.action(tr.frame_at(prog, lead=ld), st[:, YI], prev_turn)[:, 1:5]
    return act


ZONES = [tuple(float(v) / 100 * L for v in z.split("-")) for z in a.demo_zones.split(",") if z]
ZONE_END_F = [int(tr.frame_at(hi)) for _, hi in ZONES]


def zone_step(tf, tfe, prog):
    """按时间跟录像：tf = 每个候选当前要照的录像帧（-1 = 不在跟），tfe = 跟到哪一帧结束。返回在跟的掩码。"""
    for (lo, hi), fe in zip(ZONES, ZONE_END_F):
        new = (tf < 0) & (prog >= lo) & (prog < hi)
        if new.any():
            tf[new] = tr.frame_at(prog[new]); tfe[new] = fe
    tf[(tf >= 0) & (tf >= tfe)] = -1
    return tf >= 0


if ZONES:
    print("按时间跟录像的路段：" + "，".join(f"{lo / L * 100:.2f}–{hi / L * 100:.2f}%" for lo, hi in ZONES), flush=True)
P, B, H = a.pop, a.beam, a.hist
SEARCH_GPU = os.environ.get("KZ_SEARCH_GPU", "1") not in ("", "0")


class NpGpuSim:
    """GPU 模拟器（kzsim_gpu，和 CPU 版逐位一致）套一层：接口和返回值（numpy）同 kzsim.Sim，搜索代码不用改。"""

    def __init__(self, n, params):
        from kzsim_gpu import GpuSim
        self.g = GpuSim(n, params)

    def __getattr__(self, k):
        return getattr(self.g, k)

    @property
    def mobs(self):
        return self.g.mobs.cpu().numpy()

    @property
    def ep_info(self):
        return self.g.ep_info.cpu().numpy()

    def states(self):
        return self.g.states().cpu().numpy().astype(np.float64)

    def map_progress_all(self):
        return self.g.map_progress_all().cpu().numpy().astype(np.float64)

    def map_step(self, act):
        o, r, d = self.g.map_step(act)
        return o.cpu().numpy(), r.cpu().numpy(), d.cpu().numpy()

    def map_reset_one(self, i, si):
        return self.g.map_reset_one(i, si).cpu().numpy()

    def copy_from(self, src, dst_idx, src_idx):
        self.g.copy_from(src.g, dst_idx, src_idx)


if SEARCH_GPU:
    mk = lambda n: NpGpuSim(n, Params(episode_frames=10 ** 7, auto_reset=0))
    if AG is not None:
        AG = AG.cuda()
    print("搜索用 GPU 模拟器", flush=True)
else:
    mk = lambda n: Sim(n, Params(episode_frames=10 ** 7, auto_reset=0))
W = mk(P)          # 工作
S = mk(B * H)      # 存档：H 个槽，每槽 B 个状态
T = mk(P)          # 块尾暂存
for sm in (W, S, T):
    sm.load_map(c.md)
    sm.set_route(c.route, np.load(a.from_states).astype(np.float32) if a.from_states else c.starts)
    sm.set_offroute(c.route_min_z, 30, 40.0)

pct = np.asarray(c.start_s) / L * 100
si = a.from_row if a.from_states else int(np.argmin(np.abs(pct - a.start)))
for i in range(B * H if a.prefix else B):
    S.map_reset_one(i, si)
    if a.zero_fuser2:
        S.set_state(i, fuser2=0.0)
if a.prefix:
    PA = np.load(a.prefix)[f"a{a.from_row}"]
    for t_ in range(len(PA)):
        S.map_step(np.repeat(PA[t_][None], B * H, 0).astype(np.float32))
    print(f"先重放 {len(PA)} 帧动作 → {S.map_progress_all()[0] / L * 100:.2f}%", flush=True)
goal_s = a.goal / 100 * L
if a.from_states:
    goal_s = min(goal_s, float(S.map_progress_all()[0]) + a.gain / 100 * L)
# 每个束成员的附加信息：上一帧转角、上一帧朝向、轨迹树节点
slot_prev_turn = np.zeros((H, B))
slot_prev_yaw = np.zeros((H, B))
slot_prev_yaw[0] = S.states()[:B, YI]
slot_node = np.full((H, B), -1)
slot_prog = np.zeros((H, B))
slot_tf = np.full((H, B), -1, np.int64); slot_tfe = np.full((H, B), -1, np.int64)   # --demo-zones：按时间跟录像的帧
slot_prog[0] = S.map_progress_all()[:B]
nodes_parent, nodes_O, nodes_A = [], [], []   # 轨迹树：每个节点 = 一块 (obs, act)
cur, depth = 0, 0         # 当前束所在槽
fails, t0 = 0, time.time()
stuck, anchor_depth, anchor_s, n_anchor = 0, 0, (0.0 if a.from_states else float(np.asarray(c.start_s)[si]) - 1), 0
max_depth = 0
best_ever = 0.0


def perturb(n, T_, scale):
    p = np.zeros((n, T_, 6), np.float32)
    if AG is not None:
        w = np.ones(8) / 8
        z = rng.normal(0, 0.15 * scale, (n, T_ + 7))
        p[:, :, 0] = np.stack([np.convolve(r, w, "valid") for r in z])
    else:
        p[:, :, 0] = np.cumsum(rng.normal(0, 0.03 * scale, (n, T_)), axis=1)
    for ch, prob in ((1, 0.02), (2, 0.02), (3, 0.05), (4, 0.03)):
        for i in np.flatnonzero(rng.random(n) < prob * scale * T_ / 10):
            t1 = rng.integers(0, T_)
            p[i, t1:t1 + rng.integers(1, 6), ch] = rng.choice([-2.0, 2.0])
    return p


def backtrack(node):
    O, A = [], []
    while node >= 0:
        O.append(nodes_O[node]); A.append(nodes_A[node]); node = nodes_parent[node]
    return np.concatenate(O[::-1]), np.concatenate(A[::-1])


done_O, done_A = [], []   # 重起之前那些段的轨迹
seg_si = [si]             # 每段的开局点（最后一段可重放恢复）


def save(node, tag=""):
    O, A = backtrack(node)
    if done_O:
        O = np.concatenate(done_O + [O]); A = np.concatenate(done_A + [A])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    lens = [len(x) for x in done_A] + [len(A) - sum(len(x) for x in done_A)]
    np.savez_compressed(a.out, obs=O, act=A, seg_si=np.array(seg_si), seg_len=np.array(lens))
    print(f"  已存 {len(A)} 帧（{len(A) / 100:.1f}s）→ {a.out} {tag}", flush=True)


if a.resume:
    Z = np.load(a.resume)
    sis_ = [int(x) for x in Z["seg_si"]] if "seg_si" in Z else [si]
    lens_ = [int(x) for x in Z["seg_len"]] if "seg_len" in Z else [len(Z["act"])]
    off = sum(lens_[:-1])
    for k in range(len(lens_) - 1):
        o0 = sum(lens_[:k])
        done_O.append(Z["obs"][o0:o0 + lens_[k]]); done_A.append(Z["act"][o0:o0 + lens_[k]])
    lastA, lastO = Z["act"][off:], Z["obs"][off:]
    R = mk(1); R.load_map(c.md); R.set_route(c.route, c.starts); R.set_offroute(c.route_min_z, 30, 40.0)
    R.map_reset_one(0, int(sis_[-1]))
    if a.zero_fuser2:
        R.set_state(0, fuser2=0.0)
    py = R.states()[:, YI].copy(); pt = np.zeros(1)
    for act in lastA:
        _, _, d = R.map_step(act[None])
        st_ = R.states(); pt = np.degrees((st_[:, YI] - py + np.pi) % (2 * np.pi) - np.pi); py = st_[:, YI].copy()
        if d[0]:
            raise SystemExit(f"重放存档时第 {len(done_A)} 段中途结束，不能接着搜")
    S.copy_from(R, np.arange(B), np.zeros(B, int))
    slot_prev_turn[0] = pt[0]; slot_prev_yaw[0] = py[0]; slot_prog[0] = R.map_progress_all()[0]
    nodes_parent.append(-1); nodes_O.append(lastO); nodes_A.append(lastA); slot_node[0] = 0
    seg_si = [int(x) for x in sis_]
    anchor_s = float(np.asarray(c.start_s)[seg_si[-1]])
    print(f"从 {a.resume} 接着搜：{len(Z['act'])} 帧，{len(sis_)} 段，当前 {slot_prog[0, 0] / L * 100:.2f}%", flush=True)

while True:
    if time.time() - t0 > a.max_hours * 3600:
        print("超时退出"); break
    scale = 1.0 + 1.5 * fails
    par = rng.integers(0, B, P)                       # 每个候选的父状态（束内下标）
    W.copy_from(S, np.arange(P), cur * B + par)
    prev_turn = slot_prev_turn[cur, par].copy()
    prev_yaw = slot_prev_yaw[cur, par].copy()
    noise = perturb(P, a.chunk, scale)
    noise[:B] = 0
    par[:B] = np.arange(B)                            # 前 B 个 = 原束不加扰动
    W.copy_from(S, np.arange(B), cur * B + np.arange(B))
    prev_turn[:B] = slot_prev_turn[cur]; prev_yaw[:B] = slot_prev_yaw[cur]
    tf = slot_tf[cur, par].copy(); tfe = slot_tfe[cur, par].copy()
    look = a.look
    if ZONES and any(((slot_prog[cur] >= lo - 0.003 * L) & (slot_prog[cur] < hi)).any() for lo, hi in ZONES) or (tf >= 0).any():
        look = max(a.look, a.zone_look)
    if AG is not None and a.policy_noise > 0:
        std = AG.log_std.exp().detach().cpu().numpy() * a.policy_noise
    # 按键整体错开几帧（卡时机的动作：jumpbug、贴边起跳）：一半候选在 key_lead±3 内随机
    klead = np.full(P, a.key_lead)
    if AG is None:
        sh = rng.random(P) < 0.5
        sh[:B] = False
        klead[sh] = a.key_lead + rng.integers(-3, 4, sh.sum())
    alive = np.ones(P, bool)
    finished = np.zeros(P, bool)
    obs = W.mobs.copy()
    O = np.zeros((P, a.chunk, obs.shape[1]), np.float32)
    A = np.zeros((P, a.chunk, 6), np.float32)
    best = W.map_progress_all().copy()
    for t in range(a.chunk + look):
        st = W.states()
        pg_ = W.map_progress_all()
        act = base_actions(obs, st, pg_, prev_turn, klead if t < a.chunk else None)
        zm = zone_step(tf, tfe, pg_) if ZONES else None
        if zm is not None and zm.any():
            act[zm] = tr.action(tf[zm], st[zm, YI], prev_turn[zm])
        if t < a.chunk:
            act = act + noise[:, t]
            if AG is not None and a.policy_noise > 0:
                act[B:] += rng.normal(0, 1, act[B:].shape).astype(np.float32) * std
            act = np.clip(act, -1, 1)
            O[:, t] = obs; A[:, t] = act
        obs, _, d = W.map_step(act)
        obs = obs.copy()
        if zm is not None:
            tf[zm] += 1
        st = W.states()
        prev_turn = np.degrees((st[:, YI] - prev_yaw + np.pi) % (2 * np.pi) - np.pi)
        prev_yaw = st[:, YI].copy()
        pr = W.map_progress_all()
        best = np.where(alive, np.maximum(best, pr), best)
        dd = d.astype(bool) & alive
        if dd.any():
            reason = W.ep_info[:, 2]
            finished |= dd & (reason == 4)
        alive &= ~d.astype(bool)
        if t == a.chunk - 1:   # 块尾：存状态
            T.copy_from(W, np.arange(P), np.arange(P))
            tail_alive = alive.copy() | finished
            tail_turn, tail_yaw = prev_turn.copy(), prev_yaw.copy()
            tail_prog = pr.copy()
            tail_tf, tail_tfe = tf.copy(), tfe.copy()
        if t >= a.chunk and not alive.any():
            break
    ok = tail_alive
    score = np.where(ok, best + np.where(finished, 1e6, 0) + np.where(alive, 50, 0), -1e9 + best)
    if not ok.any():
        fails += 1
        print(f"[{time.time() - t0:6.0f}s] 第 {depth} 块：全部失败（{best.max() / L * 100:.2f}%），扰动 ×{1 + 1.5 * fails:.1f} 重搜", flush=True)
        if fails >= 4:
            stuck += 1
            back = min(depth - anchor_depth, 3 * stuck, H - 1)
            if a.reanchor and stuck > a.reanchor or back <= 0:
                if a.from_states:
                    print(f"搜不过去：{slot_prog[cur].max() / L * 100:.2f}%，停止"); break
                # 从卡住处稍前的录像状态重起一段
                lead = slot_prog[cur].max()
                cand = np.flatnonzero(np.asarray(c.start_s) <= lead - 0.002 * L)
                nsi = int(cand[-1]) if len(cand) else si
                if np.asarray(c.start_s)[nsi] <= anchor_s:
                    # 往回重起没用（同一处反复卡住，常见于录像剪掉读档的接缝）：跳过这里，从卡点之后的录像状态起
                    nxt_c = np.flatnonzero(np.asarray(c.start_s) > lead + 0.001 * L)
                    if not len(nxt_c):
                        print("后面没有开局点，停止"); break
                    nsi = int(nxt_c[0])
                    print(f"  跳过 {lead / L * 100:.2f}% → {pct[nsi]:.2f}%（这一小段搜不过去，留给训练）", flush=True)
                O_, A_ = backtrack(slot_node[cur, int(np.argmax(slot_prog[cur]))])
                done_O.append(O_); done_A.append(A_)
                for i in range(B):
                    S.map_reset_one(cur * B + i, nsi)
                    if a.zero_fuser2:
                        S.set_state(cur * B + i, fuser2=0.0)
                slot_node[cur] = -1; slot_prev_turn[cur] = 0; slot_tf[cur] = -1
                slot_prev_yaw[cur] = S.states()[cur * B:cur * B + B, YI]
                slot_prog[cur] = S.map_progress_all()[cur * B:cur * B + B]
                anchor_depth, anchor_s, stuck, fails = depth, float(np.asarray(c.start_s)[nsi]), 0, 0
                n_anchor += 1
                seg_si.append(nsi)
                print(f"  卡在 {lead / L * 100:.2f}%：从录像 {pct[nsi]:.2f}% 重起一段（第 {n_anchor} 次重起）", flush=True)
                continue
            cur = (cur - back) % H; depth -= back; fails = 1
            print(f"  退回 {back} 块（第 {depth} 块）", flush=True)
        continue
    fails = 0
    top = np.argsort(-score)[:B]
    top = np.concatenate([top, top[rng.integers(0, len(top), B - len(top))]]) if len(top) < B else top
    nxt = (cur + 1) % H
    S.copy_from(T, nxt * B + np.arange(B), top)
    ids = []
    for j in top:
        nodes_parent.append(int(slot_node[cur, par[j]])); nodes_O.append(O[j]); nodes_A.append(A[j]); ids.append(len(nodes_O) - 1)
    slot_node[nxt] = ids
    slot_prev_turn[nxt] = tail_turn[top]; slot_prev_yaw[nxt] = tail_yaw[top]; slot_prog[nxt] = tail_prog[top]
    slot_tf[nxt] = tail_tf[top]; slot_tfe[nxt] = tail_tfe[top]
    cur, depth = nxt, depth + 1
    if depth > max_depth:   # 走到了新的地方：清掉卡住计数
        max_depth, stuck = depth, 0
    lead = slot_prog[cur].max()
    best_ever = max(best_ever, lead)
    if depth % 10 == 0:
        print(f"[{time.time() - t0:6.0f}s] 第 {depth} 块（{depth * a.chunk / 100:.1f}s）：束最前 {lead / L * 100:.2f}%，"
              f"候选活着 {ok.mean() * 100:.0f}%", flush=True)
    if depth % a.save_every == 0:
        save(slot_node[cur, int(np.argmax(slot_prog[cur]))], f"（{lead / L * 100:.2f}%）")
    if finished[top].any() or lead >= goal_s:
        print(f"到达目标：{lead / L * 100:.2f}%，{depth * a.chunk / 100:.1f}s")
        save(slot_node[cur, int(np.argmax(slot_prog[cur]))], "（最终）")
        break
