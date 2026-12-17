"""地图训练环境：用高手录像构建参考路线和开局状态，封装成 Stable-Baselines3 的 VecEnv。

路线 = 录像里从按开始按钮到按结束按钮的轨迹（每 8 单位取一个点）。
开局 = 录像中的某一帧（位置、速度、视角），只选站立、不卡在实体里的帧。
"""
import math
import os

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv

from demo import IN_DUCK, IN_JUMP
from kzsim import ACT_DIM, END_REASONS, MAP_OBS_DIM, Params, Sim
from mapdata import MapData
from validate_demo import load as load_demo

HERE = os.path.dirname(os.path.abspath(__file__))
# 训练哪张图：环境变量 KZ_MAP（默认 bkz_goldbhop）。每张图：地图文件、主录像（参考路线和开局）、另一份录像（--best-of 分段取长）
MAPS = {
    "bkz_goldbhop": dict(bsp=os.path.join(HERE, "maps", "bkz_goldbhop", "bkz_goldbhop.bsp"),
                         demo=os.path.join(HERE, "demos", "bkz_goldbhop_david38", "bkz_goldbhop_david38_0127.61.dem"),
                         other=os.path.join(HERE, "demos", "bkz_goldbhop_topoviygus", "bkz_goldbhop_topoviygus_0125.32.dem")),
    # 雪地图：直接用世界记录（topoviygus 51.45）当参考路线，akkuratist（54.47）做分段取长
    "cg_coldbhop_v2": dict(bsp=os.path.join(HERE, "maps", "cg_coldbhop_v2", "cg_coldbhop_v2.bsp"),
                           demo=os.path.join(HERE, "demos", "cg_coldbhop_v2_topoviygus", "cg_coldbhop_v2_topoviygus_0051.45.dem"),
                           other=os.path.join(HERE, "demos", "cg_coldbhop_v2_akkuratist", "cg_coldbhop_v2_akkuratist_0054.47.dem")),
    # cg_beginner：攀岩图（Easy，Cosy-Climbing），世界记录 topoviygus 2:07.60；第二份 Hartelion 2:24.45（KZ-Rush）
    "cg_beginner": dict(bsp=os.path.join(HERE, "maps", "cg_beginner", "cg_beginner.bsp"),
                        demo=os.path.join(HERE, "demos", "cg_beginner_topoviygus", "cg_beginner_topoviygus_0207.60.dem"),
                        other=os.path.join(HERE, "demos", "cg_beginner_Hartelion", "cg_beginner_Hartelion_0224.45.dem")),
    # cd_bhop：世界记录 L377 1:47.65（Cosy-Climbing）当参考路线；暂时没有第二份录像，other 也用它
    "cd_bhop": dict(bsp=os.path.join(HERE, "maps", "cd_bhop", "cd_bhop.bsp"),
                    demo=os.path.join(HERE, "demos", "cd_bhop_L377", "cd_bhop_L377_0147.65.dem"),
                    other=os.path.join(HERE, "demos", "cd_bhop_L377", "cd_bhop_L377_0147.65.dem")),
    # kzbr_underground：世界记录 topoviygus 3:48.36（Cosy-Climbing），只有这一份录像
    "kzbr_underground": dict(bsp=os.path.join(HERE, "maps", "kzbr_underground", "kzbr_underground.bsp"),
                             demo=os.path.join(HERE, "demos", "kzbr_underground_topoviygus", "kzbr_underground_topoviygus_0348.36.dem"),
                             other=os.path.join(HERE, "demos", "kzbr_underground_topoviygus", "kzbr_underground_topoviygus_0348.36.dem"),
                             cut_retries=True, unloop=True,
                             # 70.0–77.0 秒：WR 先跳上南边柱子（button_target *57，站 z164）再借高度跳上北边柱子 *58（z176）。
                             # 这段回到了 70 秒附近的位置，会被当成往返删掉，路线就直接从 z141 指向 z176 的柱子（跳不上去，AI 卡在 60%）。保留它。
                             unloop_keep=[(70.0, 77.0)]),  # 录像里掉下去重来了 30 次，剪掉只留成功的那遍（228 秒 → 113 秒）
    # bkz_volcanobhop：世界记录 paslalala 1:34.99（xtreme-jumps / kreedz.com），只有这一份录像
    # cg_arizonabhop：世界纪录 topoviygus 1:31.37（kreedz，12-10 下载）
    "cg_arizonabhop": dict(bsp=os.path.join(HERE, "maps", "cg_arizonabhop", "cg_arizonabhop.bsp"),
                           demo=os.path.join(HERE, "demos", "cg_arizonabhop_topoviygus", "cg_arizonabhop_topoviygus_0131.37.dem"),
                           other=os.path.join(HERE, "demos", "cg_arizonabhop_topoviygus", "cg_arizonabhop_topoviygus_0131.37.dem")),
    # hb_promax：世界纪录 topoviygus 0:51.18（kreedz，12-13 下载；攀岩、入门、短图）
    "hb_promax": dict(bsp=os.path.join(HERE, "maps", "hb_promax", "hb_promax.bsp"),
                      demo=os.path.join(HERE, "demos", "hb_promax_topoviygus", "hb_promax_topoviygus_0051.18.dem"),
                      other=os.path.join(HERE, "demos", "hb_promax_topoviygus", "hb_promax_topoviygus_0051.18.dem")),
    # kz_synergy_x：世界纪录 topoviygus 3:08.16（kreedz）
    # kzray_rocky-bhop：录像 outside 1:44.30（12-15 本机训练）
    "kzray_rocky-bhop": dict(cut_retries=True, portals=True, bsp=os.path.join(HERE, "maps", "kzray_rocky-bhop", "kzray_rocky-bhop.bsp"),
                      demo=os.path.join(HERE, "demos", "kzray_rocky-bhop_outside", "kzray_rocky-bhop_outside_0144.30.dem"),
                      other=os.path.join(HERE, "demos", "kzray_rocky-bhop_outside", "kzray_rocky-bhop_outside_0144.30.dem")),
    "kz_synergy_x": dict(cut_retries=True, portals=True, tele_keep=(368,), run_start=236, timer_press=(-402.0, -3086.0, -3756.0), prefix_demo="runs/search/syn_prefix.npz", cut_seams=[((11.79, 12.39), (12.73, 13.33)), ((85.88, 86.48), (88.62, 89.22))],  # 12-15 19:10 撤第三刀 79.54–79.73%：那不是重试，是先踩 *142 板子让它缩进墙、等它伸回来时站上去被送到台阶（捷径前半段）  # 12-15 14:50 撤掉路线拼接（搜索线把移动平台的碰巧时机固定进路线）
                          # 第 3 刀 12-15 用户："过不去就剪"：82% 原地朝墙跳没上去那下（验证 2/3），r13–r30 一直卡 82.16%  # 12-15 用户同意：route_audit [2] 12.1–13.0% 捷径（含 [0] 回头）、[1] 86.2–88.9% 回头，3/3 能过；[3][4] 大捷径是跳关不剪
                          # 368 帧：出生处按按钮开闸门后穿过的传送门，不是掉坑；路线从按完 but1 折返回来的 236 帧开始（训练里闸门当作已开，游戏里插件替 AI 按 but1）
                         bsp=os.path.join(HERE, "maps", "kz_synergy_x", "kz_synergy_x.bsp"),
                         demo=os.path.join(HERE, "demos", "kz_synergy_x_topoviygus", "kz_synergy_x_topoviygus_0308.16.dem"),
                         other=os.path.join(HERE, "demos", "kz_synergy_x_topoviygus", "kz_synergy_x_topoviygus_0308.16.dem")),
    # j2s_4floors：世界纪录 topoviygus 1:54.12（kreedz）；要开枪打碎东西进管道（12-16 用户：照录像怎么开枪就怎么学）
    "j2s_4floors": dict(bsp=os.path.join(HERE, "maps", "j2s_4floors", "j2s_4floors.bsp"),
                        demo=os.path.join(HERE, "demos", "j2s_4floors_topoviygus", "j2s_4floors_topoviygus_0154.12.dem"),
                        other=os.path.join(HERE, "demos", "j2s_4floors_topoviygus", "j2s_4floors_topoviygus_0154.12.dem")),
    # hfr_unshape：世界纪录 topoviygus 8:17.37（Bhop，Middle）；录像里掉下去被传回重来很多次 → 剪掉（12-16）
    # vLy_nantu2_d（12-17）：没有纪录录像，路线 = 路标折线假录像（nt2_wpdemo.py 生成，先只有第一关）
    "vLy_nantu2_d": dict(portals=True, bsp=os.path.join(HERE, "maps", "vLy_nantu2_d", "vLy_nantu2_d.bsp"),
                         demo=os.environ.get("NT2_DEMO", os.path.join(HERE, "runs", "nt2", "wpdemo.npz")), other=os.environ.get("NT2_DEMO", os.path.join(HERE, "runs", "nt2", "wpdemo.npz"))),
    "hfr_unshape": dict(cut_retries=True, retry_near=80.0, cut_seams=[((19.24, 19.51), (23.32, 23.43)), ((38.60, 38.6135), (38.6136, 38.64))], portals=True,   # 12-17 用户：剪后 44 s 处掉进坑底没被传送、连跳上去失败 3 次 → 只留最后一次；91–99.5 s 挂在梯子上不动 8.5 s 也是失误
                        bsp=os.path.join(HERE, "maps", "hfr_unshape", "hfr_unshape.bsp"),
                        demo=os.path.join(HERE, "demos", "hfr_unshape_topoviygus", "hfr_unshape_topoviygus_0817.37.dem"),
                        other=os.path.join(HERE, "demos", "hfr_unshape_topoviygus", "hfr_unshape_topoviygus_0817.37.dem")),
    # j2s_4tunnels：世界纪录 topoviygus 2:58.35（kreedz，12-10 下载）
    "j2s_4tunnels": dict(bsp=os.path.join(HERE, "maps", "j2s_4tunnels", "j2s_4tunnels.bsp"),
                         demo=os.path.join(HERE, "demos", "j2s_4tunnels_topoviygus", "j2s_4tunnels_topoviygus_0258.35.dem"),
                         other=os.path.join(HERE, "demos", "j2s_4tunnels_topoviygus", "j2s_4tunnels_topoviygus_0258.35.dem")),
    "bkz_volcanobhop": dict(bsp=os.path.join(HERE, "maps", "bkz_volcanobhop", "bkz_volcanobhop.bsp"),
                            demo=os.path.join(HERE, "demos", "bkz_volcanobhop_paslalala", "bkz_volcanobhop_paslalala_0134.99.dem"),
                            other=os.path.join(HERE, "demos", "bkz_volcanobhop_paslalala", "bkz_volcanobhop_paslalala_0134.99.dem")),
    # 云机训练用（世界纪录 topoviygus，kreedz.com）
    # 世界纪录在 57 秒掉下去一次（被传回 2 秒前的位置），剪掉只留一次性跑过的
    "kz_megabhop": dict(cut_retries=True, tele_info_target=True,
               bsp=os.path.join(HERE, "maps", "kz_megabhop", "kz_megabhop.bsp"),
               demo=os.path.join(HERE, "demos", "kz_megabhop_topoviygus", "kz_megabhop_topoviygus_0128.37.dem"),
               other=os.path.join(HERE, "demos", "kz_megabhop_topoviygus", "kz_megabhop_topoviygus_0128.37.dem")),
    "kzsca_snakebhop": dict(bsp=os.path.join(HERE, "maps", "kzsca_snakebhop", "kzsca_snakebhop.bsp"),
               demo=os.path.join(HERE, "demos", "kzsca_snakebhop_topoviygus", "kzsca_snakebhop_topoviygus_0107.72.dem"),
               other=os.path.join(HERE, "demos", "kzsca_snakebhop_topoviygus", "kzsca_snakebhop_topoviygus_0107.72.dem")),
    # mojito_xiaoheifenbhop：kreedz 世界纪录 paslalala 25:46.73（带存档点 27 cp / 243 gc，MPBHOP 方块不下沉）。
    # 剪掉读档和掉落重来后剩 3:48 一次性跑完的路线
    "mojito_xiaoheifenbhop": dict(cut_rewind=True, portals=True, cut_seams=[((1.449, 1.949), (2.056, 2.556)), ((16.389, 16.889), (18.974, 19.474)), ((25.29, 25.79), (25.854, 26.354)), ((27.86, 28.36), (28.481, 28.981)), ((28.889, 29.389), (29.378, 29.878)), ((32.155, 32.655), (32.62, 33.12)), ((53.338, 53.838), (53.885, 54.385)), ((76.145, 76.645), (76.569, 77.069)), ((85.491, 85.991), (86.1, 86.6))],   # 12-13 用户指出的 9 处补救绕圈，逐处搜索验证能直接过（云端同款）
               bsp=os.path.join(HERE, "maps", "mojito_xiaoheifenbhop", "mojito_xiaoheifenbhop.bsp"),
               demo=os.path.join(HERE, "demos", "mojito_xiaoheifenbhop_paslalala", "mojito_xiaoheifenbhop_paslalala_2546.73.dem"),
               other=os.path.join(HERE, "demos", "mojito_xiaoheifenbhop_paslalala", "mojito_xiaoheifenbhop_paslalala_2546.73.dem")),
    # dyd_bhop：Extreme，Cosy-Climbing 世界纪录 patchouli 3:20.85（kz-rush 服务器 Pro 纪录 topoviygus 2:54.43 没有 demo）
    # 录像里失误 6 次（5 次掉下去被传回、19 秒处 1 次踩到传送被送回），cut_retries="seam" 运动中无缝剪掉
    # 31–33.6%：录像的线在模拟器里复现不了（急转弯落点偏），模型照录像路线点走会偏到内侧掉下去 → 换成接力搜索跑通的线
    # 84–86%：录像在横移方块上折返绕了一圈（失误，用户 12-12 确认）→ cut_seams 剪掉，直接连跳过去
    "dyd_bhop": dict(cut_retries="seam", splice_chain=("runs/search/dyd_chain_demo.npz", 31.0, 33.6),
               cut_seams=[((85.0, 85.7), (85.9, 86.6)), ((31.9, 32.9), (32.6, 33.8)), ((74.2, 74.42), (75.72, 75.95))],   # 74.9%：录像站在下沉方块上被带下去、再坐升降台回来（失误，用户 12-12 确认）→ 直接连跳过去；32–33%：踩完 61、62 号柱子又绕回来再踩一遍（用户 12-12 确认是失误）→ 61→62→63 直接连跳
               bsp=os.path.join(HERE, "maps", "dyd_bhop", "dyd_bhop.bsp"),
               demo=os.path.join(HERE, "demos", "dyd_bhop_patchouli", "dyd_bhop_patchouli_0320.85.dem"),
               other=os.path.join(HERE, "demos", "dyd_bhop_patchouli", "dyd_bhop_patchouli_0320.85.dem")),
    # vLy_nantu_d：simen.cn 服务器纪录回放（tilut 43:58，读档 1365 次，MPBHOP），剪掉读档/掉落/站着不动后约 11.6 分钟；有梯子
    "vLy_nantu_d": dict(cut_rewind=True, portals=True, cut_seams=[((4.83, 5.43), (5.32, 5.92)), ((21.72, 22.32), (22.19, 22.79)), ((38.78, 39.38), (39.24, 39.84)), ((55.93, 56.53), (56.41, 57.01)), ((57.28, 57.88), (58.99, 59.59)), ((72.82, 73.42), (73.27, 73.87)), ((76.45, 77.05), (76.94, 77.54))],   # 12-13 route_audit 验证 2/2 能直接过的 7 处回头（攀岩图掉高度=失误）；脆弱 6 处和捷径不剪
               bsp=os.path.join(HERE, "maps", "vLy_nantu_d", "vLy_nantu_d.bsp"),
               demo=os.path.join(HERE, "demos", "vLy_nantu_d_sr", "vLy_nantu_d.srb"),
               other=os.path.join(HERE, "demos", "vLy_nantu_d_sr", "vLy_nantu_d.srb")),
    # cd_666：simen.cn 服务器纪录 Libra 7:39.05（0 读档，掉进传送区被传回约 12 次），有梯子、滑坡、128 个 bhop 方块
    # 8.5–8.9%（Libra 31.7–33.4 s）：LJ 落到平台后又往前多跳一下、停住、掉头跑回来（失误，用户 12-12 确认）→ 剪掉；LJ 贴墙飞、只能蹲着落在平台角 (1673,1759)，这部分照录像保留，从落地那帧剪
    "cd_666": dict(cut_rewind=True, portals=True, cut_seams=[((16.24, 16.84), (16.79, 17.39)), ((51.26, 51.86), (57.04, 57.64)), ((62.36, 62.96), (63.02, 63.62)), ((66.05, 66.65), (66.8, 67.4)), ((89.66, 90.26), (95.81, 96.41))],  # 12-13 route_audit 3/3 能直接过的 5 处绕路（[2][9][11][12][15]，省约 69 s），用户同意剪； 12-13 用户：恢复录像回跑（落角后没助跑跳不上 9.23% 平台）；剪接版见 mapenv.py.bak_cdseam 之后的记录
               bsp=os.path.join(HERE, "maps", "cd_666", "cd_666.bsp"),
               demo=os.path.join(HERE, "demos", "cd_666_Libra", "cd_666.srb"),
               other=os.path.join(HERE, "demos", "cd_666_Libra", "cd_666.srb")),
}
MAP_NAME = os.environ.get("KZ_MAP", "bkz_goldbhop") or "bkz_goldbhop"
DEFAULT_MAP = MAPS[MAP_NAME]["bsp"]
# 参考路线和开局状态来自这份录像（观测里的"前方路线点"按它算，模型和路线是绑定的）。
# 试过换成世界记录的路线（runs/wr2、best1）：AI 的连跳节奏乱了，180M 步都没恢复（完赛 0%），所以换回 david38；
# 世界记录更快的动作通过 ppo.py --best-of WR_DEMO 分段模仿来学
DEFAULT_DEMO = MAPS[MAP_NAME]["demo"]
OTHER_DEMO = MAPS[MAP_NAME]["other"]
WR_DEMO = MAPS["bkz_goldbhop"]["other"]  # goldbhop 世界记录（拼接用）
OLD_DEMO = DEFAULT_DEMO
# 拼接路线：攀岩段（训练路线 54.87%–60.75%）换成世界纪录的线路。david38 在这段落地停留多、少跳一次（7.07 秒 vs 5.94 秒），
# AI 观测里的"前方路线点"跟着 david38 走，怎么罚也学不会世界纪录的多连跳；换成世界纪录的线路后，前方路线点指着它的连跳路线。
# 两个拼接点都选在两人状态几乎相同的帧（位置差 1.1/3.9，速度差 0.9/31）。帧号相对各自录像按开始按钮那一帧（k0）。
# 环境变量 KZ_ROUTE=david 可以改回纯 david38 路线（老模型 rls2 等就是在它上面训练的）。
# (另一份录像, 主录像切出帧, 另一份切入帧, 另一份切出帧, 主录像切回帧)；拼接点由 find_seams.py 找出
SPLICES = [
    (WR_DEMO, 3297, 3264, 3665, 3730),  # 38.99%–44.62%：世界纪录跳得更远（4 跳 vs 5 跳），4.01s vs 4.33s
    (WR_DEMO, 4650, 4575, 5169, 5357),  # 攀岩段 54.87%–60.75%：多连跳，5.94s vs 7.07s
    (WR_DEMO, 7070, 6869, 7353, 7590),  # 长条板子 80.72%–86.75%：世界纪录直接连跳过去（在地上 2% vs 13%），4.84s vs 5.20s
]


def default_splices():
    if MAP_NAME != "bkz_goldbhop" or os.environ.get("KZ_ROUTE", "").lower() == "david":
        return []
    return SPLICES


def splice_demo(D, splices):
    """按 SPLICES 把另一份录像的某一段替换进主录像，返回新的录像字典（字段和 load_demo 一样）。"""
    k0 = find_run(D)[0]
    # 从后往前拼：帧号都是相对原始录像的，先拼后面的段，前面段的帧号就不会被移位
    for path, a, wa, wb, b in sorted(splices, key=lambda s: -s[1]):
        D2 = load_demo(path)
        w0 = find_run(D2)[0]
        out = {}
        for key, v in D.items():
            if isinstance(v, np.ndarray) and len(v) == len(D["org"]):
                out[key] = np.concatenate([v[:k0 + a], D2[key][w0 + wa:w0 + wb], v[k0 + b:]])
            else:
                out[key] = v
        out["n"] = len(out["org"])
        D = out
    return D


def splice_chain(D, npz, lo_pct, hi_pct):
    """把参考路线 lo–hi%（按录像路程）这一段换成接力搜索在模拟器里跑通的线（make_chain_demo.py 生成的 npz）。
    两头各找位置+速度最接近的一对帧接上（同 SPLICES 的拼接点选法）。"""
    p = npz if os.path.isabs(npz) else os.path.join(HERE, npz)
    if not os.path.exists(p):
        print(f"没有 {npz}，路线不拼接")
        return D
    C = dict(np.load(p))
    k0, k1 = find_run(D)
    o = D["org"]
    cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(o[k0:k1 + 1], axis=0), axis=1))])
    pct = cum / cum[-1] * 100

    def best(k_lo, k_hi, c_lo, c_hi):
        A_ = np.arange(k_lo, k_hi); B_ = np.arange(c_lo, min(c_hi, len(C["org"])))
        dp = np.linalg.norm(o[A_][:, None] - C["org"][B_][None], axis=2) + 0.1 * np.linalg.norm(D["vel"][A_][:, None] - C["vel"][B_][None], axis=2)
        i, j = np.unravel_index(np.argmin(dp), dp.shape)
        return int(A_[i]), int(B_[j]), float(dp[i, j])
    ka = k0 + int(np.searchsorted(pct, lo_pct)); kb = k0 + int(np.searchsorted(pct, hi_pct))
    cc = np.linalg.norm(C["org"] - o[ka], axis=1).argmin(); cd = np.linalg.norm(C["org"] - o[kb], axis=1).argmin()
    a, wa, ea = best(ka - 60, ka + 60, max(0, cc - 150), cc + 150)
    b, wb, eb = best(kb - 60, kb + 60, max(0, cd - 150), cd + 150)
    out = {}
    for key, v in D.items():
        if isinstance(v, np.ndarray) and len(v) == len(o):
            if key in C:
                mid = C[key][wa:wb].astype(v.dtype)
            elif key == "msec":
                mid = np.full(wb - wa, 10.0)
            else:   # pitch / vh 等：用录像这一段两头的值
                mid = np.interp(np.linspace(0, 1, wb - wa), np.linspace(0, 1, b - a), v[a:b]).astype(v.dtype)
            out[key] = np.concatenate([v[:a], mid, v[b:]])
        else:
            out[key] = v
    out["n"] = len(out["org"])
    print(f"路线 {lo_pct}–{hi_pct}% 换成接力搜索的线：录像帧 {a}–{b}（{(b - a) / 100:.2f}s）→ 搜索帧 {wa}–{wb}（{(wb - wa) / 100:.2f}s），接缝误差 {ea:.1f} / {eb:.1f}")
    return out


def cut_seam(D, cuts):
    """剪掉录像里的折返（失误）：每处在 a_pct 区间和 b_pct 区间（按剪之前的录像路程 %）里各找一帧，位置 + 0.1×速度最接近的一对，删掉中间。
    cuts = [(a_pct, b_pct), ...]，全部按同一份（剪之前的）录像算百分比，一起剪。"""
    k0, k1 = find_run(D)
    o = D["org"]; v = D["vel"]
    cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(o[k0:k1 + 1], axis=0), axis=1))])
    pct = cum / cum[-1] * 100
    keep = np.ones(len(o), bool)
    for a_pct, b_pct in cuts:
        A_ = k0 + np.flatnonzero((pct >= a_pct[0]) & (pct <= a_pct[1])); B_ = k0 + np.flatnonzero((pct >= b_pct[0]) & (pct <= b_pct[1]))
        dp = np.linalg.norm(o[A_][:, None] - o[B_][None], axis=2) + 0.1 * np.linalg.norm(v[A_][:, None] - v[B_][None], axis=2)
        dp[B_[None] - A_[:, None] < 100] = np.inf   # 两帧至少隔 1 秒（是两次经过，不是同一次的相邻帧）
        i, j = np.unravel_index(np.argmin(dp), dp.shape); a, b = int(A_[i]), int(B_[j])
        keep[a + 1:b] = False
        print(f"剪掉录像折返 {pct[a - k0]:.2f}–{pct[b - k0]:.2f}%：帧 {a}–{b}（{(b - a) / 100:.2f}s），接缝误差 {dp[i, j]:.1f}，位置 {o[a].round(0)} → {o[b].round(0)}")
    keep = np.flatnonzero(keep)
    out = {key: (val[keep] if isinstance(val, np.ndarray) and len(val) == len(o) else val) for key, val in D.items()}
    out["n"] = len(keep)
    return out


def _stop_box(map_name):
    """地图的结束按钮包围盒（func_button → counter_off），没登记的地图返回 None。"""
    m = MAPS.get(map_name)
    if not m or not os.path.exists(m["bsp"]):
        return None
    from bsp import BSP
    b = BSP(m["bsp"])
    for e in b.entities:
        if e.get("classname") == "func_button" and e.get("target") == "counter_off":
            mm = b.model_of_entity(e)
            return np.array(mm.mins), np.array(mm.maxs)
    return None


def find_run(D):
    """录像里"按开始按钮"到"按结束按钮"的帧范围（按 use 键的第一段和最后一段）。
    有的录像跑完后又在别处按了 E（cd_bhop 的 L377 多了 5 秒）：最后一次按 E 离结束按钮超过 64 时，
    改用第一次在结束按钮可按范围（最近点 ≤ 64）内按 E 的那一帧。"""
    use = np.flatnonzero(D["btn"] & 32)
    k0, k1 = int(use[0]), int(use[-1])
    box = _stop_box(D.get("map_name", ""))
    if box is not None:
        dist = lambda k: np.linalg.norm(D["org"][k] - np.clip(D["org"][k], *box))
        if dist(k1) > 64:
            near = [int(k) for k in use if dist(k) <= 64]
            if near:
                k1 = near[0]
    return k0, k1


def load_route_demo(demo_path, map_path=None):
    """读录像；登记了 cut_retries 的地图，把掉下去重来的片段剪掉（路线必须一次性跑完，不能有存档）。"""
    D = load_demo(demo_path)
    m = next((v for v in MAPS.values() if os.path.normcase(os.path.abspath(v["demo"])) == os.path.normcase(os.path.abspath(demo_path))), None)
    if m and m.get("run_start"):  # 路线起点改到录像第 run_start 帧（例如出生处先去按按钮再折返：从折返后开始）
        F = int(m["run_start"]); D["btn"] = D["btn"].copy(); D["btn"][:F] &= ~32; D["btn"][F] |= 32
    if m and m.get("cut_rewind"):  # 带存档点的录像：剪掉读档和掉下去被传回的片段
        from cut_rewind import cut
        k0, k1 = find_run(D)
        D = cut(D, k0, k1, last=m.get("cut_rewind") == "last")   # 12-16 "last"：每处只留最后一次读档跳过去（新图都用这个；旧图 True 不变，路线百分比/cut_seams 不动）
    if m and m.get("cut_retries"):
        from cut_retries import cut_retries, teleport_dests
        k0, k1 = find_run(D)
        dests = teleport_dests(MapData(map_path or m["bsp"]))
        if m.get("tele_info_target"):  # 有的图 trigger_teleport 指向 info_target（mapdata 只认 info_teleport_destination），剪辑时也算上
            from bsp import BSP
            ents = BSP(map_path or m["bsp"]).entities
            names = {e.get("target") for e in ents if e.get("classname") == "trigger_teleport"}
            extra = [[*map(float, e["origin"].split())] for e in ents if e.get("classname") == "info_target" and e.get("targetname") in names and "origin" in e]
            extra = np.array([[x, y, z + 36] for x, y, z in extra], np.float64).reshape(-1, 3)
            dests = np.concatenate([dests.reshape(-1, 3), extra])
        if m.get("cut_retries") == "seam":  # 每次传送都是失误，运动中找最接近的一对帧接上
            from cut_retries import cut_retries_seam
            D = cut_retries_seam(D, k0, k1, np.unique(dests, axis=0))
        else:
            D = cut_retries(D, k0, k1, np.unique(dests, axis=0), m.get("tele_keep", ()), m.get("retry_near", 0.0))
    if m and m.get("run_start"):  # 起点之前的帧整段切掉（起点 = 第 0 帧）：demo_s 从起点算，很多工具直接用录像帧号查它，起点帧号大了会错位
        F = find_run(D)[0]; n0 = len(D["org"])
        D = {key: (v[F:] if isinstance(v, np.ndarray) and len(v) == n0 else v) for key, v in D.items()}; D["n"] = len(D["org"])
    if m and m.get("splice_chain") and os.environ.get("KZ_NO_CHAIN_SPLICE", "") in ("", "0"):
        D = splice_chain(D, *m["splice_chain"])
    seams = m.get("cut_seams") if m else None
    if m and os.environ.get("KZ_CUT_SEAMS", ""):   # route_audit.py 验证候选剪辑用：JSON [[[a0,a1],[b0,b1]],...]，覆盖登记的 cut_seams（"[]" = 不剪）
        import json
        seams = json.loads(os.environ["KZ_CUT_SEAMS"])
    if seams and os.environ.get("KZ_NO_CUT_SEAMS", "") in ("", "0"):
        ncut = int(os.environ.get("KZ_CUT_SEAMS_N", "99"))   # 只剪前 n 处（重映射旧数据时用）
        D = cut_seam(D, seams[:ncut])
    if m and m.get("prefix_demo") and os.environ.get("KZ_NO_PREFIX", "") in ("", "0"):
        D = prefix_demo(D, m["prefix_demo"])
    return D


def prefix_demo(D, npz):
    """路线最前面接一段模拟器里跑出来的开局（make_syn_prefix.py）：在录像开头 150 帧里找位置 + 0.1×速度最接近开局末尾的一帧接上。
    synergy 12-15 用户：闸门手动先按好，AI 从高台起跑、跳下去路过计时按钮按 E、不停连跳穿过闸门。"""
    p = npz if os.path.isabs(npz) else os.path.join(HERE, npz)
    if not os.path.exists(p):
        print(f"没有 {npz}，路线不接开局")
        return D
    C = dict(np.load(p)); n = len(D["org"]); k0 = find_run(D)[0]
    A_ = np.arange(k0, min(n, k0 + 150)); B_ = np.arange(max(0, len(C["org"]) - 40), len(C["org"]))
    dp = np.linalg.norm(D["org"][A_][:, None] - C["org"][B_][None], axis=2) + 0.1 * np.linalg.norm(D["vel"][A_][:, None] - C["vel"][B_][None], axis=2)
    i, j = np.unravel_index(np.argmin(dp), dp.shape); k, w = int(A_[i]), int(B_[j])
    out = {}
    for key, v in D.items():
        if isinstance(v, np.ndarray) and len(v) == n:
            if key in C:
                mid = C[key][:w + 1].astype(v.dtype)
            else:
                mid = np.repeat(v[k:k + 1], w + 1, axis=0)
            tail = v[k + 1:].copy()
            if key == "btn":
                tail = tail & ~32 if k0 >= k else tail
                tail[:max(0, k0 - k)] &= ~32
            out[key] = np.concatenate([mid, tail])
        else:
            out[key] = v
    out["n"] = len(out["org"])
    print(f"路线前接开局 {npz}：开局 {w + 1} 帧，接到录像第 {k - k0} 帧（{(k - k0) / 100:.2f}s 之后），接缝误差 {dp[i, j]:.1f}")
    return out


def unloop_frames(pos, radius=16.0, lookback=700.0, keep=()):
    """去掉录像里"冲过头 → 退回去 → 再往前"的往返（助跑用），返回保留的帧号（升序）。
    新的一帧回到了不久前（路线长度 lookback 以内）经过的地方（3D 距离 < radius），而中间绕了一圈，
    就把这一圈删掉。连跳的 AI 不会退回去，路线要是保留往返，它直着过去会被判跟丢路线。"""
    K, S = [0], [0.0]
    for i in range(1, len(pos)):
        cut = None
        e = len(K) - 1
        while e > 0 and S[-1] - S[e] <= lookback:
            e -= 1
            d = float(np.linalg.norm(pos[i] - pos[K[e]]))
            if d < radius and S[-1] - S[e] > d + 48.0:
                if any(K[e] < b and i > a for a, b in keep):   # 要删的帧碰到保留区间：不删
                    continue
                cut = e
        if cut is not None:
            del K[cut + 1:], S[cut + 1:]
        S.append(S[-1] + float(np.linalg.norm(pos[i] - pos[K[-1]])))
        K.append(i)
    return np.array(K)


def _map_entry(demo_path):
    return next((v for v in MAPS.values() if os.path.normcase(os.path.abspath(v["demo"])) == os.path.normcase(os.path.abspath(demo_path))), None)


class Course:
    """一张图 + 一条参考路线 + 一组开局状态。"""

    def __init__(self, map_path=DEFAULT_MAP, demo_path=DEFAULT_DEMO, spacing=8.0, splices="auto"):
        self.md = MapData(map_path)
        D = load_route_demo(demo_path, map_path)
        if splices == "auto":  # 只给默认的训练路线拼接（另一份录像单独加载时保持原样）
            splices = default_splices() if demo_path == DEFAULT_DEMO else []
        if splices:
            D = splice_demo(D, splices)
        self.spliced = bool(splices)
        self.D = D
        k0, k1 = find_run(D)
        self.k0, self.k1 = k0, k1
        pos = D["org"][k0:k1 + 1]
        m = _map_entry(demo_path)
        if m and m.get("unloop"):
            # 路线只用去掉往返后的帧；被删掉的帧（往返中）进度算作往返起点的进度
            keep = unloop_frames(pos, keep=[(int(a * 100), int(b * 100)) for a, b in m.get("unloop_keep", [])])
            kp = pos[keep]
            s_keep = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(kp, axis=0), axis=1))])
            last = np.searchsorted(keep, np.arange(len(pos)), side="right") - 1
            s_frame = s_keep[last]
            self.n_unlooped = len(pos) - len(keep)
            pos, s_route = kp, s_keep
        else:
            seg = np.linalg.norm(np.diff(pos, axis=0), axis=1)
            if m and m.get("portals"):  # 换关传送：瞬移的距离不算路程（否则路线凭空多出几千单位穿墙的直线）
                seg = np.where(seg > 300, 0.0, seg)
            s_frame = np.concatenate([[0], np.cumsum(seg)])
            s_route = s_frame
            self.n_unlooped = 0
        # 按弧长等距重采样
        s_grid = np.arange(0, s_route[-1], spacing)
        route = np.stack([np.interp(s_grid, s_route, pos[:, c]) for c in range(3)] + [s_grid], axis=1)
        self.route = route.astype(np.float32)
        self.portals = np.zeros((0, 4), np.int32)
        _rmode = os.environ.get("KZ_RESIDUAL", "0")
        if m and m.get("portals"):
            self.portals = self._find_portals(pos, s_frame, spacing)
            import kzsim as _kz
            _kz.PORTALS = (len(self.route), self.portals)
        self.length = float(s_grid[-1])
        self.demo_s = s_frame  # 录像每一帧对应的进度
        hs = np.hypot(D["vel"][k0:k1 + 1, 0], D["vel"][k0:k1 + 1, 1])
        self.route_speed = np.interp(s_grid, s_frame, hs).astype(np.float32)  # 每个路线点上高手的水平速度
        # 每个路线点前后 96 单位内录像的最低高度（偏离路线判定用：比这还低很多 = 掉到了下层）
        z = self.route[:, 2]
        w = int(96 // spacing)
        zp = np.pad(z, w, mode="edge")
        self.route_min_z = np.lib.stride_tricks.sliding_window_view(zp, 2 * w + 1).min(axis=1).astype(np.float32)
        self.demo_frames = k1 - k0

        # 开局：站立、不卡在实体里（门全在原位时），最后 2 秒以内的不要
        probe = Sim(1, Params())
        probe.load_map(self.md)
        starts, start_s, self.start_frames = [], [], []
        btn, vh = D["btn"], D["vh"]
        self.n_duck_starts = 0
        for k in range(k0 + 1, k1 - 200):
            # 只要"完全站着"或"完全蹲着且按着蹲"的帧；下蹲/起身过渡中的帧状态复杂，跳过
            standing = not ((btn[k] | btn[k - 1]) & IN_DUCK) and vh[k] >= 16 and vh[k - 1] >= 16
            ducked = (btn[k] & btn[k - 1] & IN_DUCK) and abs(vh[k] - 12) < 0.01 and abs(vh[k - 1] - 12) < 0.01
            if not (standing or ducked):
                continue
            o, v = D["org"][k], D["vel"][k]
            probe.set_state(usehull=1.0 if ducked else 0.0)
            if probe.trace(o, o)["startsolid"]:
                continue
            s = s_frame[k - k0]
            idx = max(0, min(len(route) - 2, int(s // spacing)))
            starts.append([*o, *v, math.radians(D["yaw"][k]), 1.0 if D["og"][k] else 0.0,
                           D["fuser2"][k], 1.0 if btn[k] & IN_JUMP else 0.0, idx, 1.0 if ducked else 0.0])
            start_s.append(s)
            self.start_frames.append(k)
            self.n_duck_starts += bool(ducked)
        self.starts = np.array(starts, np.float32)
        # 12-16 用户：synergy 要从闸门按钮旁的高台起跑（路过计时按钮按 E、一直连跳进传送门）。前接开局的第一帧（高台上站着）
        # 放成第 0 号开局：评估 / 导出都从这里开跑。之前开局全从路线点 46（已跳下、过了计时按钮）开始，AI 没练过这段
        if m and m.get("prefix_demo") and os.environ.get("KZ_NO_PREFIX", "") in ("", "0") and os.environ.get("KZ_PLAT_START", "") == "1" and len(self.starts):   # 12-16 用户改主意：开局回到计时器那里，高台开局只在 KZ_PLAT_START=1 时加
            r0 = [*D["org"][k0], *D["vel"][k0], math.radians(D["yaw"][k0]), 1.0, float(D["fuser2"][k0]), 0.0, 0.0, 0.0]
            self.starts = np.concatenate([np.array([r0], np.float32), self.starts])
            self.start_frames = [k0] + list(self.start_frames)
        if _rmode not in ("", "0"):
            import kzsim as _kz
            if _rmode == "route":  # 旧：按路线点取录像动作
                _kz.RESIDUAL = (len(self.route), self._residual_table(D, k0, k1, s_frame, s_grid))
            else:  # 按时间跟录像（模拟器里闭环跟录像朝向），偏太多按进度重新对齐
                F = np.zeros((len(D["yaw"]), 5), np.float32)
                F[:, 0] = D["yaw"]
                F[:, 1] = np.sign(D["fm"])
                F[:, 2] = np.sign(D["sm"])
                F[:, 3] = np.where(D["btn"] & IN_JUMP, 0.5, -0.5)
                F[:, 4] = np.where(D["btn"] & IN_DUCK, 0.5, -0.5)
                rr = (k0 + np.searchsorted(s_frame, s_grid, side="right") - 1).astype(np.int32)
                _kz.RESIDUAL = (len(self.route), F, rr, np.array(self.start_frames, np.int32))
        self.start_s = np.array(start_s, np.float32)
        if len(self.start_s) == len(self.starts) - 1:   # 12-16 第 0 号开局（高台）是补进来的：路程 0
            self.start_s = np.concatenate([[0.0], self.start_s]).astype(np.float32)
        probe.close()

    @staticmethod
    def _residual_table(D, k0, k1, s_frame, s_grid, lead=1):
        """每个路线点的录像动作底子：[转角(补偿手的惯性), 前后, 左右, 跳, 蹲, 0]。
        按键用 ±0.66 / ±0.5（AI 的修正量能把它翻过来）。"""
        lp = float(os.environ.get("KZ_YAW_LP", "0") or 0)
        yaw = D["yaw"].astype(np.float64)
        dy = (np.diff(yaw, prepend=yaw[0]) + 180) % 360 - 180
        cmd = dy.copy()
        if 0 < lp < 1:
            cmd[1:] = dy[:-1] + (dy[1:] - dy[:-1]) / lp
        j = np.searchsorted(s_frame, s_grid, side="right") - 1  # 站着不动的帧进度不变：取离开这个点的那一帧
        k = np.clip(k0 + j + lead, k0 + 1, k1)
        T = np.zeros((len(s_grid), 6), np.float32)
        T[:, 0] = np.clip(cmd[k] / 10.0, -1, 1)
        T[:, 1] = np.sign(D["fm"][k]) * 0.66
        T[:, 2] = np.sign(D["sm"][k]) * 0.66
        T[:, 3] = np.where(D["btn"][k] & IN_JUMP, 0.5, -0.5)
        T[:, 4] = np.where(D["btn"][k] & IN_DUCK, 0.5, -0.5)
        return T

    def _find_portals(self, pos, s_frame, spacing):
        """录像里每次瞬移（相邻两帧距离 > 30）且落点就是某个传送目的地 → 一条传送门 [传送序号, 来源点下限, 上限, 落点]。"""
        T = self.md.tele
        if not len(T):
            return np.zeros((0, 4), np.int32)
        dest = T[:, 6:9].copy()
        n = len(self.route)
        out = []
        d = np.linalg.norm(np.diff(pos, axis=0), axis=1)
        for b in np.flatnonzero(d > 30):
            p = pos[b + 1]
            # 落点：脚底贴地 +1（中心比目的地高 37 左右），允许一点误差
            dd = np.linalg.norm(dest - p + np.array([0, 0, 37.0]), axis=1)
            dd = np.minimum(dd, np.linalg.norm(dest - p, axis=1))
            if dd.min() > 48:
                continue
            # 好几个触发区可能通向同一个目的地：取触发区离录像跳之前位置最近的那个
            same = np.flatnonzero(dd <= dd.min() + 1.0)
            box_c = (T[same, 0:3] + T[same, 3:6]) / 2
            box_h = (T[same, 3:6] - T[same, 0:3]) / 2
            gap = np.linalg.norm(np.maximum(np.abs(pos[b] - box_c) - box_h, 0), axis=1)
            t = int(same[np.argmin(gap)])
            src = int(min(n - 2, s_frame[b] // spacing))
            dst = int(min(n - 2, s_frame[b + 1] // spacing))
            out.append([t, max(0, src - 40), min(n - 2, src + 8), dst])
        return np.array(out, np.int32).reshape(-1, 4)

    def summary(self):
        return (("拼接路线（攀岩段用世界纪录线路），" if self.spliced else "") +
                f"路线长 {self.length:.0f} 单位（录像用时 {self.demo_frames / 100:.2f} 秒），"
                f"{len(self.route)} 个路线点，{len(self.starts)} 个可用开局（其中蹲着 {self.n_duck_starts} 个）")


class KZMapVecEnv(VecEnv):
    def __init__(self, course, n_envs, params=None, seed=0):
        self.course = course
        self.sim = Sim(n_envs, params or Params(episode_frames=1000), seed)
        self.sim.load_map(course.md)
        self.sim.set_route(course.route, course.starts)
        obs_space = spaces.Box(-np.inf, np.inf, (MAP_OBS_DIM,), np.float32)
        act_space = spaces.Box(-1.0, 1.0, (ACT_DIM,), np.float32)
        super().__init__(n_envs, obs_space, act_space)
        self._actions = None

    def reset(self):
        return self.sim.map_reset().copy()

    def step_async(self, actions):
        self._actions = actions

    def step_wait(self):
        obs, rew, done = self.sim.map_step(self._actions)
        infos = [{} for _ in range(self.num_envs)]
        for i in np.flatnonzero(done):
            s0, s1, reason = self.sim.ep_info[i]
            infos[i] = {"terminal_observation": self.sim.mterm[i].copy(),
                        "ep_start": float(s0), "ep_end": float(s1), "ep_reason": int(reason)}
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


def run_from_start(course, policy, max_seconds=None, start_index=0, record=False, pitch_fn=None, relay=None):
    """从地图起点（第一个开局 = 按开始按钮处）跑一局，policy(obs)->action。返回结果和（可选）轨迹。

    pitch_fn(obs)->俯仰角（度）：只用于记录回放，不影响移动。"""
    pitch = 0.0
    max_seconds = max_seconds or float(os.environ.get("KZ_EVAL_SECONDS", "0")) or max(120.0, (course.k1 - course.k0) / 100 * 1.6)  # 长图：默认放宽到录像时长 1.6 倍
    sim = Sim(1, Params(episode_frames=int(max_seconds * 100), auto_reset=0))
    sim.load_map(course.md)
    sim.set_route(course.route, course.starts)
    obs = sim.map_reset_one(0, start_index).copy()
    traj = []
    reason, frames = 0, 0
    while True:
        # relay=[(专项策略, 专项俯仰函数, 起进度, 止进度), ...]：路线进度在某段内时改用对应专项模型（和插件里的接力一样）
        use = None
        if relay:
            pr = sim.map_progress(0)
            for r in ([relay] if isinstance(relay, tuple) else relay):
                if r[2] <= pr < r[3]:
                    use = r
                    break
        a = (use[0] if use else policy)(obs[None])
        pf = (use[1] if use else pitch_fn)
        if record and pf is not None:
            pitch = float(pf(obs[None])[0])  # 俯视头输出本身就是平滑的（训练时带平滑约束），不再后期滤波
        obs, _, done = sim.map_step(a)
        obs = obs[0].copy()
        frames += 1
        if record:
            st = sim.state()
            row = [round(st[k], 4 if k == "yaw" else 2) for k in ("x", "y", "z", "vx", "vy", "vz", "yaw", "onground", "keys")]
            # 视角（弧度）保留 4 位：2 位时最小变化 0.57°，第一人称画面会一格一格地跳
            dp = sim.door_pos(0)
            moving = np.flatnonzero(dp > 0)  # 只记下沉中的方块：[[方块序号, 下沉距离], ...]
            row.append([[int(d), round(float(dp[d]), 1)] for d in moving])
            row += [round(st["view_ofs"], 2), int(st["usehull"])]  # 视角高度、碰撞盒（1 = 蹲）
            row.append(round(pitch, 1))  # 俯仰角（度，向下为正）
            row.append([int(j) for j in np.flatnonzero(sim.break_hp(0) <= 0)])  # 已经打碎的玻璃序号
            traj.append(row)
        if done[0]:
            reason = int(sim.ep_info[0][2])
            best = float(sim.ep_info[0][1])
            break
    res = {"progress": best, "frac": best / course.length, "seconds": frames / 100,
           "reason": END_REASONS.get(reason, "?")}
    sim.close()
    return (res, traj) if record else res
