"""没有录像的图：路标折线 → 假录像 runs/nt2/wpdemo.npz（每帧 2.5 单位 = 250 单位/秒，全程站地，首末帧按 E）。
只给路线、进度和开局用；按键是假的，搜索要用 --policy（模型底子），不能照录像按键。"""
import numpy as np, sys, os
WP0 = [  # (x, y, z 站立原点) 第一关：出生区按钮 → 东边地面 → 5 根下沉柱子 → 柱子后的方块台
    (1700, -2993, -436), (1796, -2930, -436),   # 出生区东边地面（出生点到这里的路探索档案里有，先不放进路线）
    (2038, -2928, -436), (2198, -3024, -436), (2438, -3123, -484), (2598, -3235, -468), (2799, -3102, -468),
    (2912, -3300, -468),
]
WPT = [  # 塔内（12-18 图搜索/CEM 验证过的落脚点）：塔底 → 大台 → S 弯到小台 → 贴坡 → -308 → -292 → -232 → 门106 → 门105 → 梯子 → -56 → 灌木 → 草块8
    (3420, -3480, -436), (3366, -3603, -420), (3433, -3432, -372), (3508, -3446, -372),
    (3596, -3480, -372), (3604, -3430, -372), (3700, -3432, -380), (3750, -3446, -372),
    (3684, -3420, -320), (3656, -3480, -272), (3558, -3420, -272), (3533, -3438, -272),
    (3390, -3552, -256), (3392, -3568, -196), (3366, -3467, -156), (3551, -3495, -136),
    (3749.5, -3472, -100), (3749.5, -3472, -20), (3600, -3560, -20), (3504, -3614, -20), (3539, -3609, 12), (3658, -3545, 44)]
WP = WPT if os.environ.get("NT2_PART") == "tower" else WP0
OUTF = "runs/nt2/wpdemo_tower.npz" if os.environ.get("NT2_PART") == "tower" else "runs/nt2/wpdemo.npz"
P = np.array(WP, float)
seg = np.linalg.norm(np.diff(P, axis=0), axis=1); s = np.r_[0, np.cumsum(seg)]
t = np.arange(0, s[-1], 2.5); org = np.stack([np.interp(t, s, P[:, k]) for k in range(3)], 1)
DWELL = os.environ.get("NT2_PART") == "tower"
if DWELL:   # 塔内：每个落脚点停 60 帧（只在这些帧开局，速度 0），中间的过渡帧不当开局（vh=0）；末尾多停 250 帧
    rows, isst = [], []
    for i in range(len(P) - 1):
        rows += [P[i]] * 60; isst += [P[i][2] > -900 and i not in (4, 5, 6, 8)] * 60   # S 弯空中点和贴坡点不站
        seg_t = np.arange(0, seg[i], 2.5)[1:]
        rows += list(P[i] + (P[i + 1] - P[i]) * (seg_t / seg[i])[:, None]); isst += [False] * len(seg_t)
    rows += [P[-1]] * 250; isst += [True] * 250
    org = np.array(rows, float); isst = np.array(isst)
d = np.gradient(org, axis=0) * 100; n = len(org)
if DWELL: d[isst] = 0
btn = np.zeros(n, np.int64); btn[0] |= 32; btn[-1] |= 32
yaw = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
np.savez(OUTF, n=n, org=org, vel=d * [1, 1, 0], og=np.ones(n, bool), btn=btn, msec=np.full(n, 10.0), yaw=yaw, pitch=np.zeros(n),
         fm=np.full(n, 250.0), sm=np.zeros(n), vh=np.where(isst, 17.0, 0.0) if DWELL else np.full(n, 17.0), fuser2=np.zeros(n), map_name=np.array("vLy_nantu2_d"))
print("假录像", n, "帧，路线长", round(s[-1]))
