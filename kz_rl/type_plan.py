"""按路段类型出训练计划（12-15 规则）：读 route_types.py 的结果，给每一段定"怎么练、怎么验收"，新图开训前必须先跑。

新图固定顺序（见 新图训练踩坑记录.md「新图第一步」）：
  1. 剪读档 / route_audit.py --verify --notes（用户点头的剪口才剪）
  2. KZ_MAP=xxx python route_types.py --out runs/types/xxx.npz --list > runs/types/xxx.txt
  3. KZ_MAP=xxx python jump_types.py --out runs/types/xxx_jumps.npz --list
  4. KZ_MAP=xxx python type_plan.py            → runs/types/xxx_plan.txt / xxx_plan.json
  5. 按计划练；验收时计划里的每一条都要过

规则（写死在这里，改规则就改这里）：
  连跳          接力搜索 chain_search + 全图 PPO；按进度 + 速度给分
  方块连跳      同上，但方块沉（KZ_DOOR_DELAY=0 KZ_DOOR_CARRY=1）/ 不沉（KZ_DOOR_DELAY=1000000）两种规则都要练、都要验收；
                训练时 ppo.py --door-nosink 0.5（一半环境方块不沉，显卡 / CPU 模拟器都支持，12-15）
  攀岩          专项老师：climb_expert 定打法 → climb_search2 搜参数 → climb_dagger 边跑边纠正；
                按"落到目标台子并站稳"给分，往回退助跑不扣分；难 / 极限 / 窄台的跳搜索预算翻倍；
                全图 PPO 也要 --climb-zones auto（攀岩路段只给超过本局最远进度的分、卡住判定 ×2，12-15）
  滑坡          跟全图 PPO（没有专门工具，标"待做"）；验收看出坡不掉
  爬梯          必须用带每个梯子俯仰的模拟器（KZSIM_DLL=sim/kzsim_live.dll）；全图 PPO 加 --ladder-zones auto（中途从梯子上掉下来扣分）；
                长梯 / 梯上停 / 松手 的段 chain_search 搜示范；验收 往前 2%（含下梯后第一跳）≥ 95%（12-15 照攀岩）
  梯子跳        梯跳（离梯跳出）/ 梯到梯 / 跳上梯：照攀岩单跳验收（普通 ≥ 90%，难 / 极限 / 窄台 ≥ 80%）；
                climb_expert 不会从梯子起跳 → chain_search 从录像离梯前状态搜示范 → ppo --teacher-bc 模仿；
                全图 PPO 加 --land-bonus 1（攀岩跳和梯子跳落到目标台子站稳给分，12-15）
  单跳 / 下落 / 平地跑   跟全图模型
  类型交接      只测换练法的地方（全图模型 ↔ 攀岩专项 ↔ 梯子，相距 < 0.5% 算一处），交接点前后各 1% 做分段测试（chain_spot_eval），接手模型从交接状态附近出发要能走过去
  方块先查（12-15 synergy 82% 卡一百多轮的教训，开练前必做）：
                1) 所有 func_door 按打开方向分 往下沉 / 侧滑 / 升降（door_movedir、speed、wait），不要假设"方块 = 往下沉"；
                2) 扫原录像：玩家在每块上站多久、被带着走的速度（位置差 − vel），方向要和模拟器里这块打开 / 关回对得上，对不上先查模拟器；
                3) 带"方块"标签的攀岩跳，climb_search2 从录像状态在两种方块规则下各搜一次；某种规则下录像状态都搜不过 = 模拟器和录像不一致，停下来查，不靠改奖励硬练；
                4) 路线拼接（splice_chain）后先从别的起点在新路线上搜一遍再用
                5) 剪"重试/折返"前先查被剪那段有没有碰方块/按钮/触发器：碰过就不剪（synergy 第三刀剪掉了先踩板子的捷径前半段，12-15）
验收：
  全图  加噪声 ≥ 80/100 且确定性 20/20；有方块的图两种方块规则各测一遍，都要达标
  分段  连跳段 / 方块连跳段 / 爬梯段 往前 2% 成功率 ≥ 95%；攀岩跳 / 梯子跳 普通 ≥ 90%、难 / 极限 / 窄台 ≥ 80%；交接点 ≥ 90%

用法：KZ_MAP=cd_666 python type_plan.py [--types runs/types/cd_666.npz]
"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--types", default="")
a = ap.parse_args()
MAP = os.environ.get("KZ_MAP", "")
src = a.types or f"runs/types/{MAP}.npz"
if not os.path.exists(src):
    raise SystemExit(f"没有 {src}：先跑 KZ_MAP={MAP} python route_types.py --out {src} --list")
Z = np.load(src, allow_pickle=False)
TYPES = list(Z["types"])
if "bhops" not in Z:
    raise SystemExit(f"{src} 是旧版 route_types 的结果（没有连跳细分）：重新跑 route_types.py")

seg = Z["seg"]; climbs = Z["climbs"]; c2 = Z["climbs2"]; ctags = list(Z["climb_tags"])
bh = Z["bhops"]; btags = list(Z["bhop_tags"]); ho = Z["handoffs"]; hk = list(Z["handoff_kind"])
WAYS = list(Z["ways"])

DOOR_SINK = "KZ_DOOR_DELAY=0 KZ_DOOR_CARRY=1"
DOOR_NOSINK = "KZ_DOOR_DELAY=1000000"
has_door = bool((bh[:, 3] > 0).any() if len(bh) else False) or any("方块" in t for t in ctags)

items = []   # 每一条：进度范围、类型、标签、练法、验收
for i, b in enumerate(bh):
    tags = btags[i].split()
    door = "方块" in tags
    items.append(dict(lo=float(b[0]), hi=float(b[1]), kind="方块连跳" if door else "连跳", tags=tags, jumps=int(b[2]),
                      method="chain_search + 全图 PPO" + ("；方块沉 / 不沉两种规则都练" if door else ""),
                      reward="进度 + 速度" + ("；转弯段看空中转向不掉速" if "转弯" in tags else "") + ("；起步段看加速" if "起步" in tags else "")
                             + ("；刹车段落地要停住" if "刹车" in tags else ""),
                      accept="往前 2% 成功率 ≥ 95%" + ("（两种方块规则都要）" if door else "")))
LADJ = {"梯跳", "梯到梯", "跳上梯"}
for i, cr in enumerate(climbs):
    tags = ctags[i].split()
    hard = bool({"难", "极限", "窄台"} & set(tags))
    tgt = dict(land=[round(float(v), 1) for v in cr[12:15]], box=[round(float(v), 1) for v in cr[15:19]])
    if LADJ & set(tags):   # 12-15 梯子跳：照攀岩单跳验收，示范用 chain_search（climb_expert 不会从梯子起跳）
        k_ = next(t for t in tags if t in LADJ)
        items.append(dict(lo=float(cr[0]), hi=float(cr[2]), kind="梯子跳", tags=tags, way=k_,
                          method="chain_search 从录像" + ("离梯前" if k_ != "跳上梯" else "起跳前") + "状态搜示范" + ("（预算 ×2）" if hard else "")
                                 + " → ppo --teacher-bc 模仿（KZSIM_DLL=sim/kzsim_live.dll）"
                                 + ("；方块沉 / 不沉两种规则都练" if "方块" in tags else ""),
                          reward=("抓住梯子，爬完后站稳（--land-bonus）" if k_ != "梯跳" else "落到目标台子并站稳（--land-bonus）"
                                  + ("；必须蹲着落地" if "必须蹲落" in tags else "") + ("；落地马上刹住" if "落地刹" in tags else "")),
                          accept=("单跳成功率 ≥ 80%" if hard else "单跳成功率 ≥ 90%") + ("（两种方块规则都要）" if "方块" in tags else ""),
                          hard=None if not np.isfinite(c2[i, 1]) else round(float(c2[i, 1]), 2), **tgt))
        continue
    if "经梯子" in tags:   # 从梯子爬上去的（高差很大、没碰到梯子包围盒的特殊情况）：跟全图模型
        items.append(dict(lo=float(cr[0]), hi=float(cr[2]), kind="梯子段", tags=tags, method="跟全图 PPO（KZSIM_DLL=sim/kzsim_live.dll）",
                          reward="进度", accept="往前 2% 成功率 ≥ 95%"))
        continue
    items.append(dict(lo=float(cr[0]), hi=float(cr[2]), kind="攀岩", tags=tags, way=WAYS[int(cr[6])],
                      method="climb_expert → climb_search2" + ("（搜索预算 ×2）" if hard else "") + " → climb_dagger"
                             + ("；方块沉 / 不沉两种规则都练" if "方块" in tags else "")
                             + ("；起跳前在地上多等一会儿（标准 CS 起跑减速）" if "起跑减速" in tags else ""),
                      reward="落到目标台子并站稳；往回退助跑不扣分" + ("；必须蹲着落地" if "必须蹲落" in tags else "")
                             + ("；落地马上刹住" if "落地刹" in tags else ""),
                      accept=("单跳成功率 ≥ 80%" if hard else "单跳成功率 ≥ 90%") + ("（两种方块规则都要）" if "方块" in tags else ""),
                      hard=None if not np.isfinite(c2[i, 1]) else round(float(c2[i, 1]), 2), **tgt))
LAD = Z["ladders"] if "ladders" in Z else np.zeros((0, 14))
LT = list(Z["ladder_tags"]) if "ladder_tags" in Z else []
LOUT = list(Z["lad_out"]) if "lad_out" in Z else []
if "ladders" not in Z and any(TYPES[int(t)] == "爬梯" for _, _, t in seg):
    raise SystemExit(f"{src} 没有爬梯细分（12-15 之前的 route_types 结果）：重新跑 route_types.py")
for i, L_ in enumerate(LAD):
    tags = LT[i].split(); lout = LOUT[int(L_[8])]
    search = bool({"长梯", "松手", "横移"} & set(tags)) or any(t.startswith("梯上停") for t in tags)
    items.append(dict(lo=float(L_[0]), hi=float(L_[1]), kind="爬梯", tags=tags,
                      method="全图 PPO --ladder-zones auto（KZSIM_DLL=sim/kzsim_live.dll，每个梯子各自俯仰）"
                             + ("；chain_search 搜这段示范 → --teacher-bc" if search else ""),
                      reward="进度；中途掉梯扣分" + {"跳出": f"；爬到 z≈{L_[9]:.0f} 再跳出", "顶出": "；爬到顶走出去",
                                                   "松手": f"；爬到 z≈{L_[9]:.0f} 松手", "下到底": "；下到底"}.get(lout, ""),
                      accept="往前 2%（含下梯后第一跳）成功率 ≥ 95%", exit=lout, exit_z=round(float(L_[9]), 1)))
for s0, s1, t in seg:
    t = TYPES[int(t)]
    if t == "滑坡":
        items.append(dict(lo=float(s0), hi=float(s1), kind="滑坡", tags=["待做：没有专门工具"], method="跟全图 PPO",
                          reward="不掉出坡面、出坡速度", accept="往前 2% 成功率 ≥ 95%"))
# 交接：只测"换练法"的地方（全图模型 ↔ 攀岩专项），相距 < 0.5% 的算一处
GROUP = {"攀岩": "攀岩", "爬梯": "梯子"}
last = -9.0
for k, h in zip(hk, ho):
    f, t = k.split("→")
    if GROUP.get(f, "全图") == GROUP.get(t, "全图") or float(h[1]) - last < 0.5:
        continue
    last = float(h[1])
    items.append(dict(lo=max(0.0, float(h[1]) - 1), hi=float(h[1]) + 1, kind="交接", tags=[k], method="交接状态附近出发做分段测试",
                      reward="-", accept="成功率 ≥ 90%", speed=round(float(h[2])), on_ground=bool(h[5])))
items.sort(key=lambda x: (x["lo"], x["kind"]))

cnt = {}
for it in items:
    cnt[it["kind"]] = cnt.get(it["kind"], 0) + 1
lines = [f"{MAP} 训练计划（{src}）",
         "分项：" + "，".join(f"{k} {v}" for k, v in sorted(cnt.items(), key=lambda kv: -kv[1])),
         ("有方块：全图验收要在两种方块规则下各跑一遍（" + DOOR_SINK + " 和 " + DOOR_NOSINK + "），都要 加噪声 ≥ 80/100 + 确定性 20/20"
          if has_door else "没有方块：全图验收 加噪声 ≥ 80/100 + 确定性 20/20"),
         "极限 / 难攀岩跳：" + (", ".join(f"{it['lo']:.2f}%" for it in items if it["kind"] == "攀岩" and {"极限", "难"} & set(it["tags"])) or "无"),
         "极限 / 难梯子跳：" + (", ".join(f"{it['lo']:.2f}%" for it in items if it["kind"] == "梯子跳" and {"极限", "难"} & set(it["tags"])) or "无"),
         ""]
for it in items:
    if it["kind"] == "交接":
        continue
    hd = f" 难度{it['hard'] * 100:.0f}%" if it.get("hard") is not None else ""
    lines.append(f"{it['lo']:6.2f}–{it['hi']:6.2f}%  {it['kind']:4s}{hd} {' '.join(it['tags'])}")
    lines.append(f"      练法：{it['method']}；给分：{it['reward']}；验收：{it['accept']}")
lines.append("")
lines.append("类型交接（每处前后 1% 分段测试，成功率 ≥ 90%）：")
for it in items:
    if it["kind"] == "交接":
        lines.append(f"  {it['lo'] + 1:6.2f}%  {it['tags'][0]}  交接速度 {it['speed']}{'，在地上' if it['on_ground'] else '，在空中'}")
lines.append("")
lines.append("训练参数（全图 PPO / map_auto 的 --ppo-extra 里加上）：")
lines.append("  " + " ".join(x for x in ["KZ_REAL_NOISE=1（环境变量，帧时长抖动，12-15 必开）", ("KZ_DOOR_DELAY=0 KZ_DOOR_CARRY=1（环境变量）" if has_door else ""),
                                         ("--door-nosink 0.5" if has_door else ""),
                                         ("--climb-zones auto" if any(it["kind"] == "攀岩" for it in items) else ""),
                                         ("--land-bonus 1" if any(it["kind"] in ("攀岩", "梯子跳") for it in items) else ""),
                                         ("--ladder-zones auto" if any(it["kind"] == "爬梯" for it in items) else "")] if x) or "  无特别参数")
lines.append("")
lines.append("验收命令（全图）：")
for rule in ([DOOR_SINK, DOOR_NOSINK] if has_door else [""]):
    lines.append(f"  {rule + ' ' if rule else ''}KZ_REAL_NOISE=1 KZ_YAW_LP=0.4 KZ_YAW_JERK=2 KZ_MAP={MAP} python eval_relay.py runs/{MAP}_best.pt [接力模型…] --n 100 --noise 0.5")
lines.append("分段命令：KZ_MAP=%s python chain_spot_eval.py 模型.pt 开局.npy --lo 起 --hi 止 --gain 2" % MAP)
txt = "\n".join(lines)
print(txt)
base = os.path.splitext(src)[0]
open(base + "_plan.txt", "w", encoding="utf-8").write(txt + "\n")
json.dump(dict(map=MAP, has_door=has_door, door_rules=[DOOR_SINK, DOOR_NOSINK] if has_door else [], items=items),
          open(base + "_plan.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"→ {base}_plan.txt / {base}_plan.json")
