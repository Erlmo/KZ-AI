# KZ RL — 用 PPO 训练 CS 1.6 KZ 移动


> 训练新地图前先看 [新图训练踩坑记录.md](新图训练踩坑记录.md)（云机搭建、CUDA Graph 报错、卡点诊断和对应办法）。
第 1 阶段：无限平地，4 秒内沿 +x 方向跑得尽量远（连跳 + 空中加速）。

## 物理验证（用真实录像逐帧对比）
地图 `bkz_goldbhop`，录像 `bkz_goldbhop_david38_0127.61.dem`（11860 帧，100fps）。
每帧把模拟器设成录像上一帧的状态，喂入高手这一帧的指令，比较结果（`python validate_demo.py <dem> <bsp>`）：

只统计正式跑图（按开始按钮到按结束按钮，第 64–8848 帧）：

| 帧类型 | 帧数 | 位置误差中位数 | p99 | 误差 < 0.01 单位 | 视角高度一致 |
|---|---|---|---|---|---|
| 地面 | 787 | 0.0040 | 0.0144 | 98.1% | 100% |
| 起跳 | 33 | 0.0063 | 0.0096 | 100% | 100% |
| 空中 | 5388 | 0.0052 | 0.0098 | 99.2% | 100% |
| 落地 | 8 | 0.0035 | 0.0066 | 100% | 100% |
| 蹲·地面 | 92 | 0.0040 | 0.0081 | 100% | 97.8% |
| 蹲·起跳（含 ducktap） | 32 | 0.0073 | 0.16 | 84.4% | 100% |
| 蹲·空中 | 1123 | 0.0052 | 0.0097 | 99.5% | 100% |
| 蹲·落地 | 56 | 0.0046 | 0.0086 | 100% | 100% |
| bhop 方块上/刚离开 | 911 | 0.38 | 7.5 | 22% | 100% |

连续回放 1 秒：不含蹲 6 段、含蹲 63 段，误差中位数 0.027 / 0.040，全部 < 1 单位。

- bhop 方块附近的误差来自网络同步：方块位置由服务器同步给客户端，录像里还有服务器对预测的纠正，不是移动物理本身的问题。
- 蹲：按 `PM_Duck` / `PM_UnDuck` 移植（地面 0.4 秒下蹲、空中立刻蹲下脚抬高 18、起身空间检查、ducktap 抬高 18）。
  录像显示**按下蹲的那一帧起**移动就按 1/3 计算（不是等完全蹲下），已按录像修正。
- 录像揭示了服务器参数 `sv_airaccelerate 10`（之前误用了 100，第 1 阶段的训练结果因此作废）。

## 结构
- `sim/kzsim.cpp` — C++ 批量模拟器：CS 1.6 `pm_shared` 移动逻辑 + GoldSrc hull trace 碰撞（上台阶、撞墙滑行、边缘摩擦、bhop 方块下沉、传送），OpenMP 并行
- `bsp.py` / `mapdata.py` — 读取 GoldSrc BSP v30，构建碰撞数据
- `demo.py` / `validate_demo.py` — 解析 .dem 录像，逐帧验证物理
- `mapenv.py` — 地图训练环境（参考路线 = 高手录像轨迹，开局 = 录像中的帧）
- `bc.py` — 把录像转成 (观测, 动作) 数据，行为克隆
- `ppo.py` — **精简版 GPU PPO**（1024 环境，约 12.5 万步/秒，是 SB3 版的 5 倍），带行为克隆预训练和逐渐减弱的模仿损失
- `export_map3d.py` — 3D 回放用的地图（含 BSP 内嵌贴图）和高手录像数据，每张图导出到 `viewer/maps/<地图名>/`，
  并登记到 `viewer/maps/index.json`。加新图：`python export_map3d.py --map maps/x/x.bsp --demo demos/y/y.dem`
- 已有地图：bkz_goldbhop（高手 david38 1:27.61，AI 训练用）、cg_coldbhop_v2（世界记录 topoviygus 0:51.45；
  另有 akkuratist 0:54.47 备用）。xtreme-jumps 的世界记录录像已迁移到 kreedz.com：记录页 kreedz.com/record/<地图名>，
  录像下载地址形如 kreedz.com/api/demo/id/<编号>（旧的 files.xtreme-jumps.eu 已失效）
- `export_sounds.py` — 从本地 CS 安装目录复制脚步声和 materials.txt 到 `viewer/sounds/`（**只供本地观看，不要发布**）；
  3D 回放勾选"声音"后按 CS 规则播放：起跳、落地、地面跑步，按脚下贴图材质选声音（雪地、金属等）
- `snaps.py` / `export_snaps.py` — 快照库（`viewer/snaps/`），3D 回放的快照下拉框读它；`export_snaps.py` 给已有检查点补录
- `make_fail_starts.py` / `train_fail_loop.ps1` — 失败前状态开局：用当前模型自己跑，存下掉坑前 0.5–2 秒的状态当训练开局
- `mdl.py` + `export_models.py` — 读取**本机 CS 1.6 安装目录**里的人物/武器模型（GoldSrc .mdl），导出到 `viewer/models/`
- `viewer/replay3d.html` — 3D 回放：贴图地图、原版人物骨骼动画（腿用步态、上身用单手持枪瞄准）、第一人称 v_usp、KZ 风格 HUD

> `viewer/models/` 里的人物和武器数据来自本机游戏文件，只在本地查看，不要发布或分享。
- `kzsim.py` — ctypes 封装 + Stable-Baselines3 的 VecEnv
- `bots.py` — 手写的最优加速脚本机器人（对照组）
- `test_physics.py` — 物理检查（跳高 45、滞空 67 帧、bhop 上限、空中加速公式）
- `ppo.py` — GPU PPO 训练（方法见仓库根目录的 [训练方法.md](../训练方法.md)）

## 用法
```powershell
.\build.ps1                     # 编译模拟器（MinGW g++）
python test_physics.py          # 检查物理
python viewer_server.py 8765    # 然后打开 http://localhost:8765/replay3d.html
```

## 第 1 阶段的历史结果（平地训练，相关代码已删除；i9-12900HK CPU）
| | 4 秒距离 | 落地速度 | 说明 |
|---|---|---|---|
| 第 1 轮 PPO（3000 万步，11 分钟） | 947 | 最高 300.3，会超速被罚 | 原始观测 |
| 第 2 轮 PPO（4000 万步，20 分钟） | 1075 | 每跳都是 299.9 | 加了"离上限差多少"观测 + 30% 练习局 |
| 脚本机器人 | 1132 | 299.4 | 地面先跑 40 帧再起跳 |

第 2 轮 AI 进入稳定连跳后和脚本机器人一样快（第 200–400 帧：AI 599，机器人 598），
差距全部来自起步：AI 第 0 帧就起跳、纯靠空中加速，机器人先在地面加速到 246 再跳。

注意：第 1 轮模型（runs/stage1）是 13 维观测，和现在的 15 维模拟器不兼容。
