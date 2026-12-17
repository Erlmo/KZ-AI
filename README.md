# KZ-AI：用强化学习让 AI 跑 CS 1.6 的 KZ 地图

> 🎬 **演示视频：[bilibili BV1vZUxzuEiC](https://www.bilibili.com/video/BV1vZUxzuEiC/)**

用**逐帧复刻 CS 1.6 移动物理的模拟器**（C++ / CUDA）大批量训练神经网络（PPO + 模仿世界纪录录像），

> **训练方法：[训练方法.md](训练方法.md)**（PPO + 行为克隆 + 搜索老师 + DAgger，难点专项模型接力）

---

## 已训练好的地图

| 地图 | 类型 | 结果 |
|---|---|---|
| bkz_goldbhop | 连跳 | 游戏内 83.8 s（训练目标：比原录像 87.6 s 快） |
| cg_coldbhop_v2 | 连跳 | 游戏内 48.9 s |
| cd_bhop | 连跳 | 游戏内约 99.6 s |
| hb_promax | 攀岩入门 | 游戏内 48.5 s |
| cg_arizonabhop | 连跳 | 游戏内 87.7 s |
| kzbr_underground | 连跳 + 打碎玻璃 | 游戏内 86.9 s |
| bkz_volcanobhop、cg_beginner、dyd_bhop、j2s_4tunnels、j2s_4floors、kzray_rocky-bhop、kz_synergy_x、hfr_unshape、mojito_xiaoheifenbhop | 各类 | 模拟器内达标，游戏内测试程度不一 |

训练好的模型不在源码里，在 GitHub Releases 里：

| 文件 | 内容 | 用途 |
|---|---|---|
| `KZ-AI-release.zip`（77 MB） | 启动器、插件、15 张图导出给游戏的模型 | 在游戏里看 AI 跑图，解压后看 `安装说明.txt` |
| `KZ-AI-checkpoints.zip`（382 MB） | 这 15 张图用到的全部训练检查点（72 个 `.pt`，主模型 + 接力专项模型） | 继续训练、评估、重新导出；把里面的 `runs/` 合并到 `kz_rl/runs/` |

## 它是怎么工作的

```
 ┌───────── 训练（Python + GPU） ─────────┐          ┌──────────── 游戏里 ────────────┐
 │ BSP 地图 + 世界纪录 .dem 录像          │          │ CS 1.6（NextClient）           │
 │   ↓ bsp.py / mapdata.py / demo.py      │          │  └ Metamod-R                   │
 │ 模拟器 sim/kzsim.cpp（CPU, OpenMP）    │ 导出模型 │     └ kzai.dll（本项目插件）   │
 │        sim/kzsim_gpu.cu（CUDA, NVRTC） │ ───────► │        每帧算观测 → 跑神经网络 │
 │   ↓ mapenv.py（沿录像路线的训练环境） │ .bin     │        → UDP 发出按键/视角     │
 │ ppo.py（PPO + 行为克隆 + 风格约束）    │          │ kzai_launcher.exe（启动器）    │
 │   ↓ export_kzai_map.py                 │          │   收 UDP → SendInput 真按键盘鼠标│
 └────────────────────────────────────────┘          └────────────────────────────────┘
```

- 模拟器按 HLSDK 的 `pm_shared` 移植（地面/空中加速、摩擦、蹲、上台阶、bhop 方块下沉、传送、梯子、可打碎物体），
  用真实录像逐帧验证：空中帧位置误差中位数 0.005 单位（详见 [kz_rl/README.md](kz_rl/README.md)）。
- GPU 版模拟器和 CPU 版逐位一致，单卡每秒 30–150 万步。
- 训练时加入真实游戏的帧时长抖动、视角量化等噪声，保证模型拿到游戏里也能跑。

## 目录结构

```
KZ-AI-开源/
├─ README.md               本文件
├─ 训练方法.md             训练方法说明
├─ LICENSE                 MIT（第三方部分见 THIRD_PARTY_NOTICES.md）
├─ THIRD_PARTY_NOTICES.md  第三方代码、地图、录像的来源和许可
└─ kz_rl/                  主项目：模拟器、训练、导出、游戏插件、启动器、3D 回放
   ├─ sim/                 kzsim.cpp（CPU 模拟器）、kzsim_gpu.cu（CUDA 模拟器）
   ├─ kzai_plugin/         kzai.dll（Metamod 插件）、kzai_launcher.exe（启动器）源码和编译脚本
   ├─ viewer/              网页查看器：3D 回放、训练直播
   ├─ 新图训练踩坑记录.md  开发笔记：每张图遇到的问题和解决办法（强烈建议训练前读）
   └─ 新图训练流程图.html  训练新地图的流程图
```

`kz_rl/hbp_pipe.sh`、`dyd_pipe.sh` 是两张图完整训练流水线的真实脚本，可以照抄参数。

## 环境要求（简要）

| 用途 | 需要 |
|---|---|
| 只在游戏里看 AI 跑 | Windows 10/11、CS 1.6（**NextClient 版**，已测试）、Metamod-R、本项目发布包 |
| 训练 | NVIDIA 显卡（≥ 8 GB 显存）、Python 3.10+、PyTorch（CUDA 版）、MinGW-w64 g++ |
| 编译插件/启动器 | Visual Studio 2022（C++ 桌面开发） |

## 说明

- 本项目只用于**单机/局域网**的 KZ 练习和研究，请不要在任何公开服务器上使用（这等同于外挂）。
- 本项目与 Valve、Xtreme-Jumps / kreedz.com、Cosy-Climbing、KZ-Rush 均无关联。
  仓库**不包含**任何游戏文件、地图、世界纪录录像，请从原出处获取（地图和纪录录像在 kreedz.com）。
