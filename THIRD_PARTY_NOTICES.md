# 第三方代码、资源和许可说明

## 本仓库里包含的、源自第三方的代码

| 内容 | 位置 | 来源 / 许可 |
|---|---|---|
| CS 1.6 移动物理（`PM_PlayerMove`、`PM_Duck`、`PM_AirAccelerate` 等）的 C++/CUDA 移植 | `kz_rl/sim/kzsim*.cpp`、`kz_rl/sim/kzsim_gpu.cu` | Valve Half-Life 1 SDK `pm_shared`，**Half-Life 1 SDK License**（禁止商用，需保留版权声明）。<https://github.com/ValveSoftware/halflife> |
| GoldSrc BSP v30 / .dem 文件格式解析 | `kz_rl/bsp.py`、`kz_rl/demo.py` | 按公开的文件格式自行实现 |
| 3D 回放用的 three.js | `kz_rl/viewer/replay3d.html` 从 CDN 加载，不在仓库里 | MIT |

## 编译 / 运行时需要、但**不在**仓库里的东西

| 内容 | 用途 | 获取 |
|---|---|---|
| Metamod-R 的 SDK 头文件（含 HLSDK 头文件） | 编译 `kzai.dll` | <https://github.com/rehlds/Metamod-R>（GPL-3.0），见 `kz_rl/third_party/README.md` |
| Metamod-R 运行库 | 游戏里加载插件 | 同上 Releases |
| AMX Mod X、KZ 计时插件（可选） | 游戏里 KZ 计时、存点 | <https://www.amxmodx.org/>（GPL-3.0）；KZ 插件按各自许可 |
| CS 1.6 游戏本体 | — | 请使用你合法拥有的版本 |

## 地图和录像

- 训练用的 KZ 地图（.bsp）版权归各自作者，世界纪录录像（.dem）归各位玩家所有，主要来自
  Xtreme-Jumps / [kreedz.com](https://kreedz.com)、Cosy-Climbing、KZ-Rush、simen.cn 等社区。
- **仓库不包含任何地图和录像**。教程里说明了如何自行下载。
- 发布包里的 `route_*.bin`（参考路线）、`brain_*.bin`（碰撞数据）是从地图和录像计算出来的派生数据，只用于让 AI 在对应地图上运行。
  如果地图作者或录像作者不希望这样使用，请联系仓库维护者删除。

## 刻意没有包含的东西

- 游戏里的人物/武器模型、贴图、声音（Valve 版权）。`kz_rl/export_models.py`、`export_sounds.py` 会从你**本机**安装的游戏里读取，
  只供本地 3D 回放使用，**请不要把导出结果上传或分享**。
- KZ-Rush 等第三方编译好的 `.amxx` 插件及其中提取的文字（`kz_cn/` 只保留了工具和翻译表）。
