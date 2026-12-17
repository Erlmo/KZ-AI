# third_party

这里放编译需要、但不随仓库发布的第三方代码（已在 `.gitignore` 里忽略）。

## 编译 kzai.dll 需要：Metamod-R 头文件

运行（PowerShell）：

```powershell
cd kz_rl\third_party
powershell -ExecutionPolicy Bypass -File .\get_sdk.ps1
```

它会从 <https://github.com/rehlds/Metamod-R> 下载源码包，把 `metamod/extra/example/include/` 解压到
`kz_rl/third_party/metamod-r/example_plugin/include/`（`kzai_plugin/build.bat` 从这里找头文件）。

也可以手动下载 Metamod-R 源码 zip，然后 `.\get_sdk.ps1 -ZipPath 你的zip路径`。

## 游戏里运行需要（不用于编译）

- Metamod-R 运行库：<https://github.com/rehlds/Metamod-R/releases>
- （可选）AMX Mod X 1.10 + KZ 计时插件：<https://www.amxmodx.org/downloads-new.php>
