# 下载 Metamod-R 源码包，取出编译 kzai.dll 需要的头文件（metamod + hlsdk）
# 放到 kz_rl\third_party\metamod-r\example_plugin\include\
# 用法（在 PowerShell 里）：
#   .\get_sdk.ps1                       # 从 GitHub 下载
#   .\get_sdk.ps1 -ZipPath 已下载的.zip  # 用已经下载好的 Metamod-R-master.zip
param([string]$ZipPath = "")

$ErrorActionPreference = "Stop"
$here = $PSScriptRoot
$dst = Join-Path $here "metamod-r\example_plugin\include"
if (Test-Path (Join-Path $dst "metamod\meta_api.h")) { Write-Host "已经有了：$dst"; exit 0 }

if (-not $ZipPath) {
    $ZipPath = Join-Path $env:TEMP "Metamod-R-master.zip"
    $url = "https://github.com/rehlds/Metamod-R/archive/refs/heads/master.zip"
    Write-Host "下载 $url ..."
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    Invoke-WebRequest -Uri $url -OutFile $ZipPath -UseBasicParsing
}

Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = [IO.Compression.ZipFile]::OpenRead((Resolve-Path $ZipPath))
try {
    $n = 0
    foreach ($e in $zip.Entries) {
        # 包里路径：Metamod-R-master/metamod/extra/example/include/{hlsdk,metamod}/...
        if ($e.FullName -match '^[^/]+/metamod/extra/example/include/(.+)$' -and $e.Name) {
            $out = Join-Path $dst ($Matches[1] -replace '/', '\')
            New-Item -ItemType Directory -Force (Split-Path $out) | Out-Null
            [IO.Compression.ZipFileExtensions]::ExtractToFile($e, $out, $true)
            $n++
        }
    }
} finally { $zip.Dispose() }
if ($n -eq 0) { throw "压缩包里没找到 metamod/extra/example/include，Metamod-R 的目录结构可能变了" }
Write-Host "完成：$n 个头文件 → $dst"
