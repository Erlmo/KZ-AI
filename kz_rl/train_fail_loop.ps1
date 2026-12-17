# 失败前状态开局的循环训练：每段先用当前模型收集失败前状态，再训练一段
# 用法：.\train_fail_loop.ps1 -From runs/focus6b/last.pt -Out runs/fail1 -Start 1200 -Seg 50 -Rounds 2
param([string]$From, [string]$Out, [int]$Start, [int]$Seg = 50, [int]$Rounds = 2, [string]$Extra = "")
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force $Out | Out-Null
$ck = $From
for ($r = 0; $r -lt $Rounds; $r++) {
    $npy = "$Out/fail_starts_$r.npy"
    Write-Output "==== 第 $($r + 1)/$Rounds 段：用 $ck 收集失败前状态"
    python -W ignore make_fail_starts.py $ck $npy
    if ($LASTEXITCODE -ne 0) { throw "收集失败" }
    $steps = ($Start + $Seg * ($r + 1)) * 1e6
    Write-Output "==== 第 $($r + 1)/$Rounds 段：训练到 $($steps / 1e6)M 步"
    $cmd = "python -W ignore ppo.py --steps $steps --out $Out --resume $ck --lock-clocks 1500,2100 --offroute 30,40 --extra-starts $npy $Extra"
    Invoke-Expression $cmd
    if ($LASTEXITCODE -ne 0) { throw "训练失败" }
    $ck = "$Out/last.pt"
    Copy-Item $ck "$Out/seg$r.pt" -Force   # 每段存一份，map_auto 会分别评估、留最好的
}
Write-Output "==== 全部完成"
