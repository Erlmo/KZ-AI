#!/usr/bin/env bash
# Linux 版 train_fail_loop.ps1：每段先用当前模型收集失败前状态，再训练一段
# 用法：bash train_fail_loop.sh <起点模型> <输出目录> <起始百万步> <每段百万步> <段数> "<ppo 额外参数>"
set -e
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8
ck=$1; out=$2; start=$3; seg=$4; rounds=$5; extra=$6
mkdir -p "$out"
for ((r=0; r<rounds; r++)); do
  npy="$out/fail_starts_$r.npy"
  echo "==== 第 $((r+1))/$rounds 段：用 $ck 收集失败前状态"
  python -W ignore make_fail_starts.py "$ck" "$npy"
  steps=$(( (start + seg * (r + 1)) * 1000000 ))
  echo "==== 第 $((r+1))/$rounds 段：训练到 $((steps / 1000000))M 步"
  python -W ignore ppo.py --steps $steps --out "$out" --resume "$ck" --offroute 30,40 --extra-starts "$npy" $extra
  ck="$out/last.pt"
done
echo "==== 全部完成"
