#!/usr/bin/env bash
# dyd_bhop 流水线 DAgger（云机 20566）：GPU 训练第 r 轮的同时，用上一轮模型做"评估 + 收集失败处 + GPU 纠正搜索"
# 第 r 轮：训练 runs/dydD_r$r（起点 M(r-1)，开局 = runs/fix/dydD_r$((r-1))_*（M(r-2) 的失败分布），老师 = 全图搜索 + 累计纠正）
#         同时：评估 M(r-1)（达标就停）→ dagger_harvest M(r-1) → runs/fix/dydD_r${r}_* → GPU 纠正搜索 → 合并 dydD_all.npz
# 纠正示范晚一轮用上，换来 GPU 一直在训练。
# 纠正搜索只搜失败最多的 12 处，用 CPU 模拟器（3 个并行 × 7 线程），完全不占显卡；训练进程只给 4 个 CPU 线程
# --turn-free：三处录像本身急转（4.2–7.5°/帧）的弯不扣持续转向分（用户同意 12-12），其余路段转向约束照旧
cd /root/autodl-tmp/kz_rl
export PATH=/root/miniconda3/bin:$PATH KZ_MAP=dyd_bhop KZ_GPU_SIM=1 KZ_TF32=1 KZ_YAW_JERK=2.0 KZ_YAW_LP=0.4 \
  PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 KZ_EVAL_SECONDS=300 KZ_TORCH_THREADS=8 OMP_NUM_THREADS=8
PFX=dydD; PREV=${PREV:?}; r=${START_R:?}
FOCUS=${FOCUS:-}   # 卡点加重（已停用：32.5% 的真正死因是方块状态，见 NSP）
# 32.5%：绕回来落在 31.8–32.3% 刚踩过、已经下沉的方块上。开局状态会把方块全部复位成升起，
# 所以这个窗口里不开局、不从这里搜纠正（改从 31.5% 搜），从这里开局搜出的旧纠正示范不当老师
NSP=31.7-32.75; NSP_FROM=31.5
SN=runs/search/dyd_chain_starts.npy; TEACH=runs/search/dyd_chain.npz
LOG=runs/${PFX}_log.txt
STY="--smooth-yaw 0.004 --turn-cap 3.0 --turn-penalty 0.1 --strafe-penalty 0.05 --max-strafes 4 --min-sway 30 --sway-penalty 0.05 --gamma 0.995 --jump-penalty 0.02 --max-jump-presses 4"

side() {  # 评估 + 收集 + 纠正搜索（模型 $1，产出前缀 runs/fix/${PFX}_r$2）
  M=$1; P=runs/fix/${PFX}_r$2
  E=$(python -W ignore eval_relay.py $M --n 100 --noise 0.5 2>&1 | tail -2 | tr '\n' ' ')
  Dt=$(python -W ignore eval_relay.py $M --n 20 --noise 0 2>&1 | tail -2 | tr '\n' ' ')
  echo "    评估 $M 噪声：$E" >> $LOG; echo "    评估 $M 确定性：$Dt" >> $LOG
  fe=$(echo "$E" | grep -o '完赛 [0-9]* 次' | grep -o '[0-9]*'); fd=$(echo "$Dt" | grep -o '完赛 [0-9]* 次' | grep -o '[0-9]*')
  echo "$M ${fe:-0} ${fd:-0}" >> runs/${PFX}_evals.txt
  if [ "${fe:-0}" -ge 80 ] && [ "${fd:-0}" -ge 20 ]; then
    cp $M runs/dyd_best.pt; echo "[$(date +%T)] 达标！$M（噪声 $fe/100，确定性 $fd/20）→ runs/dyd_best.pt" >> $LOG; touch runs/${PFX}_DONE; return
  fi
  echo "[$(date +%T)] 收集 $M 的失败处 → $P" >> $LOG
  python -W ignore dagger_harvest.py $M $SN --prefix $P --reps 4 --from-start 128 --max-fix 12 --gain 3 2>&1 | awk '{print "    " $0}' >> $LOG
  [ -f ${P}_fix.npy ] || return
  python - ${P}_fix.npy $SN $NSP $NSP_FROM <<'PY' >> $LOG 2>&1
import sys, numpy as np
from mapenv import Course
c = Course(); rs = np.asarray(c.route)[:, 3] / c.length * 100
F = np.load(sys.argv[1]); S = np.load(sys.argv[2]); lo, hi = map(float, sys.argv[3].split("-")); to = float(sys.argv[4])
pf = rs[np.clip(F[:, 10].astype(int), 0, len(rs) - 1)]; bad = (pf >= lo) & (pf <= hi)
if bad.any():
    ps = rs[np.clip(S[:, 10].astype(int), 0, len(rs) - 1)]; cand = np.flatnonzero(np.abs(ps - to) < 0.3)
    rng = np.random.default_rng(len(F)); F[bad] = S[rng.choice(cand, int(bad.sum()))]
    np.save(sys.argv[1], F); print(f"    {int(bad.sum())} 处纠正起点在 {lo}–{hi}%（方块会被复位）→ 改从接力搜索 {to}% 的状态搜")
PY
  nfix=$(python -c "import numpy as np;print(len(np.load('${P}_fix.npy')))"); t0=$(date +%s)
  CMD="KZ_SEARCH_GPU=0 python -W ignore chain_search.py --from-states ${P}_fix.npy --from-row {} --gain 2.5 --pop 1024 --beam 16 --max-hours 0.06 --out ${P}_{}.npz"
  seq 0 $((nfix-1)) | OMP_NUM_THREADS=7 KZ_TORCH_THREADS=7 xargs -P 3 -I{} sh -c "$CMD --policy $M > ${P}_{}_log.txt 2>&1; [ -f ${P}_{}.npz ] || $CMD > ${P}_{}_trk_log.txt 2>&1"
  python - $PFX $NSP <<'PY' >> $LOG 2>&1
import sys, os, glob, numpy as np
from mapenv import Course
c = Course(); rs = np.asarray(c.route)[:, 3] / c.length * 100
lo, hi = map(float, sys.argv[2].split("-"))
def ok(f):  # 起点在不开局窗口里的旧纠正（方块被复位过）不要
    pre, i = f.rsplit("_", 1); R = np.load(pre + "_fix.npy"); r = np.nan_to_num(R[int(i[:-4])])
    return not (lo <= rs[int(np.clip(r[10], 0, len(rs) - 1))] <= hi)
fs = [f for f in sorted(glob.glob(f"runs/fix/{sys.argv[1]}_r*_[0-9]*.npz")) if ok(f)]
O = [np.load(f)["obs"] for f in fs]; A = [np.load(f)["act"] for f in fs]
if fs:
    tmp = f"runs/fix/{sys.argv[1]}_all_tmp.npz"
    np.savez_compressed(tmp, obs=np.concatenate(O), act=np.concatenate(A)); os.replace(tmp, f"runs/fix/{sys.argv[1]}_all.npz")
print(f"    纠正示范累计 {len(fs)} 段 {sum(len(a) for a in A)} 帧 → runs/fix/{sys.argv[1]}_all.npz")
PY
  # 卡点加重（FOCUS="lo:hi:fixlo:fixhi:名字 ..."）：每轮用最新的失败状态和纠正示范重做
  for fz in $FOCUS; do IFS=: read flo fhi fxlo fxhi fname <<< "$fz"
    python -W ignore make_focus.py --pfx $PFX --lo $flo --hi $fhi --fix-lo $fxlo --fix-hi $fxhi --out runs/fix/dyd_$fname 2>&1 | awk '{print "    " $0}' >> $LOG
  done
  echo "    $P 纠正搜索：$nfix 处成功 $(ls ${P}_[0-9]*.npz 2>/dev/null | wc -l) 处，用时 $(( $(date +%s) - t0 ))s" >> $LOG
}

echo "[$(date +%T)] 流水线开始：第 $r 轮，起点 $PREV" >> $LOG
while [ ! -f runs/${PFX}_DONE ]; do
  H=runs/fix/${PFX}_r$((r-1))
  CS=${H}_weighted.npy; [ -f $CS ] || CS=$SN; [ -s ${H}_fail.npy ] && CS="$CS,${H}_fail.npy"
  T=$TEACH; [ -f runs/fix/${PFX}_all.npz ] && T="$T,runs/fix/${PFX}_all.npz"
  for fz in $FOCUS; do fname=${fz##*:}
    [ -f runs/fix/dyd_$fname.npy ] && CS="$CS,runs/fix/dyd_$fname.npy"; [ -f runs/fix/dyd_${fname}_teach.npz ] && T="$T,runs/fix/dyd_${fname}_teach.npz"
  done
  name=runs/${PFX}_r$r
  S=$(python -c "import torch;print(int(torch.load('$PREV',map_location='cpu',weights_only=False).get('steps',0)/1e6)+1)")
  echo "[$(date +%T)] 第 $r 轮训练：$PREV -> $name（开局 $CS）" >> $LOG
  KZ_TORCH_THREADS=4 OMP_NUM_THREADS=4 python -W ignore ppo.py --steps "$((S+400))e6" --out $name --resume $PREV --hidden 512 --freeze-norm --offroute 30,40 \
    --chain-starts $CS --chain-frac 0.85 --teacher-bc $T --teacher-bc-coef ${BCC:-0.5} --bc-coef 0 \
    --ground-penalty 0.01 --ground-free auto --time-penalty 0.002 --reset-noise 0.08 $STY --turn-free 32.2-32.8,74.3-75.3,85.2-86.5 --no-start-pct $NSP > ${name}_log.txt 2>&1 < /dev/null &
  TP=$!
  side $PREV $r
  if [ -f runs/${PFX}_DONE ]; then kill $TP 2>/dev/null; exit 0; fi
  wait $TP
  if [ ! -f $name/last.pt ]; then echo "[$(date +%T)] $name 失败，停止" >> $LOG; exit 1; fi
  echo "    $name 训练中全程评估：$(grep -o '全程 *[0-9.]*%' ${name}_log.txt | tail -4 | tr '\n' ' ')" >> $LOG
  PREV=$name/last.pt; r=$((r+1))
done
