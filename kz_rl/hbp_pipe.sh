#!/usr/bin/env bash
# hb_promax（12-13，本机 3080 Ti）流水线 DAgger，照 dyd_pipe.sh / ari 的做法：
#   先 hbpA：从 ari_best（亚利桑那连跳）练 150M，开局 = 接力搜索路线，老师 = 搜索动作
#   然后每轮：GPU 练第 r 轮（200M）的同时，CPU 评估上一轮（噪声 100 + 确定性 20）→ 收集失败处 → CPU 纠正搜索
#   达标（噪声 ≥80/100 且确定性 20/20）→ runs/hbp_best.pt
cd "$(dirname "$0")"
export KZ_MAP=hb_promax KZ_GPU_SIM=1 KZ_TF32=1 KZ_YAW_JERK=2.0 KZ_YAW_LP=0.4 PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
PFX=hbpD; r=${START_R:-0}
SN=runs/search/hbp_chain_starts.npy; TEACH=runs/search/hbp_chain.npz
LOG=runs/${PFX}_log.txt
STY="--smooth-yaw 0.004 --turn-cap 3.0 --turn-penalty 0.1 --strafe-penalty 0.05 --max-strafes 4 --min-sway 30 --sway-penalty 0.05 --gamma 0.995 --jump-penalty 0.02 --max-jump-presses 4"
COMMON="--hidden 512 --envs 16384 --minibatch 65536 --lock-clocks 1500,2100 --offroute 30,40 --ground-penalty 0.01 --ground-free auto --time-penalty 0.002 --reset-noise 0.08"

if [ -z "$PREV" ]; then
  echo "[$(date +%T)] hbpA：从 runs/ari_best.pt 练 150M（开局 = 搜索路线 323 个，老师 = 搜索动作 48.4s 到 97.18%）" >> $LOG
  S=$(python -c "import torch;print(int(torch.load('runs/ari_best.pt',map_location='cpu',weights_only=False).get('steps',0)/1e6)+1)")
  KZ_TORCH_THREADS=4 OMP_NUM_THREADS=4 python -W ignore ppo.py --steps "$((S+150))e6" --out runs/hbpA --resume runs/ari_best.pt $COMMON \
    --chain-starts $SN --chain-frac 0.85 --teacher-bc $TEACH --teacher-bc-coef 0.5 --bc-coef 0 $STY > runs/hbpA_log.txt 2>&1 < /dev/null
  [ -f runs/hbpA/last.pt ] || { echo "[$(date +%T)] hbpA 失败，停止" >> $LOG; exit 1; }
  echo "    hbpA 训练中全程评估：$(grep -o '全程 *[0-9.]*%' runs/hbpA_log.txt | tail -4 | tr '\n' ' ')" >> $LOG
  PREV=runs/hbpA/last.pt; r=1
fi

side() {  # 评估 + 收集 + 纠正搜索（模型 $1，产出前缀 runs/fix/${PFX}_r$2）
  M=$1; P=runs/fix/${PFX}_r$2
  E=$(python -W ignore eval_relay.py $M --n 100 --noise 0.5 --bin 2 2>&1 | tail -2 | tr '\n' ' ')
  Dt=$(python -W ignore eval_relay.py $M --n 20 --noise 0 --bin 2 2>&1 | tail -2 | tr '\n' ' ')
  echo "    评估 $M 噪声：$E" >> $LOG; echo "    评估 $M 确定性：$Dt" >> $LOG
  fe=$(echo "$E" | grep -o '完赛 [0-9]* 次' | grep -o '[0-9]*'); fd=$(echo "$Dt" | grep -o '完赛 [0-9]* 次' | grep -o '[0-9]*')
  echo "$M ${fe:-0} ${fd:-0}" >> runs/${PFX}_evals.txt
  if [ "${fe:-0}" -ge 80 ] && [ "${fd:-0}" -ge 20 ]; then
    cp $M runs/hbp_best.pt; echo "[$(date +%T)] 达标！$M（噪声 $fe/100，确定性 $fd/20）→ runs/hbp_best.pt" >> $LOG; touch runs/${PFX}_DONE; return
  fi
  echo "[$(date +%T)] 收集 $M 的失败处 → $P" >> $LOG
  python -W ignore dagger_harvest.py $M $SN --prefix $P --reps 4 --from-start 128 --max-fix 12 --gain 3 2>&1 | awk '{print "    " $0}' >> $LOG
  [ -f ${P}_fix.npy ] || return
  nfix=$(python -c "import numpy as np;print(len(np.load('${P}_fix.npy')))"); t0=$(date +%s)
  CMD="KZ_SEARCH_GPU=0 python -W ignore chain_search.py --from-states ${P}_fix.npy --from-row {} --gain 2.5 --pop 1024 --beam 16 --max-hours 0.06 --out ${P}_{}.npz"
  seq 0 $((nfix-1)) | OMP_NUM_THREADS=5 KZ_TORCH_THREADS=5 xargs -P 3 -I{} sh -c "$CMD --policy $M > ${P}_{}_log.txt 2>&1; [ -f ${P}_{}.npz ] || $CMD > ${P}_{}_trk_log.txt 2>&1"
  python - $PFX <<'PY' >> $LOG 2>&1
import sys, os, glob, numpy as np
fs = sorted(glob.glob(f"runs/fix/{sys.argv[1]}_r*_[0-9]*.npz"))
O = [np.load(f)["obs"] for f in fs]; A = [np.load(f)["act"] for f in fs]
if fs:
    tmp = f"runs/fix/{sys.argv[1]}_all_tmp.npz"
    np.savez_compressed(tmp, obs=np.concatenate(O), act=np.concatenate(A)); os.replace(tmp, f"runs/fix/{sys.argv[1]}_all.npz")
print(f"    纠正示范累计 {len(fs)} 段 {sum(len(a) for a in A)} 帧 → runs/fix/{sys.argv[1]}_all.npz")
PY
  echo "    $P 纠正搜索：$nfix 处成功 $(ls ${P}_[0-9]*.npz 2>/dev/null | wc -l) 处，用时 $(( $(date +%s) - t0 ))s" >> $LOG
}

echo "[$(date +%T)] 流水线开始：第 $r 轮，起点 $PREV" >> $LOG
while [ ! -f runs/${PFX}_DONE ]; do
  H=runs/fix/${PFX}_r$((r-1))
  CS=${H}_weighted.npy; [ -f $CS ] || CS=$SN; [ -s ${H}_fail.npy ] && CS="$CS,${H}_fail.npy"
  T=$TEACH; [ -f runs/fix/${PFX}_all.npz ] && T="$T,runs/fix/${PFX}_all.npz"
  name=runs/${PFX}_r$r
  S=$(python -c "import torch;print(int(torch.load('$PREV',map_location='cpu',weights_only=False).get('steps',0)/1e6)+1)")
  echo "[$(date +%T)] 第 $r 轮训练：$PREV -> $name（开局 $CS）" >> $LOG
  KZ_TORCH_THREADS=4 OMP_NUM_THREADS=4 python -W ignore ppo.py --steps "$((S+200))e6" --out $name --resume $PREV --freeze-norm $COMMON \
    --chain-starts $CS --chain-frac 0.85 --teacher-bc $T --teacher-bc-coef ${BCC:-0.5} --bc-coef 0 $STY > ${name}_log.txt 2>&1 < /dev/null &
  TP=$!
  side $PREV $r
  if [ -f runs/${PFX}_DONE ]; then kill $TP 2>/dev/null; sleep 3; nvidia-smi -rgc > /dev/null 2>&1; exit 0; fi
  wait $TP
  if [ ! -f $name/last.pt ]; then echo "[$(date +%T)] $name 失败，停止" >> $LOG; exit 1; fi
  echo "    $name 训练中全程评估：$(grep -o '全程 *[0-9.]*%' ${name}_log.txt | tail -4 | tr '\n' ' ')" >> $LOG
  PREV=$name/last.pt; r=$((r+1))
done
nvidia-smi -rgc > /dev/null 2>&1
