#!/bin/bash -l
#===============================================================================
# 省额度评测：一个节点 4 张卡，每个基准独占一张卡（TP=1）并行，而不是 TP=4 串行跑四个基准。
#   动机（2026-09-15）：0.6B 在 TP=4 下只有 ~2,000 tok/s（历史 16 个评测实测），TP 通信是瓶颈。
#   用法:  sbatch scripts/eval/generate_dp.sbatch models/<模型目录>
#   可选:  BENCHES="aime_2026:16:30720 amc23:16:30720 gpqa_diamond:4:16384 gsm8k200:4:8192"
#          NO_THINKING=1   TAG_SUFFIX=-xxx
#   输出与 generate.sbatch 相同（outputs/archive/eval/<模型>__<基准>__n<n>_t<cap>），已存在则 generate.py 拒绝。
#===============================================================================
#SBATCH --job-name=evdp
#SBATCH --account=anon_project
#SBATCH --partition=gpu
#SBATCH --qos=default
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-task=4
#SBATCH --exclusive
#SBATCH --chdir=$OPD_ROOT
#SBATCH --output=$OPD_ROOT/outputs/archive/logs/%x_j%j.log
set -uo pipefail
MODEL=${1:?模型路径（相对 opd_project，如 models/Qwen3-0.6B）}
O=$OPD_ROOT
source $O/activate_opd.sh
BENCHES=${BENCHES:-"aime_2026:16:30720 amc23:16:30720 gpqa_diamond:4:16384 gsm8k200:4:8192"}
NOTHINK_FLAG=""; [ "${NO_THINKING:-0}" = "1" ] && NOTHINK_FLAG="--no-thinking"
LOGD=/tmp/$USER/evdp_$SLURM_JOB_ID; mkdir -p $LOGD
set -- $BENCHES
[ $# -le 4 ] || { echo "FATAL: 最多 4 个基准（每卡一个）"; exit 1; }
g=0; PIDS=(); NAMES=()
for BN in "$@"; do
  B=$(echo "$BN" | cut -d: -f1); N=$(echo "$BN" | cut -d: -f2); C=$(echo "$BN" | cut -d: -f3)
  [ "$C" -le 30720 ] || { echo "FATAL: $B cap=$C > 30720"; exit 1; }
  CC=/tmp/$USER/opd_cc_${SLURM_JOB_ID}_g$g; mkdir -p $CC/vllm $CC/inductor $CC/triton
  echo "[evdp] GPU$g ← $B n=$N cap=$C  $MODEL"
  CUDA_VISIBLE_DEVICES=$g VLLM_CACHE_ROOT=$CC/vllm TORCHINDUCTOR_CACHE_DIR=$CC/inductor TRITON_CACHE_DIR=$CC/triton \
    python $O/scripts/eval/generate.py --model "$MODEL" --bench $B --n $N --tp 1 --gpu-mem 0.90 \
      --max-tokens $C --no-wandb $NOTHINK_FLAG --tag-suffix="${TAG_SUFFIX:-}" > $LOGD/$B.log 2>&1 &
  PIDS+=($!); NAMES+=($B); g=$((g+1))
done
RC=0
for i in "${!PIDS[@]}"; do
  wait ${PIDS[$i]}; e=$?; [ $e -ne 0 ] && RC=1
  echo "===== ${NAMES[$i]} exit $e"; grep -aE "\[eval\]|Error|Traceback|FATAL" $LOGD/${NAMES[$i]}.log | tail -4 | cut -c1-300
  cp $LOGD/${NAMES[$i]}.log $O/outputs/archive/logs/evdp_j${SLURM_JOB_ID}_$(basename $MODEL)_${NAMES[$i]}.log
done
exit $RC
