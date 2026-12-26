#!/bin/bash -l
#===============================================================================
# 快速验证一个模型（2026-09-16，X6 ES-212 起用）：1 节点 4 卡，每卡一个任务并行。
#   GPU0  训练题同题探针（probe_student_rollout.py，A_A3_0p6b_s2 第 1 步 128 题，16K，seed 0）
#   GPU1-3 gsm8k200 / amc23 / aime_2026，各 n=4（generate.py，TP=1）
#   用法: sbatch scripts/eval/quick_check.sbatch <models/ 下目录名> <探针输出目录>
#   都只写新文件，已存在则拒绝。
#===============================================================================
#SBATCH --job-name=quick
#SBATCH --account=anon_project
#SBATCH --partition=gpu
#SBATCH --qos=default
#SBATCH --time=01:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-task=4
#SBATCH --exclusive
#SBATCH --chdir=$OPD_ROOT
#SBATCH --output=$OPD_ROOT/outputs/archive/logs/%x_j%j.log
set -uo pipefail
M=${1:?模型名}; POUT=${2:?探针输出目录}
O=$OPD_ROOT
source $O/activate_opd.sh
LOGD=/tmp/$USER/quick_$SLURM_JOB_ID; mkdir -p $LOGD $O/$POUT
cc() { local d=/tmp/$USER/opd_cc_${SLURM_JOB_ID}_g$1; mkdir -p $d/vllm $d/inductor $d/triton
       echo "CUDA_VISIBLE_DEVICES=$1 VLLM_CACHE_ROOT=$d/vllm TORCHINDUCTOR_CACHE_DIR=$d/inductor TRITON_CACHE_DIR=$d/triton"; }
PIDS=(); NAMES=()
env $(cc 0) python $O/scripts/analysis/probe_student_rollout.py --model $M --run A_A3_0p6b_s2 --step 1 \
  --max-tokens 16384 --gpu-mem 0.90 --seed 0 --out $O/$POUT > $LOGD/probe.log 2>&1 &
PIDS+=($!); NAMES+=(probe)
g=1
for BN in gsm8k200:4:8192 amc23:4:30720 aime_2026:4:30720; do
  B=${BN%%:*}; R=${BN#*:}; N=${R%%:*}; C=${R#*:}
  env $(cc $g) python $O/scripts/eval/generate.py --model models/$M --bench $B --n $N --tp 1 --gpu-mem 0.90 \
    --max-tokens $C --no-wandb > $LOGD/$B.log 2>&1 &
  PIDS+=($!); NAMES+=($B); g=$((g+1))
done
RC=0
for i in "${!PIDS[@]}"; do
  wait ${PIDS[$i]}; e=$?; [ $e -ne 0 ] && RC=1
  echo "===== ${NAMES[$i]} exit $e"; grep -aE "\[eval\]|\[probe\]|Error|Traceback|FATAL" $LOGD/${NAMES[$i]}.log | tail -4 | cut -c1-300
  cp $LOGD/${NAMES[$i]}.log $O/outputs/archive/logs/quick_j${SLURM_JOB_ID}_${M}_${NAMES[$i]}.log
done
exit $RC
