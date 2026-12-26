#!/bin/bash -l
#===============================================================================
# 一个节点 4 张卡，每卡评测一个模型（同一基准），TP=1。
#   用法: BENCH=gpqa_diamond N=8 CAP=30720 sbatch scripts/eval/generate_models_dp.sbatch "models/A" "models/B:nothink" ...
#   模型后缀 :nothink 表示用非思考模板（基座与非思考路线、8B 非思考教师；8B 非思考同时加 TAG_SUFFIX=-nothink）。
#   每个模型也可写成 "models/X|种子|目录后缀|n"（后三项可省），用来把一个模型的采样拆到多张卡上，
#   例如 "models/A|1001|-x48a|24" "models/A|1002|-x48b|24"。种子不同才能保证样本独立。
#   可选 TAG_SUFFIX=-xxx 给结果目录的模型名加后缀（补采样时用，避免与已有结果同名）。
#   可选 EXTRA="..." 原样传给 generate.py（如 --yarn 2 --problem-ids 12,23,26）。
#   可选 LIMIT=N 只跑前 N 题（generate.py 会给目录加 _smokeN，不污染正式归档）。
#===============================================================================
#SBATCH --job-name=evmodels
#SBATCH --account=anon_project
#SBATCH --partition=gpu
#SBATCH --qos=default
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-task=4
#SBATCH --exclusive
#SBATCH --chdir=$OPD_ROOT
#SBATCH --output=$OPD_ROOT/outputs/archive/logs/%x_j%j.log
set -uo pipefail
O=$OPD_ROOT
source $O/activate_opd.sh
[ $# -ge 1 ] && [ $# -le 4 ] || { echo "FATAL: 1–4 个模型"; exit 1; }
LOGD=/tmp/$USER/evm_$SLURM_JOB_ID; mkdir -p $LOGD
g=0; PIDS=(); NAMES=()
for SPEC0 in "$@"; do
  IFS='|' read -r SPEC SEED_I SUF_I N_I <<< "$SPEC0"
  M=${SPEC%%:*}; FLAG=""; SUF="${TAG_SUFFIX:-}"
  if [ "$SPEC" != "$M" ]; then FLAG="--no-thinking"; [ "$(basename $M)" = "Qwen3-8B" ] && SUF="-nothink${TAG_SUFFIX:-}"; fi
  [ -n "${SUF_I:-}" ] && SUF="$SUF_I"
  NN=${N_I:-$N}; SEEDF=""; [ -n "${SEED_I:-}" ] && SEEDF="--seed $SEED_I"
  LIM=""; [ -n "${LIMIT:-}" ] && LIM="--limit $LIMIT"
  CC=/tmp/$USER/opd_cc_${SLURM_JOB_ID}_g$g; mkdir -p $CC/vllm $CC/inductor $CC/triton
  echo "[evm] GPU$g ← $M $FLAG $SUF | $BENCH n=$NN cap=$CAP seed=${SEED_I:-default} $LIM"
  CUDA_VISIBLE_DEVICES=$g VLLM_CACHE_ROOT=$CC/vllm TORCHINDUCTOR_CACHE_DIR=$CC/inductor TRITON_CACHE_DIR=$CC/triton \
    python $O/scripts/eval/generate.py --model "$M" --bench $BENCH --n $NN --tp 1 --gpu-mem 0.90 \
      --max-tokens $CAP --no-wandb ${EXTRA:-} $FLAG --tag-suffix="$SUF" $SEEDF $LIM > $LOGD/g$g.log 2>&1 &
  PIDS+=($!); NAMES+=("$(basename $M)$SUF"); g=$((g+1))
done
RC=0
for i in "${!PIDS[@]}"; do
  wait ${PIDS[$i]}; e=$?; [ $e -ne 0 ] && RC=1
  echo "===== ${NAMES[$i]} exit $e"; grep -aE "\[eval\]|Error|Traceback|FATAL|tok/s" $LOGD/g$i.log | tail -4 | cut -c1-300
  cp $LOGD/g$i.log $O/outputs/archive/logs/evm_j${SLURM_JOB_ID}_${NAMES[$i]}_${BENCH}.log
done
# LiveCodeBench：生成后在本节点执行代码判分（无 CPU 分区额度，判分也放在这里）
if [[ "$BENCH" == lcb* || "$BENCH" == bbh* ]]; then
  for SPEC0 in "$@"; do
    IFS='|' read -r SPEC SEED_I SUF_I N_I <<< "$SPEC0"
    M=${SPEC%%:*}; SUF="${TAG_SUFFIX:-}"; [ "$SPEC" != "$M" ] && [ "$(basename $M)" = "Qwen3-8B" ] && SUF="-nothink${TAG_SUFFIX:-}"
    [ -n "${SUF_I:-}" ] && SUF="$SUF_I"; NN=${N_I:-$N}
    D=$O/outputs/archive/eval/$(basename $M)${SUF}__${BENCH}__n${NN}_t${CAP}${LIMIT:+_smoke$LIMIT}
    if [[ "$BENCH" == bbh* ]]; then SC="$O/scripts/eval/bbh_score.py $D"; else SC="$O/scripts/eval/lcb_score.py $D 120"; fi
    [ -f "$D/samples.jsonl" ] && python $SC || echo "[evm] 跳过判分：$D 不存在"
  done
fi
exit $RC
