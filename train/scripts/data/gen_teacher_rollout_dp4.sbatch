#!/bin/bash -l
# 一个节点跑 4 个独立进程（每卡一个 8B 副本，tp=1），比 tp=4 跑一个副本吞吐更高。
# 用法: sbatch --array=0-(NODES-1) scripts/data/gen_teacher_rollout_dp4.sbatch <gen_teacher_rollout.py 的参数，不含 --shard/--nshards/--tp>
#   总分片数 = 4 × 数组长度；第 k 个节点处理分片 4k..4k+3。
#SBATCH --job-name=teacher_rollout_dp4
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
#SBATCH --output=$OPD_ROOT/outputs/archive/logs/%x_j%A_%a.log
set -euo pipefail
source $OPD_ROOT/activate_opd.sh
NODES=${SLURM_ARRAY_TASK_COUNT:-1}; K=${SLURM_ARRAY_TASK_ID:-0}; NSH=$((4*NODES))
for g in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$g python3 scripts/data/gen_teacher_rollout.py "$@" --tp 1 --shard $((4*K+g)) --nshards $NSH \
    > outputs/archive/logs/${SLURM_JOB_NAME}_j${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_shard$((4*K+g)).log 2>&1 &
done
wait
