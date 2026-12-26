#!/bin/bash -l
#SBATCH --job-name=ev
#SBATCH --account=anon_project
#SBATCH --partition=gpu
#SBATCH --qos=default
#SBATCH --time=2-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-task=4
#SBATCH --exclusive
#SBATCH --chdir=$OPD_ROOT
#SBATCH --output=$OPD_ROOT/outputs/archive/logs/%x_j%j.log
# 单模型 × 单 benchmark。拆开是因为 MATH-500 占总量 80.7%（64,000 次生成），
# 串行会拖死整体，且单点失败会丢掉已完成 benchmark 的结果。
set -euo pipefail
O=$OPD_ROOT
source $O/activate_opd.sh
python $O/scripts/eval/generate.py --model "$1" --bench "$2" --n "$3" --tp 4 --no-wandb
