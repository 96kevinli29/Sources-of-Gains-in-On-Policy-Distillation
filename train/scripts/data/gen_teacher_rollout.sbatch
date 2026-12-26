#!/bin/bash -l
#SBATCH --job-name=teacher_rollout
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
set -euo pipefail
source $OPD_ROOT/activate_opd.sh
python3 scripts/data/gen_teacher_rollout.py "$@"
