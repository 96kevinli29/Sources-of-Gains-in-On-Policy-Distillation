#!/bin/bash -l
#SBATCH --job-name=fc_precheck
#SBATCH --account=anon_project
#SBATCH --partition=gpu
#SBATCH --qos=default
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-task=4
#SBATCH --exclusive
#SBATCH --chdir=$OPD_ROOT
#SBATCH --output=$OPD_ROOT/outputs/archive/logs/%x_j%j.log
# Two forced-answer models in parallel, two step windows each: one GPU per (model, window).
set -uo pipefail
source $OPD_ROOT/activate_opd.sh
O=outputs/archive/analysis/${PRECHECK_OUT:-forced_cut_precheck_20261107}; mkdir -p $O
g=0
for M in Qwen3-1.7B-ColdStart Qwen3-1.7B-OPD-142steps-s2; do
  for W in 6-20 21-40; do
    VLLM_WORKER_MULTIPROC_METHOD=spawn CUDA_VISIBLE_DEVICES=$g python3 scripts/analysis/forced_cut_precheck.py --model models/$M --steps $W --out $O/${M}_steps${W}.json \
      > $O/${M}_steps${W}.log 2>&1 &
    g=$((g+1))
  done
done
wait
for f in $O/*.json; do echo "== $f"; python3 -c "import json;d=json.load(open('$f'));print({k:v for k,v in d.items() if k not in ('examples','fails')})"; done
