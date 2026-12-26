#!/bin/bash -l
#SBATCH --job-name=evalgen
#SBATCH --account=anon_project
#SBATCH --partition=gpu
#SBATCH --qos=default
# 12h 足够：实测单 benchmark 最慢 6.6h（0.6B amc23 @30,720，截断率 0.83）。
# ⚠ 墙钟不是越长越保险 —— Slurm 按声明值做 backfill 排产，48h 的作业几乎插不进空隙。
# 2026-09-08：12 个评测作业因为写了 2 天墙钟全部卡在 (Priority)。
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-task=4
#SBATCH --exclusive
#SBATCH --chdir=$OPD_ROOT
#SBATCH --output=$OPD_ROOT/outputs/archive/logs/%x_j%j.log
set -euo pipefail
MODEL=${1:?模型路径}
O=$OPD_ROOT
source $O/activate_opd.sh

# 清掉 3 天前的 per-job 编译缓存桶。activate_opd.sh 按 SLURM_JOB_ID 分桶（见那里的说明），
# 评测作业数量远多于训练作业 —— 2026-09-12 一批 24 个评测就攒下 5.7 万 inode / 2.1G，
# 项目 inode 配额一度到 91%。所以清理必须在两边都有，不能只放在 opd.sbatch。
for _cd in "$O/.cache/inductor" "$O/.cache/vllm"; do
  [ -d "$_cd" ] && find "$_cd" -maxdepth 1 -mindepth 1 -type d -name 'job_*' -mtime +3 \
    -exec rm -rf {} + 2>/dev/null || true
done
# ── 评测协议（2026-09-05 定稿）─────────────────────────────────────────────
# 格式: benchmark:n[:cap]   —— cap 省略时用 MAXTOK 兜底。
# 每个 benchmark 按其作用配 n 和 cap，不一刀切：
#
#   aime_2026    n=48  cap 30,720   主信号。最难，教师仅完成口径 0.878，动态范围最大
#   amc23        n=48  cap 30,720   主信号。4B→8B 差距 1.51×，OPD 增益最易观测
#   gsm8k200     n=32  cap  8,192   便宜。4B 已 0.902/截断 3%，只用来验"简单题没退化"
#   gpqa_diamond n=8   cap 16,384   跨领域泛化。非数学，n 低是因为它对小模型接近随机
#
# ⚠ cap 上限 30,720：generate.py 用 max_model_len = cap + 2048，
#   而 Qwen3 的 max_position_embeddings = 32,768。
BENCHES=${BENCHES:-"aime_2026:48:30720 amc23:48:30720 gsm8k200:32:8192 gpqa_diamond:8:16384"}
MAXTOK=${MAXTOK:-30720}
LIMIT=${LIMIT:-0}   # >0 时只跑前 N 题（协议冒烟）   # 仅当 BENCHES 条目没写第三段时兜底

# E 层（裸 Base 学生 + Base 基线）必须用 non-thinking 模板评测 —— 它们就是这么训的。
# A 层（SFT 系）留空，走默认的 thinking 模板。
# ⚠ 两者的 closed_think 不可比：non-thinking 模板自己注入 <think>\n\n</think>，
#   这一列对 E 层是平凡满足的，不代表模型学会了闭合。
NOTHINK_FLAG=""
# ⚠ 用 if 而不是 [ ... ] && X ——脚本开头是 set -e，条件为假时 && 整体返回 1，会直接退出。
if [ "${NO_THINKING:-0}" = "1" ]; then NOTHINK_FLAG="--no-thinking"; fi

for BN in $BENCHES; do
  B=$(echo "$BN" | cut -d: -f1)
  N=$(echo "$BN" | cut -d: -f2)
  C=$(echo "$BN" | cut -d: -f3)
  [ -z "$C" ] && C=$MAXTOK
  if [ "$C" -gt 30720 ]; then
    echo "FATAL: $B 的 cap=$C 超过 30720（max_model_len 会超模型的 32768 上限）"; exit 1
  fi
  echo "######## $B (n=$N, cap=$C) ########"
  python $O/scripts/eval/generate.py --model "$MODEL" --bench $B --n $N --tp 4 \
    --max-tokens $C --limit $LIMIT --no-wandb $NOTHINK_FLAG --tag-suffix="${TAG_SUFFIX:-}"
done

# ── 收尾：日志按日期命名。不链进单个 TAG —— 一个作业可能跑多个 benchmark，
#   各 TAG 的 meta.json 里已记 slurm_job_id，可回溯到这里。──
OPD_ROOT=${OPD_ROOT:-$OPD_ROOT}
source ${OPD_ROOT}/scripts/link_log.sh ""   # ⚠ 必须显式传空：
#   link_log.sh 用 $1 作目标目录，而 sbatch 的位置参数 $1 是模型路径，
#   不传会把日志硬链进 models/<模型>/slurm.log（2026-09-05 踩过）。
