#!/bin/bash -l
#===============================================================================
# Cold-start SFT —— 单节点，只教 <think> 格式
#
#   用法: sbatch scripts/train/coldstart.sbatch 4b        # 或 1p7b / 0p6b
#         TEST=1 sbatch scripts/train/coldstart.sbatch 4b # 5 步冒烟
#
# ⚠ 两条硬约束
#   1. 必须带 keep_think 模板。verl 逐条调 apply_chat_template 会静默剥掉 <think>，
#      信号丢 91%，训出来的模型 <think> 出现率 0%、AIME 比 base 还低。
#      本脚本开跑前强制跑 check_chat_template.py，不过就退出。
#      见 aux_project/docs/verl_SFT_chat_template_think剥离_经验.md
#   2. 三个尺寸配方必须完全相同。全局 batch 固定 16 —— 单节点 4 卡靠
#      train_batch_size=16 / micro=1 得到累积 4，与多节点 micro=1 的优化行为一致。
#      **不要按尺寸调 batch 或 lr**，否则容量轴上容量与训练量混在一起。
#===============================================================================
#SBATCH --job-name=coldstart
#SBATCH --account=anon_project
#SBATCH --partition=gpu
#SBATCH --qos=default
# 6h 足够：1,524 条 × 190 步 ≈ 1.5–2 h。墙钟短能显著改善 backfill 排队。
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-task=4
#SBATCH --exclusive
#SBATCH --chdir=$OPD_ROOT
#SBATCH --output=$OPD_ROOT/outputs/archive/logs/%x_j%j.log
#SBATCH --error=$OPD_ROOT/outputs/archive/logs/%x_j%j.log
set -euo pipefail

CS_SIZE=${1:?用法: sbatch scripts/train/coldstart.sbatch <4b|1p7b|0p6b>}
# ⚠ 变量名不能叫 SIZE —— conda 的 binutils 激活钩子会把 SIZE 覆盖成 x86_64-conda-linux-gnu-size
OPD=$OPD_ROOT
# link_log.sh 用的是 OPD_ROOT，而本脚本历来用 OPD。set -u 下引用未定义变量致命，
# 2026-09-07 因此让两个已成功的冷启动作业以 exit 1 收场，afterok 依赖的 OPD 全被判死。
OPD_ROOT=$OPD
PPO=$AUX_ROOT
case "$CS_SIZE" in
  4b)   MODEL=Qwen3-4B-Base   ;;
  1p7b) MODEL=Qwen3-1.7B-Base ;;
  0p6b) MODEL=Qwen3-0.6B-Base ;;
  *) echo "未知尺寸 $CS_SIZE"; exit 1 ;;
esac

# ── 全尺寸共用配方（任何一项都不要按尺寸调）──────────────────────────────
# 数据目录可覆盖：CS_DATA=data/coldstart_teacher 用教师自己的 rollout 做 SFT
# （2026-09-06 起的新方案：外部 45k 集起点太长，OPD 里长度爆炸）
DATA=${CS_DATA:-${OPD}/data/coldstart}
GLOBAL_BSZ=16          # = 4 卡 × micro 1 × 累积 4
MICRO=1
# MAX_LENGTH 必须 ≥ 数据里最长样本，否则 data.truncation=error 会让作业当场崩。
# 旧集 cap 2048 → 4096 够；教师 rollout 集 cap 7000 → 需要 10240。用 CS_MAXLEN 覆盖。
MAX_LENGTH=${CS_MAXLEN:-4096}
# ⚠ 这个值必须随数据长度改。logits 显存 = TOK_PER_GPU × 151,936 × 2B：
#     24576 → 6.96 GiB   12288 → 3.48 GiB   8192 → 2.32 GiB
#   A100-40G 上 4B 的 FSDP 状态已占 ~31 GiB，24576 会 OOM。
#   2026-09-06 教师数据（mean 4,906）实测：Tried to allocate 6.71 GiB, 4.34 GiB free。
#   旧数据（mean 1,530）用 24576 是为了打满卡 —— 那时每微批能装 16 条。
MAX_TOK_PER_GPU=${CS_TOKPERGPU:-24576}
                       # 这只影响打包效率，不改全局 batch（仍是 16 条/优化步）
EPOCHS=2
LR=2e-5
TMPL=${PPO}/chat_templates/qwen3_sft_keep_think.jinja
SAVE_DIR=${OPD}/ckpts/coldstart_${CS_SIZE}${CS_TAG:-}

[[ -f ${DATA}/train.parquet ]] || { echo "FATAL: 缺 ${DATA}/train.parquet"; exit 1; }
[[ -f $TMPL ]] || { echo "FATAL: 缺 keep_think 模板"; exit 1; }
[[ -e ${OPD}/models/${MODEL} ]] || { echo "FATAL: 缺模型 ${MODEL}"; exit 1; }

source ${PPO}/activate_verl.sh          # verl_sft 环境（torch 2.9 / transformers 5.9）
export WANDB_PROJECT=opd_coldstart
export HYDRA_FULL_ERROR=1

# ── 把 keep_think 模板包进模型目录（verl 从 tokenizer_config 读 chat_template）──
WRAP=${OPD}/.model_wrappers/${MODEL}_keep_think
if [[ ! -f ${WRAP}/.stamp_$(sha256sum $TMPL | cut -c1-12) ]]; then
  rm -rf "$WRAP"; mkdir -p "$WRAP"
  for f in ${OPD}/models/${MODEL}/*; do
    [[ $(basename "$f") == tokenizer_config.json ]] && continue
    ln -sf "$f" "${WRAP}/$(basename "$f")"
  done
  python3 -c "
import json
c=json.load(open('${OPD}/models/${MODEL}/tokenizer_config.json'))
c['chat_template']=open('${TMPL}').read()
json.dump(c, open('${WRAP}/tokenizer_config.json','w'), indent=2)"
  touch "${WRAP}/.stamp_$(sha256sum $TMPL | cut -c1-12)"
fi

# ── 强制检查：<think> 有没有被剥（这一步救过整条 pipeline）──────────────
echo "=== chat template sanity check ==="
python3 ${PPO}/scripts/check_chat_template.py --model_path "$WRAP" \
        --data_file "${DATA}/train.parquet" --n_samples 3 || {
  echo "FATAL: 模板会剥掉 <think>，训下去等于白跑" >&2; exit 1; }
echo "=== OK ==="

# 2026-09-06 OOM 时有 2.88 GiB 是 reserved-but-unallocated（碎片），报错信息本身建议了这个
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# logits 显存闸门。OPD 有 memcalc.py，冷启动此前没有 —— 2026-09-06 就栽在这。
python3 -c "import sys; sys.exit(0 if ${MAX_TOK_PER_GPU}*151936*2/(1024**3) <= 4.0 else 1)" || {
  echo "FATAL: TOK_PER_GPU=${MAX_TOK_PER_GPU} 的 logits 超 4 GiB，会 OOM。用 CS_TOKPERGPU 调小（8192 → 2.32 GiB）"; exit 1; }
echo "[mem] TOK_PER_GPU=${MAX_TOK_PER_GPU} → logits $(python3 -c "print(f'{${MAX_TOK_PER_GPU}*151936*2/(1024**3):.2f}')") GiB ✓"
STEPS_PER_EPOCH=$(python3 -c "import pandas as pd;print(len(pd.read_parquet('${DATA}/train.parquet'))//${GLOBAL_BSZ})")
EXTRA=()
[[ "${TEST:-0}" == "1" ]] && EXTRA+=(trainer.total_training_steps=5) && SAVE_DIR=${SAVE_DIR}-test

echo "[coldstart] ${MODEL} | $(python3 -c "import pandas as pd;print(len(pd.read_parquet('${DATA}/train.parquet')))") 条 | 全局 batch ${GLOBAL_BSZ} (4卡 × micro ${MICRO} × 累积 $((GLOBAL_BSZ/4/MICRO))) | ${STEPS_PER_EPOCH} 步/epoch × ${EPOCHS}"

# checkpoint 不存 FSDP 分片：没存 optimizer，续训本就不可能；收尾也只取
# huggingface/ 复制进 models/。4B 分片约 16G/次 × 2 epoch 是纯死重。
# 2026-09-06：3 个尺寸原需 ~99G，与生产 run 的 147G 一起会撑爆配额。
torchrun --standalone --nnodes=1 --nproc_per_node=4 \
 -m verl.trainer.sft_trainer \
 data.train_files="${DATA}/train.parquet" \
 data.val_files="${DATA}/test.parquet" \
 data.train_batch_size=${GLOBAL_BSZ} \
 data.micro_batch_size_per_gpu=${MICRO} \
 data.max_length=${MAX_LENGTH} \
 data.max_token_len_per_gpu=${MAX_TOK_PER_GPU} \
 data.truncation=error \
 data.enable_thinking_default=true \
 data.ignore_input_ids_mismatch=true \
 data.num_workers=4 \
 model.path="${WRAP}" \
 model.trust_remote_code=true \
 model.enable_gradient_checkpointing=true \
 engine.model_dtype=bfloat16 \
 optim.lr=${LR} \
 optim.lr_scheduler_type=cosine \
 optim.min_lr_ratio=0.1 \
 optim.lr_warmup_steps_ratio=0.01 \
 optim.weight_decay=0.1 \
 trainer.default_local_dir="${SAVE_DIR}" \
 trainer.project_name=opd_coldstart \
 trainer.experiment_name=coldstart_${CS_SIZE} \
 trainer.nnodes=1 \
 trainer.n_gpus_per_node=4 \
 trainer.total_epochs=${EPOCHS} \
 trainer.save_freq=${STEPS_PER_EPOCH} \
 trainer.test_freq=50 \
 checkpoint.save_contents="${CS_SAVE_CONTENTS:-['hf_model','extra']}" \
 trainer.max_ckpt_to_keep=null \
 trainer.resume_mode=auto \
 "${EXTRA[@]}"

echo "[coldstart] 完成 → ${SAVE_DIR}"

# ── 收尾：把冷启动模型**复制**进 models/，而不是软链接到 ckpts/ ──
# ⚠ 2026-09-05 事故：models/Qwen3-*-ColdStart 曾是指向 ckpts/coldstart_*/ 的软链接，
#   清理 ckpts/ 时三个 Pre 基线一起丢了。产物必须自持，不能依赖训练检查点目录存活。
#   注意 `ls -la 路径/`（结尾带斜杠）会跟随软链接、看起来像真实文件 —— 检查要用
#   `ls -la 路径`（不带斜杠）或 readlink。
HF_SRC=$(ls -d ${SAVE_DIR}/global_step_*/huggingface 2>/dev/null | sort -V | tail -1)
# ⚠ 下一段有 rm -rf $MODEL_OUT。CS_TAG 必须把不同配方的产物分开，否则重跑
#   会直接删掉正在被生产 OPD run 使用的模型。（2026-09-06：教师 rollout 版用 CS_TAG=-TR）
MODEL_OUT=${OPD}/models/Qwen3-$(echo ${CS_SIZE} | sed 's/0p6b/0.6B/;s/1p7b/1.7B/;s/4b/4B/')-ColdStart${CS_TAG:-}
if [ -n "$HF_SRC" ] && [ -f "$HF_SRC/config.json" ]; then
  rm -rf "$MODEL_OUT"; mkdir -p "$MODEL_OUT"
  cp -r "$HF_SRC"/* "$MODEL_OUT"/          # 复制，不是软链接
  # ⚠ 不要用 `2>/dev/null || 兜底`。2026-09-06 就是这么出事的：fix_eos.py 当时没有
  #   --model 参数，argparse 报错被吞掉，回退到默认 glob 去修 ckpts/ 里的检查点，
  #   而 models/ 这份副本是**在修之前**复制出去的 —— 于是永远保留错的 eos，模型不会停。
  #   错误必须可见、必须致命。
  python3 ${OPD}/scripts/data/fix_eos.py --model "$MODEL_OUT" || {
    echo "[cs] FATAL: fix_eos.py 失败"; exit 1; }
  # 复用已测过的对齐检查（eos/pad/vocab + 与教师逐 token 的分词等价）
  python3 ${OPD}/scripts/gates/test_token_alignment.py --models "$(basename "$MODEL_OUT")" || {
    echo "[cs] FATAL: token 未与教师对齐 —— 模型不会停或打分会错位，不导出"; exit 1; }
  echo "[cs] 模型已落到 $MODEL_OUT (自持副本)"
  # 归档一份硬链接
  ARC=${OPD}/outputs/archive/checkpoints/coldstart_${CS_SIZE}${CS_TAG:-}
  mkdir -p "$ARC"; for f in "$MODEL_OUT"/*; do ln "$f" "$ARC/$(basename $f)" 2>/dev/null || true; done
else
  echo "[cs] ✗ 找不到 huggingface 输出，未导出模型"
fi
source ${OPD}/scripts/link_log.sh "${OPD}/outputs/archive/runs/coldstart_${CS_SIZE}${CS_TAG:-}"
