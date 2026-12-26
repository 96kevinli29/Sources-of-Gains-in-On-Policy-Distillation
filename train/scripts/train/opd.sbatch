#!/bin/bash -l
#===============================================================================
# OPD 训练（多节点 Ray）—— A 层 + B1
#
#   用法:  sbatch scripts/train/opd.sbatch <ARM>
#   例:    sbatch scripts/train/opd.sbatch A1_4b
#          SEED=2 sbatch scripts/train/opd.sbatch A1_4b
#
#   参数全部来自 configs/common.env + configs/<ARM>.env，本脚本不硬编码超参。
#   节点分配: teacher 独占 1 节点(TP=4)，student 占其余。--nodes 由 configs 的 NODES 决定，
#   也可以在命令行用 sbatch --nodes=N 覆盖。
#===============================================================================
#SBATCH --job-name=opd
#SBATCH --account=anon_project
#SBATCH --partition=gpu
#SBATCH --qos=default
#SBATCH --time=2-00:00:00   # qos=default 上限是 2 天，不是 24h
#SBATCH --nodes=3
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-task=4
#SBATCH --exclusive
#SBATCH --chdir=$OPD_ROOT
#SBATCH --output=$OPD_ROOT/outputs/archive/logs/%x_j%j.log
#SBATCH --error=$OPD_ROOT/outputs/archive/logs/%x_j%j.log
set -euo pipefail

ARM=${1:?用法: sbatch scripts/train/opd.sbatch <ARM>   (见 configs/)}
OPD_ROOT=$OPD_ROOT
# ⚠ arm 必须先 source。所有值都是 ${VAR:-默认} 形式，先 source 的一方的默认值会
#   "占位"，后者的默认值就再也生效不了。2026-09-10：E 层想把 MAX_RESP 覆盖成 8192
#   但 common.env 先设了 7168，arm 里的 ${MAX_RESP:-8192} 看到已有值就保留 7168。
#   调换后：arm 默认 > common 默认 > 内置默认，而命令行 env 仍高于全部三者。
#   已验证对 A 层行为中性（A 层 arm 只设 common 不设的变量，零重叠）。
#   顺带修正一处：common 的 LOSS_SCALE_FACTOR=${LOSS_SCALE_FACTOR:-${MAX_RESP}}
#   现在能正确跟随 arm 覆盖后的 MAX_RESP。
set -a; source "${OPD_ROOT}/configs/${ARM}.env"; source "${OPD_ROOT}/configs/common.env"; set +a

# ── 环境选择 ──────────────────────────────────────────────────────────────
# A/E 层(Qwen3) 用 activate_opd.sh: transformers 4.57.6 / vllm 0.11.2 / verl@9f73954
# F 层(Qwen3.5) 用 activate_qwen35.sh: transformers 5.10.4 / vllm 0.29.0 / verl@10db40d
#   —— Qwen3.5 是 model_type=qwen3_5 的新架构，旧栈根本不认。
# 两套并存而非升级：A/E 层的全部结论只有在旧环境下才能复现。
# arm 的 env 文件里设 ACTIVATE 决定用哪套（默认旧的，保证 A/E 层行为零变化）。
ACTIVATE=${ACTIVATE:-activate_opd.sh}

# verl 0.10 起默认走 v1 训练器（trainer.use_v1=true），而我们的补丁打在 v0 的
# ray_trainer.py 上 —— 走 v1 补丁会**静默失效**，比报错危险得多。
# 且 v1 还要额外的 transfer_queue 包（不在 install_requires 里）。
# 旧 verl(A/E 层)没有 use_v1 这个键，无条件传会 Hydra "not in struct"，所以条件化。
USE_V1_FLAG=""
if [ -n "${TRAINER_USE_V1:-}" ]; then USE_V1_FLAG="trainer.use_v1=${TRAINER_USE_V1}"; fi

# attention 实现。verl 默认 flash_attention_2，但 flash-attn 在 PyPI 只有源码包，
# 没有匹配 torch 2.13/cu13/cp312 的预编译轮子，现编要几小时且需要 nvcc 工具链。
# F 层(Qwen3.5) 退到 sdpa —— 数学等价，慢一些但不用编译。
# A/E 层留空，沿用旧环境里已装好的 flash_attn 2.8.3，行为零变化。
ATTN_FLAG=""
if [ -n "${ATTN_IMPL:-}" ]; then
  ATTN_FLAG="+actor_rollout_ref.model.override_config.attn_implementation=${ATTN_IMPL}"
fi
[[ -f "${OPD_ROOT}/${ACTIVATE}" ]] || { echo "FATAL: 找不到 ${OPD_ROOT}/${ACTIVATE}"; exit 1; }
source "${OPD_ROOT}/${ACTIVATE}"
echo "[env] ${ACTIVATE}  python=$(command -v python)"

# 清掉 3 天前的 per-job 编译缓存桶（见 activate_*.sh 的说明）。只删 job_* 目录，
# 交互式会话用的共享 vllm/inductor 目录不动。
for _cd in "${OPD_ROOT}/.cache/inductor" "${OPD_ROOT}/.cache/vllm"; do
  [[ -d $_cd ]] && find "$_cd" -maxdepth 1 -mindepth 1 -type d -name 'job_*' -mtime +3 \
    -exec rm -rf {} + 2>/dev/null || true
done
unset PYTORCH_CUDA_ALLOC_CONF 2>/dev/null || true   # 与 vLLM 显存池不兼容 (PyTorch #147851)
export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-0}
# 2026-09-17（WORKLOG #75）：vLLM 单步执行超时默认 300 s。5217747 的教师（Qwen3-8B）在第 1 步首次 prompt_logprobs 调用时
#   卡满 300 s 被判死（RPC call to sample_tokens timed out）。慢存储下首调编译 / 加载可以很久（4B 那次第 1 步 851 s）。放宽到 30 分钟；
#   在 ray start 之前 export，raylet 拉起的 vLLM 进程继承。
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=${VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS:-1800}
[[ -d /sys/class/net/ib0 ]] && export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-ib0}
export WANDB_PROJECT

GPUS_PER_NODE=4
NNODES=${SLURM_JOB_NUM_NODES}
TEACHER_NODES=1
STUDENT_NODES=$(( NNODES - TEACHER_NODES ))
[[ $STUDENT_NODES -ge 1 ]] || { echo "需要 ≥2 节点"; exit 1; }

# ⚠ 必须用 data/eval/ 下模板对齐过的版本。my_data/ 里的用的是旧的 "Answer:" 模板，
#   与训练数据（boxed）不一致，直接拿来 val 等于在没训过的格式上提问。
#   ⚠ 定义必须在前置检查之前 —— set -u 下引用未定义变量直接致命（2026-09-04 踩过）。
VAL_AIME=${OPD_ROOT}/data/eval/aime_2025/test.parquet
VAL_AMC=${OPD_ROOT}/data/eval/amc23/test.parquet

# ---------- 前置检查 ----------
[[ -e "$STUDENT_MODEL" ]] || { echo "FATAL: 学生模型不存在 $STUDENT_MODEL"; exit 1; }
[[ -e "$TEACHER_MODEL" ]] || { echo "FATAL: teacher 不存在 $TEACHER_MODEL"; exit 1; }

# ── 防覆盖（2026-09-14 定为硬规则：任何情况下不得覆盖已有实验结果）──────────────
# 本次实验的 rollout 归档或 checkpoint 目录已有内容 → 直接退出，不写任何东西（包括 meta.json）。
# 续训等确需写入已有目录的情形，显式设 ALLOW_EXISTING_RUN=1。
_RUN_ROLL=${OPD_ROOT}/outputs/archive/runs/${EXP_NAME}/rollouts
_RUN_CKPT=${OPD_ROOT}/ckpts/${EXP_NAME}
if [ "${ALLOW_EXISTING_RUN:-0}" != "1" ]; then
  if [ -d "$_RUN_ROLL" ] && [ -n "$(ls -A "$_RUN_ROLL" 2>/dev/null)" ]; then
    echo "FATAL: $_RUN_ROLL 已有内容，拒绝覆盖。换 EXP_NAME，或确认续训后设 ALLOW_EXISTING_RUN=1"; exit 1
  fi
  if [ -d "$_RUN_CKPT" ] && [ -n "$(ls -A "$_RUN_CKPT" 2>/dev/null)" ]; then
    echo "FATAL: $_RUN_CKPT 已有内容，拒绝覆盖。换 EXP_NAME，或确认续训后设 ALLOW_EXISTING_RUN=1"; exit 1
  fi
fi
echo "[guard] 输出目录无冲突: runs/${EXP_NAME}  ckpts/${EXP_NAME}"
[[ -f "$TRAIN_FILE"    ]] || { echo "FATAL: 训练数据不存在 $TRAIN_FILE —— 先跑 scripts/data/prepare_dapo_eopd.py"; exit 1; }
[[ -f "$VAL_AIME"      ]] || { echo "FATAL: 缺模板对齐的评测集 —— 先跑 scripts/data/prepare_eval_eopd.py"; exit 1; }

# 显存预算闸门 —— 在 Ray 引导之前算清楚，别再用 50 分钟的作业去发现 OOM。
# 模型经三次实测 OOM 标定 (WORKLOG #17)；不安全直接退出并打印可调旋钮。
# ---------- 步数与保存点：从实际数据算，不硬编码 ----------
# verl train_dataloader 是 drop_last=True，且训练循环在数据耗尽时结束。
# 若 total_training_steps > 数据能支撑的步数，is_last_step 恒为假 → 终点模型丢失。
_SCHED_ARGS=(--train-file "$TRAIN_FILE" --tbs "$TBS" --epochs "$EPOCHS" --keep "$KEEP_CKPT")
[[ "$MAX_STEPS" != "auto" ]] && _SCHED_ARGS+=(--max-steps "$MAX_STEPS")
[[ "$SAVE_FREQ" != "auto" ]] && _SCHED_ARGS+=(--save-freq "$SAVE_FREQ")
_SCHED=$(python3 "${OPD_ROOT}/scripts/gates/step_schedule.py" "${_SCHED_ARGS[@]}" --shell) || {
  python3 "${OPD_ROOT}/scripts/gates/step_schedule.py" "${_SCHED_ARGS[@]}"
  echo "FATAL: 步数/保存点配置会丢掉终点模型 —— 见上"; exit 1; }
eval "$_SCHED"
python3 "${OPD_ROOT}/scripts/gates/step_schedule.py" "${_SCHED_ARGS[@]}" | sed 's/^/[steps] /'
export MAX_STEPS SAVE_FREQ

# ENABLE_THINKING=False 走 EOPD 原始设置：prompt 尾部预置空 think 块，模型直接写答案。
# 裸 Base 学生必须用这个（它没有思维格式）。A 层（冷启动学生）保持 True。
if [[ "${ENABLE_THINKING:-True}" == "False" ]]; then
  THINKING_FLAG="+data.apply_chat_template_kwargs.enable_thinking=False"
else
  THINKING_FLAG=""
fi
echo "[opd] enable_thinking=${ENABLE_THINKING:-True}"

MAX_NUM_TOK=$(( MAX_PROMPT + MAX_RESP + 1 ))
# 引擎上限取「训练」与「val」的较大者 —— val 补丁靠 sampling_params 注入 max_tokens，
# 但 vllm_async_server 会再 min(max_tokens, max_model_len - prompt)，引擎不够大就白搭。
ENGINE_MAX_LEN=$(( MAX_PROMPT + (VAL_MAXTOK > MAX_RESP ? VAL_MAXTOK : MAX_RESP) + 1 ))
PER_GPU_TOK=${PER_GPU_TOK:-$(( MAX_NUM_TOK * PER_GPU_TOK_MULT ))}
export MAX_NUM_TOK PER_GPU_TOK
# val 独立预算补丁的静态自检（秒级，不需要 GPU）。
# 2026-09-06：这个补丁分四轮冒烟才凑齐五处，其中三次失败本地就能抓到。
MAX_PROMPT=$MAX_PROMPT MAX_RESP=$MAX_RESP VAL_MAXTOK=$VAL_MAXTOK \
  python3 "${OPD_ROOT}/scripts/gates/test_val_budget.py" >/dev/null 2>&1 || {
  echo "FATAL: val 预算补丁自检未过 —— 跑 scripts/gates/test_val_budget.py 看详情"; exit 1; }
echo "[gate] val 预算补丁自检 ✓"
# val 指标 nan 感知聚合自检（score_if_closed 是核心诊断量，被 nan 传染就等于没有）
python3 "${OPD_ROOT}/scripts/gates/test_nan_metrics.py" >/dev/null 2>&1 || {
  echo "FATAL: val 指标 nan 聚合自检未过 —— 跑 scripts/gates/test_nan_metrics.py 看详情"; exit 1; }
echo "[gate] val 指标 nan 聚合自检 ✓"
# 步数/保存点逻辑自检（2026-09-07 丢过所有 run 的终点模型）
python3 "${OPD_ROOT}/scripts/gates/test_step_schedule.py" >/dev/null 2>&1 || {
  echo "FATAL: 步数/保存点自检未过 —— 跑 scripts/gates/test_step_schedule.py 看详情"; exit 1; }
echo "[gate] 步数/保存点自检 ✓"
# sbatch 续行块内混入注释会静默丢弃后续所有参数（2026-09-07 事故，77 个 override 只剩 12）
python3 "${OPD_ROOT}/scripts/gates/test_sbatch_continuation.py" >/dev/null 2>&1 || {
  echo "FATAL: sbatch 续行自检未过 —— 跑 scripts/gates/test_sbatch_continuation.py 看详情"; exit 1; }
echo "[gate] sbatch 续行自检 ✓"
python3 "${OPD_ROOT}/scripts/gates/memcalc.py" --student "$STUDENT_MODEL" --quiet || {
  echo "FATAL: 显存预算不通过 —— 调上面的旋钮后重提，不要直接提交"; exit 1; }
echo "[mem] 预算闸门通过 (PER_GPU_TOK=${PER_GPU_TOK})"

# ---------- Ray 集群引导 ----------
mapfile -t NODES_L < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
HEAD=${NODES_L[0]}
HEAD_IP=$(srun --nodes=1 --ntasks=1 -w "$HEAD" hostname --ip-address | awk '{print $1}')
PORT=6379
export RAY_ADDRESS="${HEAD_IP}:${PORT}"
RAYCLI="python -m ray.scripts.scripts"
ACT="source ${OPD_ROOT}/${ACTIVATE} >/dev/null 2>&1"
echo "[ray] head=$HEAD ip=$HEAD_IP nnodes=$NNODES (teacher=$TEACHER_NODES student=$STUDENT_NODES)"

# Ray 引导加固（2026-09-15，WORKLOG #67）：文件系统元数据慢时 import ray 就要 30 s+，而 ray 硬编码 raylet 30 s 内必须注册，
#   两次提交都在引导阶段超时。改为：头节点不起 dashboard；头节点就绪后再起工作节点；每个节点 ray start 失败自动重试 3 次；
#   10 分钟内集群不成形直接退出，不再让训练进程空等占节点。训练参数不受影响。
srun --nodes=1 --ntasks=1 -w "$HEAD" \
  bash -c "${ACT}; for t in 1 2 3; do ${RAYCLI} start --head --node-ip-address=${HEAD_IP} --port=${PORT} --num-gpus=${GPUS_PER_NODE} --include-dashboard=false --block && exit 0; echo \"[ray] head start 失败，重试 \$t\"; ${RAYCLI} stop --force >/dev/null 2>&1; sleep 20; done; exit 1" &
set +e
for w in $(seq 1 40); do
  python -c "import ray; ray.init(address='${HEAD_IP}:${PORT}', logging_level='ERROR')" >/dev/null 2>&1 && { echo "[ray] head 就绪（第 ${w} 次探测）"; break; }
  sleep 10
done
set -e
for ((i=1; i<NNODES; i++)); do
  srun --nodes=1 --ntasks=1 -w "${NODES_L[$i]}" \
    bash -c "${ACT}; for t in 1 2 3; do ${RAYCLI} start --address=${HEAD_IP}:${PORT} --num-gpus=${GPUS_PER_NODE} --block && exit 0; echo \"[ray] worker start 失败，重试 \$t\"; ${RAYCLI} stop --force >/dev/null 2>&1; sleep 20; done; exit 1" &
  sleep 15
done
sleep 25
set +e
for w in $(seq 1 60); do
  # ⚠ 必须用当前环境的 python，不能硬编码 venv_opd —— F 层(Qwen3.5)走 venvs/qwen35，
  #   旧 venv 里根本没有 ray，ray.init 失败被 2>/dev/null 吞掉，只剩一个 "alive: ?/3"，
  #   看不出是检查坏了还是集群没起（2026-09-12 冒烟 5203699 踩到）。
  ALIVE=$(python -c "import ray; ray.init(address='auto', logging_level='ERROR'); print(sum(1 for n in ray.nodes() if n['Alive']))" 2>/dev/null | tail -1)
  echo "[ray]   alive: ${ALIVE:-?}/$NNODES"
  [[ "${ALIVE:-0}" -ge "$NNODES" ]] && { echo "[ray] 集群成形 ✓"; break; }
  sleep 10
done
set -e
[[ "${ALIVE:-0}" -ge "$NNODES" ]] || { echo "FATAL: Ray 集群 10 分钟内未成形（alive ${ALIVE:-?}/$NNODES），退出以免空占节点"; exit 1; }

MAX_NUM_TOK=$(( MAX_PROMPT + MAX_RESP + 1 ))
# 引擎上限取「训练」与「val」的较大者 —— val 补丁靠 sampling_params 注入 max_tokens，
# 但 vllm_async_server 会再 min(max_tokens, max_model_len - prompt)，引擎不够大就白搭。
ENGINE_MAX_LEN=$(( MAX_PROMPT + (VAL_MAXTOK > MAX_RESP ? VAL_MAXTOK : MAX_RESP) + 1 ))
PER_GPU_TOK=${PER_GPU_TOK:-$(( MAX_NUM_TOK * PER_GPU_TOK_MULT ))}   # 4096 序列下可以打包多条；12K 时才需要收紧

echo "[opd] arm=$ARM student=$(basename "$STUDENT_MODEL") teacher=$(basename "$TEACHER_MODEL")"
echo "[opd] loss=$LOSS_MODE pg=$USE_PG topk=$TOPK | TBS=$TBS lr=$LR resp=$MAX_RESP steps=$MAX_STEPS"
RUNDIR=${OPD_ROOT}/outputs/archive/runs/${EXP_NAME}
mkdir -p "$RUNDIR"
# meta.json —— 溯源。见 outputs/archive/README.md
python3 -c "
import json,os
json.dump(dict(exp_name='${EXP_NAME}', arm='${ARM}',
  student=os.path.basename('${STUDENT_MODEL}'), teacher=os.path.basename('${TEACHER_MODEL}'),
  max_resp=${MAX_RESP}, loss_agg_mode='${LOSS_AGG_MODE}', loss_scale_factor=${LOSS_SCALE_FACTOR},
  loss_max_clamp=${LOSS_MAX_CLAMP}, lr='${LR}', lr_warmup_steps=${LR_WARMUP_STEPS},
  tbs=${TBS}, mini=${MINI}, rollout_n=${ROLLOUT_N}, max_steps=${MAX_STEPS}, epochs=${EPOCHS},
  rollout_mem=${ROLLOUT_MEM}, teacher_mem=${TEACHER_MEM}, per_gpu_tok=${PER_GPU_TOK},
  save_freq=${SAVE_FREQ}, keep_ckpt=${KEEP_CKPT}, train_file=os.path.basename('${TRAIN_FILE}'), shuffle='${SHUFFLE:-True}', seed='${SEED:-1}',
  slurm_job_id=os.environ.get('SLURM_JOB_ID'), nodes=os.environ.get('SLURM_NODELIST'),
  started_at=os.popen('date -Iseconds').read().strip()),
  open('$RUNDIR/meta.json','w'), ensure_ascii=False, indent=2)
"
echo "[opd] agg=$LOSS_AGG_MODE scale=$LOSS_SCALE_FACTOR clamp=$LOSS_MAX_CLAMP warmup=$LR_WARMUP_STEPS  # 长度爆炸修正 WORKLOG #19"

python3 -m verl.trainer.main_ppo \
  ${USE_V1_FLAG} \
  ${ATTN_FLAG} \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  reward.custom_reward_function.path=${OPD_ROOT}/scripts/reward/opd_reward.py \
  reward.custom_reward_function.name=compute_score \
  data.train_files="['$TRAIN_FILE']" \
  data.val_files="['$VAL_AIME', '$VAL_AMC']" \
  data.train_batch_size=${TBS} \
  data.max_prompt_length=${MAX_PROMPT} \
  data.max_response_length=${MAX_RESP} \
  data.filter_overlong_prompts=True \
  data.truncation='error' \
  ${THINKING_FLAG} \
  data.shuffle=${SHUFFLE:-True} \
  data.seed=${SEED:-1} \
  actor_rollout_ref.model.path="$STUDENT_MODEL" \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.model.enable_activation_offload=True \
  actor_rollout_ref.actor.optim.lr=${LR} \
  actor_rollout_ref.actor.optim.lr_warmup_steps=${LR_WARMUP_STEPS} \
  actor_rollout_ref.actor.loss_agg_mode=${LOSS_AGG_MODE} \
  actor_rollout_ref.actor.loss_scale_factor=${LOSS_SCALE_FACTOR} \
  actor_rollout_ref.actor.ppo_mini_batch_size=${MINI} \
  actor_rollout_ref.actor.use_dynamic_bsz=True \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${PER_GPU_TOK} \
  actor_rollout_ref.actor.fsdp_config.param_offload=True \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
  actor_rollout_ref.actor.fsdp_config.fsdp_size=${FSDP_SIZE} \
  actor_rollout_ref.actor.ulysses_sequence_parallel_size=${ULYSSES_SP} \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.enforce_eager=${ENFORCE_EAGER} \
  actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP:-1} \
  actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_MEM} \
  actor_rollout_ref.rollout.max_num_seqs=${MAX_NUM_SEQS} \
  actor_rollout_ref.rollout.n=${ROLLOUT_N} \
  actor_rollout_ref.rollout.temperature=${ROLLOUT_TEMP} \
  actor_rollout_ref.rollout.top_p=${ROLLOUT_TOPP} \
  actor_rollout_ref.rollout.max_model_len=${ENGINE_MAX_LEN} \
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${PER_GPU_TOK} \
  actor_rollout_ref.rollout.val_kwargs.n=${VAL_N} \
  actor_rollout_ref.rollout.val_kwargs.response_length=${VAL_MAXTOK} \
  actor_rollout_ref.rollout.val_kwargs.do_sample=True \
  actor_rollout_ref.rollout.val_kwargs.temperature=${VAL_TEMP} \
  actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
  distillation.enabled=True \
  distillation.n_gpus_per_node=${GPUS_PER_NODE} \
  distillation.nnodes=${TEACHER_NODES} \
  distillation.teacher_models.teacher_model.model_path="$TEACHER_MODEL" \
  distillation.teacher_models.teacher_model.inference.tensor_model_parallel_size=${TEACHER_TP} \
  distillation.teacher_models.teacher_model.inference.name=vllm \
  distillation.teacher_models.teacher_model.inference.enforce_eager=${ENFORCE_EAGER} \
  distillation.teacher_models.teacher_model.inference.gpu_memory_utilization=${TEACHER_MEM} \
  distillation.teacher_models.teacher_model.inference.max_model_len=${MAX_NUM_TOK} \
  distillation.teacher_models.teacher_model.inference.max_num_seqs=${TEACHER_MAX_NUM_SEQS} \
  distillation.teacher_models.teacher_model.inference.max_num_batched_tokens=${TEACHER_MAX_BATCHED_TOKENS} \
  +distillation.teacher_models.teacher_model.inference.enable_sleep_mode=${TEACHER_SLEEP} \
  distillation.distillation_loss.loss_mode=${LOSS_MODE} \
  distillation.distillation_loss.topk=${TOPK} \
  distillation.distillation_loss.use_task_rewards=False \
  distillation.distillation_loss.use_policy_gradient=${USE_PG} \
  distillation.distillation_loss.loss_max_clamp=${LOSS_MAX_CLAMP} \
  distillation.distillation_loss.log_prob_min_clamp=-10.0 \
  trainer.balance_batch=True \
  trainer.logger='["console","wandb"]' \
  trainer.project_name=${WANDB_PROJECT} \
  trainer.experiment_name=${EXP_NAME} \
  trainer.n_gpus_per_node=${GPUS_PER_NODE} \
  trainer.nnodes=${STUDENT_NODES} \
  trainer.val_before_train=${VAL_BEFORE_TRAIN} \
  trainer.save_freq=${SAVE_FREQ} \
  trainer.max_actor_ckpt_to_keep=${KEEP_CKPT} \
  actor_rollout_ref.actor.checkpoint.save_contents=${SAVE_CONTENTS} \
  trainer.test_freq=${TEST_FREQ} \
  trainer.total_epochs=${EPOCHS} \
  trainer.total_training_steps=${MAX_STEPS} \
  +ray_kwargs.ray_init.address=auto \
  trainer.rollout_data_dir=${OPD_ROOT}/outputs/archive/runs/${EXP_NAME}/rollouts/train \
  trainer.validation_data_dir=${OPD_ROOT}/outputs/archive/runs/${EXP_NAME}/rollouts/val \
  trainer.default_local_dir=${OPD_ROOT}/ckpts/${EXP_NAME} \
  "${@:2}"

# ── 收尾：日志按日期命名并硬链进 run 目录 ──
source ${OPD_ROOT}/scripts/link_log.sh "${OPD_ROOT}/outputs/archive/runs/${EXP_NAME}"
