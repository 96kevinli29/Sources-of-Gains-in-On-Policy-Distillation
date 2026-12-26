#!/bin/bash
# 评测 OPD 训练后的模型（检查点自带 HF 格式，无需 merge）
#
#   用法:  bash scripts/eval/eval_trained.sh A_A1_4b_s1            # dry-run
#          bash scripts/eval/eval_trained.sh A_A1_4b_s1 --submit
set -euo pipefail
O=$OPD_ROOT; cd "$O"
EXP=${1:?用法: eval_trained.sh <EXP_NAME> [--submit]}
SUBMIT=0; [[ "${2:-}" == "--submit" ]] && SUBMIT=1

CK=$(cat "ckpts/$EXP/latest_checkpointed_iteration.txt" 2>/dev/null || echo "")
[[ -n "$CK" ]] || { echo "FATAL: 找不到 ckpts/$EXP/latest_checkpointed_iteration.txt"; exit 1; }
HF="ckpts/$EXP/global_step_${CK}/actor/huggingface"
[[ -f "$HF/config.json" ]] || { echo "FATAL: $HF 缺 config.json"; exit 1; }
[[ -f "$HF/generation_config.json" ]] || { echo "FATAL: 缺 generation_config.json（eos 会不对）"; exit 1; }

# eos 校验 —— 训练后若丢了 [151645,151643] 模型会停不下来，评测结果作废
EOS=$(python3 -c "import json;print(json.load(open('$HF/generation_config.json')).get('eos_token_id'))")
echo "[eval] $EXP  step=$CK  eos=$EOS"
[[ "$EOS" == "[151645, 151643]" ]] || { echo "FATAL: eos 异常（应为 [151645, 151643]）—— 见 WORKLOG eos 修复"; exit 1; }

echo "[eval] 模型: $HF"
echo "[eval] 5 个 benchmark @12288，与基线同参数（temp=0.6 top_p=0.95 top_k=20）"
if [[ $SUBMIT -eq 1 ]]; then
  sbatch --job-name="ev_${EXP}" --time=16:00:00 scripts/eval/generate.sbatch "$HF"
else
  echo "  ↑ dry-run，未提交。确认后加 --submit"
fi
