#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# Production: 3 个学生尺寸 × 2 个种子 = 6 个 OPD run
#
#   用法:  bash scripts/train/launch_production.sh          # dry-run，只打印
#          bash scripts/train/launch_production.sh --submit # 真正提交
#
# ⚠ 默认 dry-run。6 个作业各占 3 节点约 17 小时，不该被误触发。
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail
export OPD_ROOT=${OPD_ROOT:-$OPD_ROOT}
cd "$OPD_ROOT"

SUBMIT=0
[[ "${1:-}" == "--submit" ]] && SUBMIT=1

ARMS=(A1_4b A2_1p7b A3_0p6b)
SEEDS=(1 2)
# ⚠ 用 default 不用 long：qos=long 的 MaxJobsPU=1（每用户同时只能跑 1 个），
#   6 个作业会串行 90 小时；default 无并发限制、墙钟上限 2 天，足够 15h 的训练。
#   2026-09-06 踩过：选 long 只看了 MaxWall，没查 MaxJobsPU。
#   查法：sacctmgr show qos where name=<qos> format=Name,MaxJobsPU,MaxWall
QOS=default
WALL=24:00:00

echo "═══ Production 配置（全部来自 configs/，此脚本不硬编码超参）═══"
set -a; source configs/common.env; set +a
printf "  %-26s %s\n" \
  "训练 cap"           "${MAX_RESP}" \
  "val cap / VAL_N"    "${VAL_MAXTOK} / n=${VAL_N}  (TEST_FREQ=${TEST_FREQ})" \
  "loss_agg_mode"      "${LOSS_AGG_MODE}" \
  "loss_scale_factor"  "${LOSS_SCALE_FACTOR}" \
  "loss_max_clamp"     "${LOSS_MAX_CLAMP}" \
  "lr / warmup"        "${LR} / ${LR_WARMUP_STEPS} 步" \
  "TBS / MINI"         "${TBS} / ${MINI}" \
  "ROLLOUT_MEM"        "${ROLLOUT_MEM}" \
  "TEACHER_MEM"        "${TEACHER_MEM}" \
  "PER_GPU_TOK_MULT"   "${PER_GPU_TOK_MULT}" \
  "MAX_STEPS / EPOCHS" "${MAX_STEPS} / ${EPOCHS}" \
  "SAVE_FREQ / KEEP"   "${SAVE_FREQ} / ${KEEP_CKPT}" \
  "qos / 墙钟"          "${QOS} / ${WALL}"
echo

# ── 显存闸门：每个 arm 都算一遍，任一不过就不提交 ──
echo "═══ 显存预算闸门 ═══"
for arm in "${ARMS[@]}"; do
  ( set -a; source configs/common.env; source "configs/${arm}.env"; set +a
    MAX_NUM_TOK=$((MAX_PROMPT+MAX_RESP+1)) PER_GPU_TOK=$((MAX_PROMPT+MAX_RESP+1)) \
      python3 scripts/gates/memcalc.py --student "$STUDENT_MODEL" --quiet ) \
    && echo "  $arm ✓" || { echo "  $arm ✗ 预算不通过，中止"; exit 1; }
done
echo

echo "═══ 待提交作业 ═══"
for arm in "${ARMS[@]}"; do
  for sd in "${SEEDS[@]}"; do
    NAME="A_${arm}_s${sd}"
    printf "  %-18s arm=%-10s seed=%s  3节点 × %s\n" "$NAME" "$arm" "$sd" "$WALL"
    if [[ $SUBMIT -eq 1 ]]; then
      # ⚠ 重名保护：已存在同名 rollout/ckpt 目录时拒绝，避免覆盖已有结果
      for d in "outputs/archive/runs/$NAME" "ckpts/$NAME"; do
        [[ -e "$d" ]] && { echo "    ✗ $d 已存在，跳过（要重跑请先改名或删除）"; continue 2; }
      done
      SEED=$sd EXP_NAME=$NAME \
        sbatch --job-name="opd_${arm}_s${sd}" --qos=$QOS --time=$WALL \
               scripts/train/opd.sbatch "$arm"
    fi
  done
done

if [[ $SUBMIT -eq 0 ]]; then
  echo
  echo "  ↑ dry-run，未提交。确认无误后加 --submit。"
fi
