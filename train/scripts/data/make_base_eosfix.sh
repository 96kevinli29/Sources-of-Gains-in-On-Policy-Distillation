#!/bin/bash
# ⚠ 已弃用（2026-09-10）。保留仅作记录。
#
# 原意：把 Base 的 eos 从 151643 改成 [151645,151643]，让它能在 <|im_end|> 停下。
# 探针否掉了这个假设：Base + 非思考 + eos修正 在 gsm8k 上截断率 0.998 / 1.000，
# 平均 token 8176 / 8192（顶满 cap）。改 eos 对**SFT 过的模型**有效（它学会了吐
# <|im_end|> 只是不在 eos 列表里），对裸 Base 无效——它压根没学过这个 token。
# 现改为与官方对齐：直接用 models/Qwen3-*-Base，eos=151643。
exit 1

# #!/bin/bash
# # 造 Base 模型的 eos 修正 wrapper：权重软链、只复制并改三个 JSON。
# #
# # 为什么需要：Base 的 eos 是 151643 (<|endoftext|>)，而 chat template 每轮以
# # <|im_end|> (151645) 结尾。Base 从没被训练过吐 <|im_end|>，于是永远不停。
# # 这是相对 EOPD 原始设置的**唯一一处刻意偏离**，必须写进论文。
# #
# # 为什么用 wrapper 不改原模型：models/Qwen3-4B-Base 是指向 aux_project 的软链接，
# # 不能修改别的项目的资产；而且原模型要保持可用于其他实验。
# set -euo pipefail
# O=$OPD_ROOT
# for SZ in 0.6B 1.7B 4B; do
#   SRC=$(readlink -f "$O/models/Qwen3-${SZ}-Base")
#   W="$O/.model_wrappers/Qwen3-${SZ}-Base_eosfix"
#   rm -rf "$W"; mkdir -p "$W"
#   for f in "$SRC"/*; do ln -sf "$f" "$W/$(basename "$f")"; done
#   for j in generation_config.json config.json tokenizer_config.json; do rm -f "$W/$j"; done
#   python3 - "$SRC" "$W" <<'PY'
# import json, sys
# src, w = sys.argv[1], sys.argv[2]
# IM_END, EOT = 151645, 151643
# g = json.load(open(f"{src}/generation_config.json"))
# g["eos_token_id"] = [IM_END, EOT]; g["pad_token_id"] = EOT
# json.dump(g, open(f"{w}/generation_config.json","w"), indent=2)
# c = json.load(open(f"{src}/config.json"))
# c["eos_token_id"] = IM_END; c["pad_token_id"] = EOT
# json.dump(c, open(f"{w}/config.json","w"), indent=2)
# t = json.load(open(f"{src}/tokenizer_config.json"))
# t["eos_token"] = "<|im_end|>"; t["pad_token"] = "<|endoftext|>"
# json.dump(t, open(f"{w}/tokenizer_config.json","w"), indent=2)
# PY
#   echo "  ✓ $W  ($(du -sh --dereference=no "$W" 2>/dev/null | cut -f1) 元数据，权重软链)"
# done