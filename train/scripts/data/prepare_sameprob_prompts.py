#!/usr/bin/env python3
"""对照实验（2026-11-06）：在外部冷启动集（data/coldstart/train.parquet，5,878 题）的同一批题上让思考教师生成，
使教师 SFT 与外部 SFT 只差解答来源（及其长度），题目相同。
参考答案 = 外部解答 </think> 之后最后一个 \\boxed{} 的内容。提示词与 DAPO 训练集同格式（末尾加同一句指令）。"""
import pandas as pd, re, json, sys
ROOT = "$OPD_ROOT"
INSTR = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
def last_boxed(s):
    i = s.rfind("\\boxed{")
    if i < 0: return None
    j, d = i + 7, 1
    while j < len(s) and d:
        d += {"{": 1, "}": -1}.get(s[j], 0); j += 1
    return s[i + 7:j - 1].strip() if d == 0 else None
a = pd.read_parquet(f"{ROOT}/data/coldstart/train.parquet")
dapo = pd.read_parquet(f"{ROOT}/data/opd_dapo_eopd.parquet")
assert dapo.iloc[0]["prompt"][0]["content"].endswith(INSTR.strip()), "DAPO 提示词指令与预期不一致"
rows, miss = [], 0
for i, r in a.iterrows():
    q, sol = r["messages"][0]["content"], r["messages"][1]["content"]
    gt = last_boxed(sol.split("</think>")[-1])
    if not gt: miss += 1; continue
    rows.append(dict(data_source="opd_dapo_math", prompt=[dict(role="user", content=q.strip() + INSTR)], ability="math",
                     reward_model=dict(ground_truth=gt, style="rule"), extra_info=dict(index=int(i), split="coldstart_sameprob"),
                     problem=q.strip()))
out = pd.DataFrame(rows)
out.to_parquet(f"{ROOT}/data/coldstart_sameprob/prompts.parquet")
print(f"外部冷启动集 {len(a)} 题 → 有参考答案 {len(out)} 题（缺 \\boxed: {miss}）")
print("示例提示词尾:", repr(out.iloc[0]["prompt"][0]["content"][-80:]), "| 参考答案:", out.iloc[0]["reward_model"]["ground_truth"])
