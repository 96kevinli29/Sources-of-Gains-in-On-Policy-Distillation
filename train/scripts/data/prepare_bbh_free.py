#!/usr/bin/env python3
"""BBH 自由作答子集（2026-11-07，回应"只在数学一个领域评测"）。
取 Big-Bench Hard 中答案为自由文本、且与数学无关的三个子任务，各 250 题：
  dyck_languages（补全括号）、word_sorting（单词按字母排序）、object_counting（数物品）。
排除：是/否、真/假类（猜测下限 50%）、选择题类（同 GPQA 的理由）、multistep_arithmetic（数学）。
零样本，提示词与数学评测同一句指令（\\boxed{}）。判分：opd_reward.compute_score 的 bbh 分支（归一后精确匹配）。"""
import json, pandas as pd
ROOT = "$OPD_ROOT"
INSTR = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
rows = []
for t in ["dyck_languages", "word_sorting", "object_counting"]:
    for i, e in enumerate(json.load(open(f"{ROOT}/data/eval/bbh_raw/{t}.json"))["examples"]):
        rows.append(dict(prompt=[dict(role="user", content=e["input"].strip() + INSTR)], data_source=f"bbh_{t}",
                         reward_model=dict(ground_truth=e["target"].strip(), style="rule"), task=t, idx=i))
import os; os.makedirs(f"{ROOT}/data/eval/bbh_free", exist_ok=True)
pd.DataFrame(rows).sample(frac=1, random_state=0).reset_index(drop=True).to_parquet(f"{ROOT}/data/eval/bbh_free/test.parquet")  # 打乱，使 --limit 冒烟覆盖三个子任务
print(pd.DataFrame(rows).task.value_counts().to_dict())
