#!/usr/bin/env python
"""把 DAPO-Math 的 prompt 模板换成 EOPD 的 boxed 模板。

现有 data/opd_dapo_clean.parquet 用的是 "Answer: $Answer" 模板；
EOPD (§C) 对所有题目在末尾统一追加:
    "Please reason step by step, and put your final answer within \\boxed{}."

要跟它对齐参数，模板必须一致 —— 否则学生学到的输出格式不同，
pass@k 与解析率都不可比。打分器 scripts/reward/opd_reward.py 已是 boxed 优先，不用改。

用法: python scripts/data/prepare_dapo_eopd.py
"""
import argparse, os
import pandas as pd

ROOT = "$OPD_ROOT"
EOPD_SUFFIX = "Please reason step by step, and put your final answer within \\boxed{}."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=f"{ROOT}/data/opd_dapo_clean.parquet")
    ap.add_argument("--dst", default=f"{ROOT}/data/opd_dapo_eopd.parquet")
    a = ap.parse_args()

    d = pd.read_parquet(a.src)
    assert "problem" in d.columns, f"缺 problem 列，实际列: {list(d.columns)}"
    before = d.iloc[0]["prompt"][0]["content"]

    d["prompt"] = [[{"role": "user", "content": f"{p}\n\n{EOPD_SUFFIX}"}]
                   for p in d["problem"]]

    os.makedirs(os.path.dirname(a.dst), exist_ok=True)
    d.to_parquet(a.dst, index=False)

    print(f"[data] {len(d)} 条 → {a.dst}")
    print(f"[data] 步数: ceil({len(d)}/128) × 2 epoch = {-(-len(d)//128)*2}")
    print(f"\n── 旧模板 ──\n{before[:220]}...")
    print(f"\n── 新模板 ──\n{d.iloc[0]['prompt'][0]['content'][:220]}...")


if __name__ == "__main__":
    main()
