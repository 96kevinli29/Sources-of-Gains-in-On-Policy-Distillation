#!/usr/bin/env python
"""把所有评测集的 prompt 模板换成 EOPD 的 boxed 模板。

为什么必须做：现有评测集用的是 "Answer: $Answer" 模板，而训练数据（含 cold-start 与 OPD）
用的是 EOPD 的 \\boxed{} 模板。模板不一致时，pass@K 测的是"模型能不能遵守没训过的格式"，
不是推理能力。in-training validation 同理，不改的话 val 曲线没有参考价值。

EOPD §C: "For all problems, the same prompt template was appended at the end:
          'Please reason step by step, and put your final answer within \\boxed{}.'"

用法: python scripts/data/prepare_eval_eopd.py
"""
import argparse, os, re, sys
import pandas as pd

PPO = "$AUX_ROOT"
ROOT = "$OPD_ROOT"
SUFFIX = "Please reason step by step, and put your final answer within \\boxed{}."
BENCH = ["aime_2024", "aime_2025", "aime_2026", "amc23", "MATH-lighteval"]

# 旧模板的固定前后缀，用来剥出纯题干
_PRE = re.compile(r"^Solve the following math problem step by step\..*?\n\n", re.S)
_POST = re.compile(r"\n\nRemember to put your answer on its own line after \"Answer:\"\.\s*$")


def strip_template(c: str) -> str:
    c = _PRE.sub("", c)
    c = _POST.sub("", c)
    return c.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{ROOT}/data/eval")
    a = ap.parse_args()

    print(f"{'benchmark':18s} {'题数':>6s}  剥离前缀  剥离后缀  状态")
    for b in BENCH:
        src = f"{PPO}/my_data/{b}/test.parquet"
        if not os.path.exists(src):
            print(f"{b:18s} {'—':>6s}  缺文件，跳过"); continue
        d = pd.read_parquet(src)
        raw = [p[0]["content"] if not isinstance(p, str) else p for p in d["prompt"]]
        stripped = [strip_template(c) for c in raw]
        n_pre = sum(1 for a_, b_ in zip(raw, stripped) if len(a_) - len(b_) > 100)
        n_post = sum(1 for c in raw if "Remember to put your answer" in c)

        # 强制检查：剥完不能还剩旧模板痕迹，也不能把题干整个剥没
        #   注意长度阈值只挡"剥空"，不要设高 —— MATH 里确实有 16 字符的题
        #   （"Expand $(x+5)^2$"），设成 20 会误报。
        resid = [s for s in stripped if "Remember to put your answer" in s
                 or s.startswith("Solve the following math problem")]
        empty = [s for s in stripped if len(s) < 5]
        if resid or empty:
            sys.exit(f"❌ {b}: 残留模板 {len(resid)} 条 / 剥空 {len(empty)} 条，中止")

        d["prompt"] = [[{"role": "user", "content": f"{s}\n\n{SUFFIX}"}] for s in stripped]
        od = f"{a.out}/{b}"
        os.makedirs(od, exist_ok=True)
        d.to_parquet(f"{od}/test.parquet", index=False)
        print(f"{b:18s} {len(d):6d}  {n_pre:8d}  {n_post:8d}  ✓")

    print(f"\n写入 {a.out}/")
    ex = pd.read_parquet(f"{a.out}/aime_2025/test.parquet").iloc[0]["prompt"][0]["content"]
    print(f"\n── 样例（aime_2025）──\n{ex[:200]}...\n...{ex[-90:]}")


if __name__ == "__main__":
    main()
