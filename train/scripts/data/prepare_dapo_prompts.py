#!/usr/bin/env python
"""
OPD prompt 准备: DAPO-Math-17k -> verl RL parquet (prompt-only)

DAPO 数据本身已是【与 eval 完全一致的 "Answer:" 模板】+【100% 干净整数 ground_truth】,
所以只需:
  - 去重: 源文件 1.79M 行 = 17398 唯一题 × ~102 (RL 训练复制格式) -> 取唯一
  - 驱虫: 图形依赖(文本模型做不了) / 过短碎片 / 坏答案(非整数)
Recipe 论文(arXiv 2604.13016)用的就是 DAPO-Math-17k 做 OPD, 是 literature-standard。
不去污染、不按难度过滤、不 subsample(与 opd_prompts_90k 一致原则)。

用法: <venv>/bin/python scripts/prepare_dapo_prompts.py
"""
import pandas as pd
import re, os, hashlib, json

SRC = "$AUX_ROOT2/my_data/DAPO-Math-17k/data/dapo-math-17k.parquet"
OUT_DIR = "$OPD_ROOT/data"
OUT = os.path.join(OUT_DIR, "opd_dapo_17k.parquet")

FIG = re.compile(r"\[asy|shown in the figure|in the diagram|the figure below|"
                 r"\\includegraphics|<image>|asymptote|\\begin\{tikzpicture\}", re.I)
INT_RE = re.compile(r"-?\d+$")


def get_user_content(prompt):
    try:
        for m in [dict(x) for x in list(prompt)]:
            if m.get("role") == "user":
                return m.get("content", "")
    except Exception:
        return ""
    return ""


def main():
    df = pd.read_parquet(SRC)
    print(f"源 {len(df)} 行 (含重复), 抽取 user content + 去重中...")

    # 抽 user content + ground_truth (向量化 apply)
    df = df.copy()
    df["_uc"] = df["prompt"].apply(get_user_content)
    df["_gt"] = df["reward_model"].apply(
        lambda r: str(dict(r).get("ground_truth", "")).strip() if hasattr(r, "keys") else "")
    # 先去重(按题面), 再驱虫
    df = df.drop_duplicates("_uc").reset_index(drop=True)
    print(f"去重后唯一题: {len(df)}")

    rows = []
    d_fig = d_short = d_badgt = 0
    for idx, r in df.iterrows():
        q = r["_uc"].strip()
        gt = r["_gt"]
        if len(q) < 40:
            d_short += 1; continue
        if FIG.search(q):
            d_fig += 1; continue
        if not gt or not INT_RE.match(gt):
            d_badgt += 1; continue
        rows.append({
            "data_source": "opd_dapo_math",
            "prompt": [{"role": "user", "content": q}],   # DAPO 已含完整 Answer: 模板
            "ability": "math",
            "reward_model": {"style": "rule", "ground_truth": gt},
            "extra_info": {"split": "train", "index": int(idx)},
        })

    os.makedirs(OUT_DIR, exist_ok=True)
    out = pd.DataFrame(rows)
    out.to_parquet(OUT)

    print(f"\n唯一 {len(df)} -> 洗后保留 {len(out)}")
    print(f"驱虫丢弃: 图形依赖 {d_fig} | 过短 {d_short} | 坏答案 {d_badgt}")
    print(f"输出: {OUT}")
    print("\n--- 样例 prompt[0].content (尾250字) ---")
    print(out.iloc[0]["prompt"][0]["content"][-250:])
    print("--- ground_truth:", out.iloc[0]["reward_model"]["ground_truth"])
    # 答案长度统计(健全性)
    gtl = out["reward_model"].apply(lambda r: len(str(r["ground_truth"])))
    print(f"--- 答案位数: 1位{(gtl==1).sum()} 2位{(gtl==2).sum()} 3位{(gtl==3).sum()} 更多{(gtl>3).sum()}")
    with open(os.path.join(OUT_DIR, "opd_dapo_example.json"), "w") as f:
        json.dump({"prompt": list(out.iloc[0]["prompt"]),
                   "reward_model": dict(out.iloc[0]["reward_model"])},
                  f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
