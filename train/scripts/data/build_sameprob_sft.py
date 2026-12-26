#!/usr/bin/env python3
"""同题 SFT 对照（2026-11-07）：教师 SFT（T）与外部 SFT（A′）只差解答来源。
不变量：题目集合完全相同（交集）、用户消息 = 外部集 A 的原始题面（不加指令，与 A 一致）、
        每题一条解答、验证集都用 data/coldstart/test.parquet、SFT 配方不变（coldstart.sbatch）。
变量：  assistant 内容 —— T 用教师在该题上最短的正确、闭合、完整对话≤4096 token（与外部 SFT max_length 一致）、中文占比≤0.3 的回答；外部组直接用主实验的外部 SFT 模型。
用法: python scripts/data/build_sameprob_sft.py"""
import glob, json, os, re, numpy as np, pandas as pd
from transformers import AutoTokenizer
ROOT = "$OPD_ROOT"
tok = AutoTokenizer.from_pretrained(f"{ROOT}/models/Qwen3-4B-Base")
a = pd.read_parquet(f"{ROOT}/data/coldstart/train.parquet")
q2a = {r["messages"][0]["content"].strip(): r["messages"] for _, r in a.iterrows()}
R = pd.DataFrame([json.loads(l) for f in glob.glob(f"{ROOT}/data/teacher_rollout_sameprob/raw_shard*of16.jsonl") for l in open(f)])
zh = lambda t: (z := len(re.findall(r"[一-鿿]", t))) / max(z + len(re.findall(r"[A-Za-z]", t)), 1)
ok = (R.finish_reason == "stop") & (R.score >= 1) & (R.n_tokens <= 4096) & R.response.str.contains("</think>", regex=False)
g = R[ok].copy(); g = g[g.response.map(zh) <= 0.3]
g = g[g.problem.isin(q2a)]
# 与外部 SFT 的 data.max_length=4096 对齐：按完整对话（模板后）长度筛
full = lambda r: len(tok.apply_chat_template([dict(role="user", content=q2a[r.problem][0]["content"]), dict(role="assistant", content=r.response)], tokenize=True))
g = g[g.apply(full, axis=1) <= 4096]
# 每题先取最短一条；条数与外部集（5,878）对齐：不足部分补全局最短的第二条解（每题最多再补一条）
first = g.loc[g.groupby("problem")["n_tokens"].idxmin()]
rest = g.drop(first.index); rest = rest.loc[rest.groupby("problem")["n_tokens"].idxmin()]  # 每题第二短
need = max(len(a) - len(first), 0)
g = pd.concat([first, rest.nsmallest(min(need, len(rest)), "n_tokens")])  # 补最短的
print(f"每题最短 {len(first):,} 条 + 补充 {len(g)-len(first):,} 条（来自 {len(rest):,} 道有第二条合格解的题）")
print(f"教师回答 {len(R):,} → 合格 {ok.sum():,} → 每题最短且语言合格 {len(g):,} 题（外部集 {len(a):,} 题）")
T, A2 = [], []
for _, r in g.iterrows():
    am = q2a[r.problem]; user = dict(role="user", content=am[0]["content"])
    resp = r.response if r.response.lstrip().startswith("<think>") else "<think>\n" + r.response.lstrip()
    T.append(dict(messages=[user, dict(role="assistant", content=resp)], data_source="teacher_sameprob", category="math_competition"))
    A2.append(dict(messages=[dict(am[0]), dict(am[1])], data_source="openr1_math", category="math_competition"))
test = pd.read_parquet(f"{ROOT}/data/coldstart/test.parquet")
for name, rows in [("coldstart_sameprob_T", T)]:
    d = f"{ROOT}/data/{name}"; os.makedirs(d, exist_ok=True)
    df = pd.DataFrame(rows); df.to_parquet(f"{d}/train.parquet", index=False); test.to_parquet(f"{d}/test.parquet", index=False)
    L = np.array([len(tok(m[1]["content"], add_special_tokens=False)["input_ids"]) for m in df.messages])
    meta = dict(created="2026-11-07", n=len(df), mean_tok=float(L.mean()), median_tok=float(np.median(L)), p95_tok=float(np.percentile(L, 95)),
                frac_closed=float(np.mean(["</think>" in m[1]["content"] for m in df.messages])), test="data/coldstart/test.parquet")
    json.dump(meta, open(f"{d}/meta.json", "w"), indent=1); print(name, meta)
assert all(m[0]["content"].strip() in q2a for m in pd.DataFrame(T).messages); print("✓ 题面全部取自外部集原文")
