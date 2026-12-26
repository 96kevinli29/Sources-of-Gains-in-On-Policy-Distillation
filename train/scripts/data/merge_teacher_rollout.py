#!/usr/bin/env python
"""把教师 rollout 分片合并、过滤，做成 cold-start SFT 集。

动机（2026-09-06）：现有 cold-start 用的是外部 45k 数学 SFT 集，student 第 1 步就
写 7,171 token，OPD 训练里长度爆炸。改用**教师自己在 DAPO 训练集上的正确 rollout**
做 SFT——起点分布就是教师分布，理论上 OPD 不需要再把长度推上去。

过滤条件（user 定义"7K 左右以下合格"）:
  finish_reason == "stop"   → 没被 cap 截断，思维链完整
  score == 1                → 答案正确
  n_tokens <= --max-tok     → 落在训练 cap(7,168) 之内

三个硬闸门，全部照着本项目踩过的坑设:
  1. <think> 开标签 —— vLLM 的 c.text 是否含开标签取决于 chat template 版本。
     漏了开标签，SFT 出来的模型不会开思维，AIME 直接掉到 base 以下。
  2. keep_think 模板 round-trip —— verl 默认模板会静默剥掉 <think>，实测丢 91% 信号。
  3. 长度分布 —— 若 mean 逼近训练 cap，说明过滤没起作用，OPD 一样会爆。

用法:
    python scripts/data/merge_teacher_rollout.py --max-tok 7000
    python scripts/data/merge_teacher_rollout.py --pick all   # 保留每题全部正确样本
"""
import argparse, glob, json, os, sys
import numpy as np
import pandas as pd
from transformers import AutoTokenizer

ROOT = "$OPD_ROOT"
PPO = "$AUX_ROOT"
TMPL = f"{PPO}/chat_templates/qwen3_sft_keep_think.jinja"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=f"{ROOT}/data/teacher_rollout")
    ap.add_argument("--dst", default=f"{ROOT}/data/coldstart_teacher")
    ap.add_argument("--max-tok", type=int, default=7000, help="单条 response token 上限")
    ap.add_argument("--pick", choices=["shortest", "all"], default="shortest",
                    help="每题保留最短的一条正确样本(默认)，还是全部正确样本")
    ap.add_argument("--max-zh", type=float, default=0.30,
                    help="思维链中文字符占比上限。基线 cold-start 集是 99.5%% 英文，\n"
                         "教师(Qwen3-8B)有 15.9%% 样本以中文思考 —— 不过滤会把语言\n"
                         "变量混进这个本来只测长度的实验。设 1.0 关闭过滤。")
    ap.add_argument("--tokenizer", default=f"{ROOT}/models/Qwen3-4B-Base")
    a = ap.parse_args()

    # ── 1. 合并分片 ──────────────────────────────────────────────────────
    files = sorted(glob.glob(f"{a.src}/raw_shard*of*.jsonl")) or sorted(glob.glob(f"{a.src}/raw.jsonl"))
    if not files:
        sys.exit(f"❌ {a.src} 下没有分片文件")
    recs = []
    for fp in files:
        with open(fp) as f:
            n = 0
            for line in f:
                recs.append(json.loads(line)); n += 1
        print(f"    {os.path.basename(fp):28s} {n:6,} 条")
    df = pd.DataFrame(recs)
    nprob = df["problem_id"].nunique()
    print(f"[1] 合并 {len(files)} 分片 → {len(df):,} 条样本 / {nprob:,} 题 "
          f"(n={len(df)/max(nprob,1):.1f}/题)")

    # ── 2. 过滤 ─────────────────────────────────────────────────────────
    ok_stop = df["finish_reason"] == "stop"
    ok_cor = df["score"] >= 1.0
    ok_len = df["n_tokens"] <= a.max_tok
    print(f"\n[2] 过滤（累进）")
    print(f"    finish_reason=stop      {ok_stop.sum():6,} ({100*ok_stop.mean():5.1f}%)  截断 {(~ok_stop).sum():,}")
    print(f"    ∩ score=1               {(ok_stop&ok_cor).sum():6,} ({100*(ok_stop&ok_cor).mean():5.1f}%)")
    print(f"    ∩ n_tokens<={a.max_tok:<6}      {(ok_stop&ok_cor&ok_len).sum():6,} ({100*(ok_stop&ok_cor&ok_len).mean():5.1f}%)")
    g = df[ok_stop & ok_cor & ok_len].copy()
    if len(g) == 0:
        sys.exit("❌ 过滤后为空")

    # ── 3. 每题选样 ──────────────────────────────────────────────────────
    if a.pick == "shortest":
        g = g.loc[g.groupby("problem_id")["n_tokens"].idxmin()].reset_index(drop=True)
    else:
        g = g.reset_index(drop=True)
    # ── 语言过滤 ──────────────────────────────────────────────────────
    if a.max_zh < 1.0:
        import re as _re
        def _zh(t):
            z = len(_re.findall(r"[\u4e00-\u9fff]", t)); al = len(_re.findall(r"[A-Za-z]", t))
            return z / max(z + al, 1)
        zf = g["response"].map(_zh)
        n_before = len(g)
        g = g[zf <= a.max_zh].reset_index(drop=True)
        print(f"    语言过滤 中文占比<={a.max_zh}: {n_before:,} → {len(g):,} "
              f"(剔除 {n_before-len(g):,}，{100*(n_before-len(g))/max(n_before,1):.1f}%)")
        if len(g) == 0:
            sys.exit("❌ 语言过滤后为空")
    solved = g["problem_id"].nunique()
    print(f"\n[3] 选样 pick={a.pick} → {len(g):,} 条 / {solved:,} 题"
          f"（教师解出率 {100*solved/nprob:.1f}%）")

    # ── 闸门 1：<think> 开标签 ───────────────────────────────────────────
    has_open = g["response"].str.lstrip().str.startswith("<think>")
    has_close = g["response"].str.contains("</think>", regex=False)
    print(f"\n[4] 闸门 1 —— <think> 标签")
    print(f"    含开标签 <think>   {100*has_open.mean():5.1f}%")
    print(f"    含闭标签 </think>  {100*has_close.mean():5.1f}%")
    if has_close.mean() < 0.99:
        sys.exit("❌ 闭标签覆盖率 <99% —— finish_reason=stop 却没闭合，数据有问题，中止。")
    if has_open.mean() < 0.99:
        # Qwen3 模板在 enable_thinking=True 下由模型自己生成 <think>；某些版本模板
        # 会把开标签预置在 prompt 尾部，导致 c.text 里没有。补回来，不然 SFT 教不会开思维。
        print("    ⚠ 开标签缺失 —— 由模板预置在 prompt 尾部，补回 response 开头")
        g["response"] = g["response"].apply(
            lambda s: s if s.lstrip().startswith("<think>") else "<think>\n" + s.lstrip())
        assert g["response"].str.lstrip().str.startswith("<think>").all()
        print("    ✓ 已补齐 100%")

    # ── 4. 构造 messages ────────────────────────────────────────────────
    msgs = [[dict(m) for m in pm] + [{"role": "assistant", "content": r}]
            for pm, r in zip(g["prompt_msgs"], g["response"])]
    for m in msgs[:50]:
        assert m[-1]["role"] == "assistant" and len(m) == 2, f"messages 结构异常: {[x['role'] for x in m]}"
    out = pd.DataFrame({"messages": msgs, "problem_id": g["problem_id"].values,
                        "n_tokens": g["n_tokens"].values})

    # ── 闸门 2：keep_think 模板 round-trip ───────────────────────────────
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    tmpl = open(TMPL).read()
    print(f"\n[5] 闸门 2 —— chat template round-trip（91% 信号丢失的那个坑）")
    raw = msgs[0][1]["content"]
    fix = tok.apply_chat_template([msgs[0][1]], add_generation_prompt=False, tokenize=False, chat_template=tmpl)
    nofix = tok.apply_chat_template([msgs[0][1]], add_generation_prompt=False, tokenize=False)
    print(f"    原始 content     {len(raw):7,} 字符  <think>×{raw.count('<think>')}")
    print(f"    verl 默认模板    {len(nofix):7,} 字符  <think>×{nofix.count('<think>')}")
    print(f"    keep_think 模板  {len(fix):7,} 字符  <think>×{fix.count('<think>')}")
    if fix.count("<think>") == 0 or len(fix) < 0.8 * len(raw):
        sys.exit("❌ keep_think 模板没保住 <think> —— 训练下去会白跑，中止。")
    print(f"    ✓ 保留率 {100*len(fix)/len(raw):.1f}%")

    # ── 闸门 3：长度分布 ─────────────────────────────────────────────────
    L = g["n_tokens"].values
    print(f"\n[6] 闸门 3 —— 长度分布（response token）")
    print(f"    mean {L.mean():5.0f} / median {np.median(L):5.0f} / p95 {np.percentile(L,95):5.0f} / max {L.max():5.0f}")
    MAX_RESP = int(os.environ.get("MAX_RESP", 7168))
    print(f"    对比训练 cap {MAX_RESP}，mean/cap = {L.mean()/MAX_RESP:.2f}")
    if L.mean() > 0.75 * MAX_RESP:
        sys.exit(f"❌ mean {L.mean():.0f} 已达训练 cap 的 {100*L.mean()/MAX_RESP:.0f}% —— "
                 f"起点就贴着上限，OPD 照样爆。调小 --max-tok。")
    print(f"    ✓ 起点留有 {100*(1-L.mean()/MAX_RESP):.0f}% 余量")
    print(f"    参照：旧 cold-start 集 mean≈1,500，学生第 1 步写 7,171 token")

    # ── 5. 写盘 ─────────────────────────────────────────────────────────
    os.makedirs(a.dst, exist_ok=True)
    out.to_parquet(f"{a.dst}/train.parquet", index=False)
    out.head(200).to_parquet(f"{a.dst}/test.parquet", index=False)
    meta = dict(created="2026-09-06", src=a.src, shards=len(files), max_tok=a.max_tok,
                pick=a.pick, max_zh=a.max_zh, n_raw=len(df), n_problems=int(nprob), n_solved=int(solved),
                n_out=len(out), mean_tok=float(L.mean()), p95_tok=float(np.percentile(L, 95)),
                teacher="Qwen3-8B", sampling="temp=0.6 top_p=0.95 top_k=20",
                note="教师在 DAPO 训练集上的正确 rollout，用于替换外部 45k SFT 集，"
                     "目的是把 SFT 起点压回教师分布内，测试 OPD 长度爆炸是否消失")
    json.dump(meta, open(f"{a.dst}/meta.json", "w"), indent=2, ensure_ascii=False)

    print(f"\n{'='*66}")
    print(f"  写入 {a.dst}/  —— {len(out):,} 条，mean {L.mean():.0f} token")
    print(f"  训练量 ≈ {2*len(out)*L.mean()/1e6:.1f}M token (2 epoch)")
    print(f"{'='*66}")
    print("\n⚠ 提交 SFT 必须带 SFT_CHAT_TEMPLATE_FILE，否则 <think> 被剥。")


if __name__ == "__main__":
    main()
