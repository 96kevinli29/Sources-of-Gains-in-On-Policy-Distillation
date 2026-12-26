#!/usr/bin/env python
"""Cold-start 数据准备 —— 只为教会 <think> 格式，不为教能力。

背景（两条硬教训，都已烧进本脚本的强制检查）:

  1. **verl 会静默剥掉 <think> 块。** verl 的 SFT trainer 逐条调用
     apply_chat_template([single_message])，而 Qwen3 模板在单消息模式下只输出
     </think> 之后的 polished 段。实测 18,425 字符 → 1,740 字符，**信号丢失 91%**。
     后果：推理时 <think> 出现率 0%，AIME 跌到比 base 还低（5–7.5%）。
     修复：用 chat_templates/qwen3_sft_keep_think.jinja（删掉 last_query_index guard）。
     修复后同数据 AIME 2026 从 5% → 25%。
     见 aux_project/docs/verl_SFT_chat_template_think剥离_经验.md

  2. **长度爆炸的起点是 SFT 数据。** 45k 全量 mean 5,976 token → 学生第 1 步就写 7,171 token。
     cold-start 只挑短的，起点压到 ~1,500，给 OPD 的 4096 上限留足余量。

本脚本在写文件前会强制做 round-trip 验证：若 <think> 保留率不达标直接退出。

用法:
    python scripts/data/prepare_coldstart.py                 # 默认上限 2048
    python scripts/data/prepare_coldstart.py --cap 3072
"""
import argparse, os, sys
import numpy as np
import pandas as pd
from transformers import AutoTokenizer

PPO = "$AUX_ROOT"
ROOT = "$OPD_ROOT"
TMPL = f"{PPO}/chat_templates/qwen3_sft_keep_think.jinja"


def render(tok, msgs, tmpl):
    """按 verl 训练时的方式渲染 assistant 消息（单消息调用 + 指定模板）。"""
    return tok.apply_chat_template([msgs[1]], add_generation_prompt=False,
                                   tokenize=False, chat_template=tmpl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=f"{PPO}/my_data/SFT-Math-45k/train.parquet")
    ap.add_argument("--dst-dir", default=f"{ROOT}/data/coldstart")
    ap.add_argument("--cap", type=int, default=2048, help="单条样本 token 上限")
    ap.add_argument("--tokenizer", default=f"{ROOT}/models/Qwen3-4B-Base")
    a = ap.parse_args()

    tmpl = open(TMPL).read()
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    d = pd.read_parquet(a.src)
    print(f"[1] 载入 {len(d)} 条")

    # ── 强制检查 1：<think> 有没有被剥 ────────────────────────────────────
    m0 = list(d.iloc[0]["messages"])
    raw = m0[1]["content"]
    with_fix = render(tok, m0, tmpl)
    no_fix = tok.apply_chat_template([m0[1]], add_generation_prompt=False, tokenize=False)
    print(f"\n[2] chat template round-trip 检查（这是 91% 信号丢失的那个坑）")
    print(f"    原始 content            {len(raw):7d} 字符  <think>×{raw.count('<think>')}")
    print(f"    默认模板（verl 默认行为） {len(no_fix):7d} 字符  <think>×{no_fix.count('<think>')}")
    print(f"    keep_think 模板          {len(with_fix):7d} 字符  <think>×{with_fix.count('<think>')}")
    if with_fix.count("<think>") == 0 or len(with_fix) < 0.8 * len(raw):
        sys.exit("❌ keep_think 模板没有保住 <think> —— 中止。训练下去会白跑。")
    print(f"    ✓ 保留率 {100*len(with_fix)/len(raw):.1f}%")

    # ── 按 cold-start 的渲染结果测长度并筛选 ──────────────────────────────
    print(f"\n[3] 按 keep_think 模板测全量长度（分块，避免登录节点 OOM）…", flush=True)
    CH = 500
    lens = []
    msgs_all = list(d["messages"])
    for i in range(0, len(msgs_all), CH):
        chunk = [render(tok, list(m), tmpl) for m in msgs_all[i:i + CH]]
        lens.extend(len(x) for x in tok(chunk, add_special_tokens=False)["input_ids"])
        del chunk
        if (i // CH) % 10 == 0:
            print(f"    {i + CH:>6}/{len(msgs_all)}", flush=True)
    L = np.array(lens)
    keep = L <= a.cap
    sub = d[keep].reset_index(drop=True)
    print(f"    全量 mean {L.mean():.0f} / median {np.median(L):.0f} / p95 {np.percentile(L,95):.0f}")
    print(f"    ≤{a.cap} 的有 {keep.sum():,} 条 ({100*keep.mean():.1f}%)，子集 mean {L[keep].mean():.0f}")

    # ── 强制检查 2：子集里 <think> 覆盖率 ─────────────────────────────────
    cov = np.mean([("<think>" in m[1]["content"]) for m in sub["messages"][:500]])
    print(f"\n[4] 子集 <think> 覆盖率（前 500 条）: {100*cov:.1f}%")
    if cov < 0.95:
        sys.exit(f"❌ 子集里只有 {100*cov:.0f}% 含 <think> —— cold-start 教不会格式，中止。")

    os.makedirs(a.dst_dir, exist_ok=True)
    sub.to_parquet(f"{a.dst_dir}/train.parquet", index=False)
    val = pd.read_parquet(a.src.replace("train", "test")) if os.path.exists(a.src.replace("train","test")) else sub.head(200)
    val.to_parquet(f"{a.dst_dir}/test.parquet", index=False)

    print(f"\n{'='*64}")
    print(f"  写入 {a.dst_dir}/  —— {len(sub):,} 条，mean {L[keep].mean():.0f} token")
    print(f"  训练量: {len(sub)} × {L[keep].mean():.0f} × 2 epoch ≈ {2*len(sub)*L[keep].mean()/1e6:.1f}M token")
    print(f"  （对比 45k 全量 × 3 epoch = {3*45000*L.mean()/1e6:.0f}M token）")
    print(f"{'='*64}")
    print("\n⚠ 提交 SFT 时务必带 SFT_CHAT_TEMPLATE_FILE，否则 <think> 会被剥。")


if __name__ == "__main__":
    main()
