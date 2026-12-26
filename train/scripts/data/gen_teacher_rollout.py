#!/usr/bin/env python3
"""教师(Qwen3-8B)在 DAPO 训练集上生成 rollout，供冷启动 SFT 使用。

为什么: 现有冷启动用 openr1_math，assistant 均长仅 1,520 token（且被 2048 截断），
而教师实际写 6,120–7,918 token。学生因此**从没见过长推理如何收尾** ——
OPD 把它拉到 5,000+ token 后，它比教师短却截断更多（49% vs 21%）。
用教师自己的 rollout 冷启动 = 直接示范终止行为。

生成 cap = 8192，与 OPD 训练 cap 一致（2026-09-05 定）。
⚠ 已知偏差：probe 实测教师在 8192 下自己有 81% 截断（那是 temp=1.0 探索采样；
本脚本用 temp=0.6 会低一些，但仍显著）。筛掉截断样本 = 筛掉教师需要长推理的难题，
所以 SFT 数据会偏向易题。学生学到的是"在预算内解题"，这正是目标；
但它见不到最难那部分的示范。此偏差由预算约束本身导致，无法消除，写作时需说明。
"""
import argparse, json, os, sys
import pandas as pd
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

ROOT = "$OPD_ROOT"
sys.path.insert(0, f"{ROOT}/scripts/reward")
from opd_reward import compute_score

def _score(ds, resp, gt):
    """compute_score 现返回 dict（含 closed_think 等分量），此处只要标量分数。"""
    r = compute_score(ds, resp, gt)
    return float(r["score"] if isinstance(r, dict) else r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default=f"{ROOT}/models/Qwen3-8B")
    ap.add_argument("--src",     default=f"{ROOT}/data/opd_dapo_eopd.parquet")
    ap.add_argument("--out",     default=f"{ROOT}/data/teacher_rollout")
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=12288,
                    help="生成上限。⚠ 与筛选线是两回事：先让教师写完，再按 <7k 筛。\n                         8192 生成时教师自己 67%% 写不完，筛完只剩最易的 20%% 题。")
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 题")
    ap.add_argument("--sample", type=int, default=0, help="从全量随机抽 N 题（比 --limit 无偏）")
    ap.add_argument("--shard", type=int, default=0, help="本作业处理第几片（0 起）")
    ap.add_argument("--nshards", type=int, default=1, help="总片数。多节点并行用。")
    ap.add_argument("--no-thinking", action="store_true",
                    help="教师用非思考模板（2026-09-14 加：E 层学生学的是非思考分布，逐题分析需同模式教师）")
    a = ap.parse_args()

    d = pd.read_parquet(a.src)
    if a.sample:
        d = d.sample(n=min(a.sample, len(d)), random_state=0).reset_index(drop=True)
    elif a.limit:
        d = d.head(a.limit)
    # ⚠ 先抽样再切片：固定 random_state=0，各分片作业看到同一个抽样结果，
    #   再按 shard 取互不重叠的子集，合起来正好是全集。顺序颠倒会导致重叠或漏题。
    # ── 防覆盖：输出文件已存在就退出（在加载模型之前）──
    _fp = f"{a.out}/raw_shard{a.shard}of{a.nshards}.jsonl" if a.nshards > 1 else f"{a.out}/raw.jsonl"
    if os.path.exists(_fp):
        sys.exit(f"[gen] FATAL: {_fp} 已存在，拒绝覆盖。换 --out 目录。")
    if a.nshards > 1:
        d = d.iloc[a.shard::a.nshards].reset_index(drop=True)
        print(f"[gen] 分片 {a.shard+1}/{a.nshards}，本片 {len(d)} 题")
    tok = AutoTokenizer.from_pretrained(a.teacher)
    prompts, gts = [], []
    for _, r in d.iterrows():
        msgs = [dict(m) for m in r["prompt"]]
        prompts.append(tok.apply_chat_template(msgs, tokenize=False,
                                               add_generation_prompt=True, enable_thinking=not a.no_thinking))
        gts.append(str(r["reward_model"]["ground_truth"]))

    print(f"[gen] {len(prompts):,} 题 × n={a.n}，cap={a.max_tokens}，教师={os.path.basename(a.teacher)}，"
          f"enable_thinking={not a.no_thinking}", flush=True)
    print(f"[gen] 模板尾: {prompts[0][-40:]!r}", flush=True)
    llm = LLM(model=a.teacher, tensor_parallel_size=a.tp, gpu_memory_utilization=0.90,
              max_model_len=a.max_tokens + 2048, trust_remote_code=True)
    # 冷启动要高质量样本，用官方推荐采样而非 OPD 的 temp=1.0 探索采样
    sp = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=a.max_tokens, n=a.n)
    outs = llm.generate(prompts, sp)

    os.makedirs(a.out, exist_ok=True)
    # ⚠ 文件名必须带分片号 —— 多作业写同名文件会互相覆盖（2026-09-05 在评测上踩过）
    fp = f"{a.out}/raw_shard{a.shard}of{a.nshards}.jsonl" if a.nshards > 1 else f"{a.out}/raw.jsonl"
    kept = 0
    with open(fp, "w") as f:
        for i, o in enumerate(outs):
            for c in o.outputs:
                rec = dict(problem_id=f"s{a.shard}_{i}", shard=a.shard, problem=d.iloc[i]["problem"],
                           prompt_msgs=[dict(m) for m in d.iloc[i]["prompt"]],
                           response=c.text, n_tokens=len(c.token_ids),
                           finish_reason=c.finish_reason, ground_truth=gts[i],
                           enable_thinking=not a.no_thinking,
                           score=_score("opd_dapo_math", c.text, gts[i]))
                f.write(json.dumps(rec, ensure_ascii=False) + "\n"); kept += 1
    print(f"[gen] 写入 {kept:,} 条 → {fp}")

if __name__ == "__main__":
    main()
