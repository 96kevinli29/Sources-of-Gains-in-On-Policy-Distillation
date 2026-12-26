#!/usr/bin/env python
"""pass@K 评测生成 —— 逐 benchmark 出 JSONL，混合在分析时做。

输出 schema 对齐 aux_project 的评测流水线，下游分析可复用：
    dataset, problem_id, sample_idx, score, new_tokens, finish_reason,
    ground_truth, pred, response

**先分开测再混合**：pass@K 是逐题算再平均，所以 pooled 只是把记录拼起来，
不用重跑。前提是被 pool 的各集 n 一致（K ≤ min n）。

用法:
    python scripts/eval/generate.py --model models/Qwen3-4B-ColdStart --bench aime_2026 --n 128
"""
import argparse, json, os, sys, time
import numpy as np
import pandas as pd

ROOT = "$OPD_ROOT"
sys.path.insert(0, f"{ROOT}/scripts/reward")
from opd_reward import compute_score, extract_answer, extract_boxed_balanced, apply_completion_rule


def _ground_truth(rm):
    """把各评测集不一致的 reward_model 归一成答案字符串。

    ⚠ 2026-09-04 踩过: 只有 aime/amc 是 {'ground_truth': ...} 字典，
      math500 / gsm8k200 存的是**完整解题过程文本**、gpqa 存的是裸字母。
      旧代码 r["ground_truth"] 对字符串会 TypeError 直接崩（0.6B 评测因此 FAILED）；
      就算不崩，拿解题过程当答案也会打出全 0 分。
    """
    if isinstance(rm, dict):
        return str(rm["ground_truth"])
    if isinstance(rm, (list, tuple)) and rm and isinstance(rm[0], dict):
        return str(rm[0]["ground_truth"])
    s = str(rm)
    if "####" in s:                       # gsm8k: 答案在 #### 之后
        return s.rsplit("####", 1)[1].strip()
    b = extract_boxed_balanced(s)         # MATH: 答案在最后一个 \boxed{}
    if b is not None:
        return b.strip()
    return s.strip()                      # gpqa: 本来就是裸答案 ('D')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--n", type=int, required=True, help="每题采样条数；K 上限取 n/2")
    # 评测 12,288 / 训练 8,192（2026-09-04 定稿）
    #   先例: Rethinking-OPD 的生成也恰是 12,288（其 validation 用 31,744）
    #   为什么评测要比训练大: 8192 下 teacher(Qwen3-8B 官方) 截断 81%，
    #     pass@64=0.375 反而**低于**自己的 4B 学生 0.416 —— 明显失真，
    #     会让 GapRecovery 的分母 (Teacher−Pre) 变负、指标失效。
    #   学生不受影响: 正常停止 p95 = 0.6B 4927 / 1.7B 5602 / 4B 7102
    ap.add_argument("--max-tokens", type=int, default=12288)
    # Qwen3 官方 README 对 thinking 模式的推荐值。
    #   thinking     : temp 0.6, top_p 0.95, top_k 20, min_p 0
    #   non-thinking : temp 0.7, top_p 0.80, top_k 20, min_p 0
    # EOPD 用的 1.0/0.8 是**非思考模式**的配置（它的 teacher 跑空 think 块、学生是裸 base）。
    # 我们用 cold-start 学生 + 思考模式，必须换成 thinking 那一套 ——
    # 否则等于"高温展平分布 + 紧 top_p 截断"，不匹配任何推荐值。
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--tp", type=int, default=1, help="张量并行")
    ap.add_argument("--gpu-mem", type=float, default=0.90, help="vLLM gpu_memory_utilization；同卡跑两个进程时用 0.42")
    ap.add_argument("--allow-overwrite", action="store_true",
                    help="允许覆盖同名、同思考模式的已有结果（默认拒绝，2026-09-14 定为硬规则）")
    ap.add_argument("--tag-suffix", default="",
                    help="追加到结果目录名的模型标签后，如 -nothink。同一模型分别测思考/非思考时必须用，"
                         "否则目录名相同会互相覆盖（2026-09-14：8B 非思考差点盖掉 8B 思考结果）")
    ap.add_argument("--out-dir", default=f"{ROOT}/outputs/archive/eval",
                    help="归档根目录；实际写入 <out-dir>/<TAG>/")
    ap.add_argument("--wandb-project", default="opd_eval")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--no-thinking", action="store_true",
                    help="enable_thinking=False —— EOPD 原始设置：prompt 尾部预置空 think 块，"
                         "模型直接写答案。裸 base 学生必须用这个。")
    ap.add_argument("--seed", type=int, default=None,
                    help="vLLM 采样种子（2026-11-06 加）。不传 = 原行为（vLLM 默认）。补采样时用不同种子，保证与已有样本独立。")
    ap.add_argument("--limit", type=int, default=0,
                    help="只跑前 N 题（协议冒烟用）。>0 时 TAG 加 _smokeN 后缀，不污染正式归档。")
    ap.add_argument("--problem-ids", default="",
                    help="只跑这些题（逗号分隔的原始行号，2026-11-08 加）；problem_id 保留原行号。")
    ap.add_argument("--yarn", type=float, default=0,
                    help="YaRN 上下文扩展倍数（2026-11-08 加，如 2 → 65,536）。0 = 不开。")
    a = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    wb = None
    if not a.no_wandb:
        try:
            import wandb
            wb = wandb.init(project=a.wandb_project,
                            name=f"{os.path.basename(a.model.rstrip('/'))}__{a.bench}",
                            group=os.path.basename(a.model.rstrip("/")),   # 同一模型的各 benchmark 归一组
                            job_type="eval", reinit=True,
                            config={"model": a.model, "bench": a.bench, "n": a.n,
                                    "temperature": a.temperature, "top_p": a.top_p,
                                    "top_k": a.top_k, "max_tokens": a.max_tokens})
        except Exception as e:
            print(f"[eval] ⚠ wandb 初始化失败，继续但不记录: {type(e).__name__}: {e}")

    d = pd.read_parquet(f"{ROOT}/data/eval/{a.bench}/test.parquet")
    if a.limit: d = d.head(a.limit)
    pids = list(range(len(d)))
    if a.problem_ids:
        pids = [int(x) for x in a.problem_ids.split(",")]
        d = d.iloc[pids].reset_index(drop=True)
    contents = [p[0]["content"] if not isinstance(p, str) else p for p in d["prompt"]]
    gts = [_ground_truth(r) for r in d["reward_model"]]
    tag = os.path.basename(a.model.rstrip("/")) + a.tag_suffix
    # ── 生成之前就检查目录冲突，别白跑几个小时 ──
    _TAG0 = f"{tag}__{a.bench}__n{a.n}_t{a.max_tokens}" + (f"_smoke{a.limit}" if a.limit else "")
    outd = f"{a.out_dir}/{_TAG0}"
    # 防覆盖（硬规则）：目录里已有逐样本结果就拒绝，不依赖 meta.json 是否存在
    if (os.path.exists(f"{outd}/samples.jsonl") or os.path.exists(f"{outd}/summary.json")) and not a.allow_overwrite:
        sys.exit(f"[eval] FATAL: {outd} 已有结果，拒绝覆盖。换 --tag-suffix，或确认后加 --allow-overwrite。")
    # 即便允许覆盖，也不允许用另一种思考模式覆盖（目录名里不含思考模式）
    if os.path.exists(f"{outd}/meta.json"):
        _old = json.load(open(f"{outd}/meta.json"))
        _old_think = _old.get("enable_thinking")
        if _old_think is None and os.path.exists(f"{outd}/samples.jsonl"):
            with open(f"{outd}/samples.jsonl") as _f:
                _rs = [json.loads(x) for _, x in zip(range(50), _f)]
            _old_think = sum("</think>" in r.get("response", "") for r in _rs) > len(_rs) / 2
        if _old_think is not None and bool(_old_think) != (not a.no_thinking):
            sys.exit(f"[eval] FATAL: {outd} 里已有 enable_thinking={_old_think} 的结果，本次是 "
                     f"{not a.no_thinking}，会被覆盖。请用 --tag-suffix 区分。")
    print(f"[eval] {tag} × {a.bench}: {len(d)} 题 × n={a.n} = {len(d)*a.n:,} 次生成 "
          f"(K 上限 {a.n//2})", flush=True)
    print(f"[eval] 采样 temp={a.temperature} top_p={a.top_p} top_k={a.top_k} "
          f"max_tokens={a.max_tokens}  (Qwen3 官方 thinking 推荐值)", flush=True)

    tok = AutoTokenizer.from_pretrained(f"{ROOT}/{a.model}")
    prompts = [tok.apply_chat_template([{"role": "user", "content": c}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=not a.no_thinking)
               for c in contents]
    llm = LLM(model=f"{ROOT}/{a.model}", tensor_parallel_size=a.tp,
              gpu_memory_utilization=a.gpu_mem, max_model_len=a.max_tokens + 2048,
              trust_remote_code=True, seed=a.seed,
              **({"hf_overrides": {"rope_scaling": {"rope_type": "yarn", "factor": a.yarn,
                                                     "original_max_position_embeddings": 32768},
                                   "max_position_embeddings": int(32768 * a.yarn)}} if a.yarn else {}))
    # 思考块是否已在 prompt 里打开（DeepSeek-R1-Distill 恒如此；Qwen3.5 开思考时也如此）。
    # 按实际渲染出的 prompt 判断，不按模型名猜。决定严格口径用哪条规则，见 apply_completion_rule。
    think_in_prompt = [p.rstrip().endswith("<think>") for p in prompts]
    print(f"[eval] think_in_prompt: {sum(think_in_prompt)}/{len(prompts)}", flush=True)
    t0 = time.time()
    outs = llm.generate(prompts, SamplingParams(n=a.n, temperature=a.temperature,
                                                top_p=a.top_p, top_k=a.top_k,
                                                max_tokens=a.max_tokens))
    gen_s = time.time() - t0

    # ── 每次评测 = 一个自带 meta.json 的目录（outputs/archive/README.md 的约定）──
    # ⚠ TAG 必须含 max_tokens。2026-09-05 踩过：16k 与 32k 两个作业写同名文件，
    #   后完成的覆盖前者，逐样本数据永久丢失。cap 一律写全，不做"默认值省略"。
    TAG = f"{tag}__{a.bench}__n{a.n}_t{a.max_tokens}"
    if a.limit: TAG += f"_smoke{a.limit}"   # 冒烟结果与正式结果分开存
    outd = f"{a.out_dir}/{TAG}"
    if os.path.exists(f"{outd}/samples.jsonl"):
        print(f"[eval] ⚠ {TAG} 已存在，--allow-overwrite 已设，将覆盖", flush=True)
    os.makedirs(outd, exist_ok=True)
    fp = f"{outd}/samples.jsonl"
    correct = np.zeros(len(d), int)
    trunc = empty = 0
    with open(fp, "w") as f:
        for i, o in enumerate(outs):
            for j, c in enumerate(o.outputs):
                # compute_score 现在返回 dict（含 closed_think 等分量，供训练侧 wandb 用）；
                # 这里只取 score。⚠ 2026-09-05：改 reward 函数时差点漏掉这个调用点。
                _r = compute_score(a.bench, c.text, gts[i])
                sc_lenient = float(_r["score"] if isinstance(_r, dict) else _r)
                # 严格口径（2026-09-13）：不开思考时，未自然停止的回答判 0。见 apply_completion_rule。
                sc = apply_completion_rule(sc_lenient, c.finish_reason, thinking=not a.no_thinking,
                                           response=c.text, think_in_prompt=think_in_prompt[i],
                                           ground_truth=gts[i])
                correct[i] += sc > 0
                ntok = len(c.token_ids)
                trunc += c.finish_reason != "stop"
                empty += ntok == 0
                f.write(json.dumps({
                    "dataset": a.bench, "problem_id": int(pids[i]), "sample_idx": int(j),
                    "score": sc, "score_lenient": sc_lenient,
                    "new_tokens": ntok, "finish_reason": c.finish_reason,
                    "ground_truth": str(gts[i]), "pred": extract_answer(c.text),
                    "response": c.text}, ensure_ascii=False) + "\n")

    tot = len(d) * a.n
    sys.path.insert(0, f"{ROOT}/scripts/analysis")
    from passk import pass_at_k_curve
    ks = [k for k in [1, 2, 4, 8, 16, 32, 64, 128] if k <= a.n // 2] or [1]
    curve = pass_at_k_curve(correct, a.n, ks)
    print(f"\n[eval] 写入 {fp}")
    print(f"[eval] 生成耗时 {gen_s/60:.1f} 分钟   截断 {trunc}/{tot} ({trunc/tot:.1%})   "
          f"空输出 {empty}/{tot} ({empty/tot:.2%})")
    print("[eval] pass@K: " + "  ".join(f"@{k}={v:.3f}" for k, v in curve.items()))
    if wb is not None:
        wb.log({**{f"pass@{k}": v for k, v in curve.items()},
                "trunc_rate": trunc/tot, "empty_rate": empty/tot,
                "n_problems": len(d), "gen_minutes": gen_s/60,
                "mean_new_tokens": float(np.mean([len(c.token_ids) for o in outs for c in o.outputs]))})
        wb.finish()
    json.dump({"model": tag, "bench": a.bench, "n": a.n, "n_problems": len(d),
               "max_tokens": a.max_tokens,
               "pass_at_k": {str(k): v for k, v in curve.items()},
               "trunc_rate": trunc / tot, "empty_rate": empty / tot,
               "temperature": a.temperature, "top_p": a.top_p, "top_k": a.top_k,
               "gen_minutes": gen_s / 60,
               "mean_new_tokens": float(np.mean([len(c.token_ids) for o in outs for c in o.outputs]))},
              open(f"{outd}/summary.json", "w"), indent=2)

    # meta.json —— 溯源。文件名撞车时这是唯一可靠来源（见 outputs/archive/README.md）
    json.dump({
        "tag": TAG, "model_path": a.model, "model_tag": tag,
        "benchmark": a.bench, "n": a.n, "n_problems": len(d),
        "max_tokens": a.max_tokens, "max_model_len": a.max_tokens + 2048,
        "yarn": a.yarn, "problem_ids": a.problem_ids,
        "temperature": a.temperature, "top_p": a.top_p, "top_k": a.top_k,
        "enable_thinking": not a.no_thinking,
        "think_in_prompt": bool(think_in_prompt and all(think_in_prompt)),
        "scoring_rule": "strict_v2" ,   # 开思考需闭合 </think>；不开思考需 finish_reason=stop
        "seed": a.seed,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_job_name": os.environ.get("SLURM_JOB_NAME"),
        "nodes": os.environ.get("SLURM_NODELIST"),
        "hydra_dir": None,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "gen_minutes": round(gen_s / 60, 1),
    }, open(f"{outd}/meta.json", "w"), ensure_ascii=False, indent=2)
    print(f"[eval] 归档 → {outd}/  (samples.jsonl + summary.json + meta.json)")


if __name__ == "__main__":
    main()
