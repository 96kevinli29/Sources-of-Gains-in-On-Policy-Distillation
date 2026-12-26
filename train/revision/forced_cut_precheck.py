#!/usr/bin/env python3
"""Pre-check for the stop-demonstration run (2026-11-07): on the stored training responses of the 1.7B external-SFT
baseline (A_A2_1p7b_s2), how many run-on responses per step does forced answering mark as already solved, and where?
Uses the same cut points and matcher as verl/trainer/ppo/forced_cut.py, with offline vLLM instead of the rollout servers.
The checkpoints of steps 21-40 were not kept, so the forced answers come from --model (run once with the starting model
and once with the step-142 model to bracket the real rate).
Usage: python scripts/analysis/forced_cut_precheck.py --model models/Qwen3-1.7B-ColdStart --steps 21-40 --out <json>"""
import argparse, json, re, sys, os, numpy as np
sys.path.insert(0, "$OPD_ROOT/verl")
from verl.trainer.ppo import forced_cut as FC
ROOT = "$OPD_ROOT"
RD = f"{ROOT}/opd_analysis/raw_data/train_runs/thinking_external_sft/A_A2_1p7b_s2/rollouts/train"
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--steps", default="21-40")
    ap.add_argument("--out", required=True); a = ap.parse_args()
    lo, hi = map(int, a.steps.split("-"))
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(f"{ROOT}/{a.model}")
    think_id = tok.convert_tokens_to_ids("</think>")
    suffix = tok(FC.THINK_SUFFIX, add_special_tokens=False)["input_ids"]
    rows, jobs = [], []
    for s in range(lo, hi + 1):
        for l in open(f"{RD}/{s}.jsonl"):
            r = json.loads(l)
            m = re.search(r"^user\n(.*?)\nassistant\n?$", r["input"], re.S)
            if not m or "</think>" in r["output"]: continue
            p = tok.apply_chat_template([{"role": "user", "content": m.group(1)}], tokenize=True, add_generation_prompt=True, enable_thinking=True)
            resp = tok(r["output"], add_special_tokens=False)["input_ids"]
            i = len(rows); rows.append(dict(step=s, gt=str(r["gts"]), n=len(resp), resp=resp))
            for k in FC.candidate_cuts(resp, FC.newline_flags(tok, resp), FC.cut_every()):
                jobs.append((i, k, list(p) + resp[:k] + suffix))
    print(f"[precheck] {len(rows)} unclosed responses, {len(jobs)} forced answers, model {a.model}", flush=True)
    llm = LLM(model=f"{ROOT}/{a.model}", tensor_parallel_size=1, gpu_memory_utilization=0.9, max_model_len=10240, enable_prefix_caching=True)
    sp = SamplingParams(temperature=0.0, max_tokens=FC.answer_tokens())
    outs = llm.generate([{"prompt_token_ids": j[2]} for j in jobs], sp)
    best = {}; ok_n = 0; examples = []; fails = []
    for (i, k, _), o in zip(jobs, outs):
        t = o.outputs[0].text
        if len(fails) < 30 and not FC.is_correct(t, rows[i]["gt"]): fails.append(dict(gt=rows[i]["gt"], cut=k, of=rows[i]["n"], before=tok.decode(rows[i]["resp"][max(0,k-60):k]), forced=t[:300]))
        if FC.is_correct(t, rows[i]["gt"]):
            ok_n += 1
            if i not in best or k < best[i]: best[i] = k
    for i, k in best.items():
        if len(examples) < 40:
            r = rows[i]; before = tok.decode(r["resp"][max(0, k - 80):k])
            examples.append(dict(step=r["step"], gt=r["gt"], cut=k, of=r["n"], text_before_cut=before))
    steps = hi - lo + 1
    res = dict(model=a.model, steps=[lo, hi], unclosed_per_step=len(rows) / steps, forced_per_step=len(jobs) / steps,
               candidates_correct_frac=ok_n / max(len(jobs), 1), solved_rows_per_step=len(best) / steps,
               solved_frac_of_unclosed=len(best) / max(len(rows), 1),
               cut_at_frac=float(np.mean([best[i] / rows[i]["n"] for i in best])) if best else None, examples=examples, fails=fails)
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "examples"}, indent=1))


if __name__ == "__main__":
    main()
