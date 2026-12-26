#!/usr/bin/env python
"""不改 eos，直接看 E 层模型能否自行终止。

关心三件事（而不是准确率）：
  1. finish_reason —— "stop" 才算正常终止，"length" 就是没停住
  2. 最后一个 token id —— 到底吐的是 151643(<|endoftext|>) 还是 151645(<|im_end|>)
  3. 输出里有没有 \\boxed{} —— 评测协议靠它抽答案

E 层用 enable_thinking=False 的模板，和 A 层不同，所以模板也一起打印出来核对。
"""
import argparse, json, os, re, collections

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--n", type=int, default=8)
ap.add_argument("--max-tokens", type=int, default=4096)
ap.add_argument("--no-thinking", action="store_true")
a = ap.parse_args()

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

tok = AutoTokenizer.from_pretrained(a.model)
print(f"[tokenizer] eos={tok.eos_token!r} id={tok.eos_token_id}  pad={tok.pad_token!r} id={tok.pad_token_id}")
cfg = json.load(open(f"{a.model}/config.json"))
gen = json.load(open(f"{a.model}/generation_config.json"))
print(f"[config]    eos_token_id={cfg.get('eos_token_id')}  generation_config eos={gen.get('eos_token_id')}")

PROMPTS = [
    "What is 12 * 17? Put your final answer within \\boxed{}.",
    "Find the sum of all positive integers n < 20 such that n^2 + 1 is prime. Put your final answer within \\boxed{}.",
    "If x + 1/x = 3, what is x^3 + 1/x^3? Put your final answer within \\boxed{}.",
    "How many positive divisors does 360 have? Put your final answer within \\boxed{}.",
]
kw = {"enable_thinking": False} if a.no_thinking else {}
texts = [tok.apply_chat_template([{"role": "user", "content": p}],
                                 tokenize=False, add_generation_prompt=True, **kw)
         for p in PROMPTS]
print("\n[模板样例]\n" + repr(texts[0]) + "\n")

llm = LLM(model=a.model, dtype="auto", gpu_memory_utilization=0.85,
          max_model_len=a.max_tokens + 1024, enforce_eager=True)
sp = SamplingParams(n=a.n, temperature=0.6, top_p=0.95, max_tokens=a.max_tokens)
outs = llm.generate(texts, sp)

fr = collections.Counter(); last = collections.Counter()
lens = []; boxed = 0; total = 0
for o in outs:
    for c in o.outputs:
        total += 1
        fr[c.finish_reason] += 1
        lens.append(len(c.token_ids))
        if c.token_ids:
            last[c.token_ids[-1]] += 1
        if re.search(r"\\boxed\{", c.text):
            boxed += 1

print("\n" + "=" * 62)
print(f"模型: {a.model}   样本 {total}")
print(f"finish_reason: {dict(fr)}")
print(f"末 token id  : { {k: v for k, v in last.most_common()} }  "
      f"({', '.join(f'{k}={tok.decode([k])!r}' for k, _ in last.most_common(3))})")
print(f"长度         : mean={sum(lens)/len(lens):.0f}  max={max(lens)}  min={min(lens)}")
print(f"含 \\boxed{{}} : {boxed}/{total} = {boxed/total:.3f}")
print(f"截断率       : {fr['length']/total:.3f}")
print("=" * 62)
print("\n[首个输出，截 1200 字]\n" + outs[0].outputs[0].text[:1200])
