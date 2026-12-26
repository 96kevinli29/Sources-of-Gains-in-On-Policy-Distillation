#!/usr/bin/env python3
"""BBH 自由作答子集的离线判分（2026-11-08）。读 generate.py 写的 samples.jsonl，按子任务判分，写 bbh_scores.jsonl。
三种口径（与数学一致）：
  strict    思考已闭合，且 </think> 后最后一个 \\boxed{}（或 Answer:）正确
  committed 全文最后一个 \\boxed{} 正确（不要求闭合）
  lenient   全文任一 \\boxed{} 正确
归一：去空白、逗号、\\text{}、大小写。dyck_languages 题要的是补全部分；写出"题给前缀 + 补全"的整条序列也算对。
用法: python scripts/eval/bbh_score.py <eval 目录>"""
import json, re, sys, collections, pandas as pd
sys.path.insert(0, "$OPD_ROOT/scripts/reward")
from opd_reward import extract_answer, _bbh_norm
ROOT = "$OPD_ROOT"
D = pd.read_parquet(f"{ROOT}/data/eval/bbh_free/test.parquet")
def boxed_all(t):
    out, i = [], 0
    while (i := t.find("\\boxed{", i)) >= 0:
        j, d = i + 7, 1
        while j < len(t) and d: d += {"{": 1, "}": -1}.get(t[j], 0); j += 1
        if d == 0: out.append(t[i + 7:j - 1])
        i = j
    return out
def ok(ans, task, gt, prefix):
    if ans is None: return False
    a = _bbh_norm(ans)
    return a == _bbh_norm(gt) or (task == "dyck_languages" and a == _bbh_norm(prefix) + _bbh_norm(gt))
def main(d):
    S = [json.loads(l) for l in open(f"{d}/samples.jsonl")]
    agg = collections.defaultdict(lambda: collections.defaultdict(list))
    with open(f"{d}/bbh_scores.jsonl", "w") as fo:
        for s in S:
            r = D.iloc[s["problem_id"]]; task, gt = r["task"], r["reward_model"]["ground_truth"]
            prefix = r["prompt"][0]["content"].split("Input:")[-1].split("\n\nPlease reason")[0] if task == "dyck_languages" else ""
            resp = s["response"]; bx = boxed_all(resp)
            row = dict(problem_id=s["problem_id"], sample_idx=s.get("sample_idx"), task=task,
                       truncated=s.get("finish_reason") == "length", closed="</think>" in resp,
                       strict=ok(extract_answer(resp), task, gt, prefix),
                       committed=ok(bx[-1] if bx else None, task, gt, prefix),
                       lenient=any(ok(b, task, gt, prefix) for b in bx))
            fo.write(json.dumps(row) + "\n")
            for k in ("strict", "committed", "lenient", "truncated"):
                agg[task][k].append(row[k]); agg["ALL"][k].append(row[k])
    print(f"[bbh] {d.rstrip('/').split('/')[-1]}")
    for t, v in agg.items(): print(f"   {t:16s} " + "  ".join(f"{k} {sum(x)/len(x):.3f}" for k, x in v.items()) + f"  (n={len(v['strict'])})")
if __name__ == "__main__":
    for d in sys.argv[1:]: main(d)
