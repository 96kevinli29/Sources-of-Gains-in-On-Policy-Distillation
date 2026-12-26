#!/usr/bin/env python
"""把已有的离线评测按严格口径（strict_v2）重算。幂等，可重复跑。

strict_v2：开思考需闭合 </think>（compute_score 内已处理）；不开思考需 finish_reason == stop。
定义与理由见 scripts/reward/opd_reward.py::apply_completion_rule。

对每个评测目录：
  samples.jsonl  score ← 严格口径；原宽松分数存进 score_lenient（已有则以它为准重算）
  summary.json   pass@k / 截断率按严格口径重算；首次运行时把原文件备份为 summary_lenient.json
  meta.json      补 enable_thinking / scoring_rule

是否开思考：meta 有 enable_thinking 就用它；旧 meta 没有该字段时，按当时的实际跑法推断 ——
E 层与 Base 基线都是 NO_THINKING=1（模型名含 -Base 或 EOPD），其余（A 层 / 教师）开思考。

用法: python scripts/eval/rescore_strict.py [--dry-run] [--only-nonthinking]
"""
import argparse, glob, json, os, shutil, sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, f"{ROOT}/scripts/reward"); sys.path.insert(0, f"{ROOT}/scripts/analysis")
from opd_reward import apply_completion_rule
from passk import pass_at_k_curve


def thinking_of(meta):
    if "enable_thinking" in meta:
        return bool(meta["enable_thinking"])
    tag = meta.get("model_tag", "")
    return not (tag.endswith("-Base") or "EOPD" in tag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only-nonthinking", action="store_true")
    a = ap.parse_args()
    changed = 0
    for d in sorted(glob.glob(f"{ROOT}/outputs/archive/eval/*")):
        mp, sp, up = f"{d}/meta.json", f"{d}/samples.jsonl", f"{d}/summary.json"
        if not all(os.path.exists(x) for x in (mp, sp, up)) or "_smoke" in d:
            continue
        meta = json.load(open(mp)); summ = json.load(open(up))
        thinking = thinking_of(meta)
        if a.only_nonthinking and thinking:
            continue
        n = int(summ["n"]); rows = [json.loads(l) for l in open(sp)]
        n_prob = max(r["problem_id"] for r in rows) + 1
        correct = np.zeros(n_prob, int); diff = 0
        for r in rows:
            lenient = float(r.get("score_lenient", r["score"]))
            strict = apply_completion_rule(lenient, r["finish_reason"], thinking)
            diff += strict != float(r["score"])
            r["score_lenient"], r["score"] = lenient, strict
            correct[r["problem_id"]] += strict > 0
        ks = [k for k in [1, 2, 4, 8, 16, 32, 64, 128] if k <= n // 2] or [1]
        curve = pass_at_k_curve(correct, n, ks)
        old1 = summ["pass_at_k"].get("1")
        print(f"{os.path.basename(d):58} think={int(thinking)}  改动样本 {diff:5d}  "
              f"p@1 {old1:.4f} → {curve[1]:.4f}")
        if a.dry_run:
            continue
        tmp = sp + ".tmp"
        with open(tmp, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp, sp)
        if not os.path.exists(f"{d}/summary_lenient.json"):
            shutil.copy2(up, f"{d}/summary_lenient.json")
        summ["pass_at_k"] = {str(k): v for k, v in curve.items()}
        summ["scoring_rule"] = "strict_v2"
        json.dump(summ, open(up, "w"), indent=2)
        meta["enable_thinking"] = thinking; meta["scoring_rule"] = "strict_v2"
        json.dump(meta, open(mp, "w"), ensure_ascii=False, indent=2)
        changed += 1
    print(f"\n{'[dry-run] ' if a.dry_run else ''}处理目录 {changed if not a.dry_run else '-'}")


if __name__ == "__main__":
    main()
