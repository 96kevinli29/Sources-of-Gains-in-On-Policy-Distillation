#!/usr/bin/env python
"""训练数据去重 + 去污染 —— 计划的数据处理要求。

三步，全部有报告:
  1. 精确去重       —— 归一化文本哈希（clean 版里仍残留 104 条完全重复）
  2. 近重复去重     —— 13-gram 集合 Jaccard ≥ 阈值
  3. 去污染         —— 与所有评测 benchmark 比对（归一化精确 + 13-gram 重叠）

去污染是必须的：训练集里若混进 AIME/AMC/MATH 的原题，pass@K 全部失效，
而这是评审第一个会问 AIME 2026 的地方。

用法:
    python scripts/data/decontaminate.py                 # 生成 opd_dapo_dedup.parquet
    python scripts/data/decontaminate.py --report-only    # 只报告不写文件
"""
import argparse, hashlib, os, re, sys
from collections import defaultdict

import pandas as pd

ROOT = "$OPD_ROOT"
BENCHMARKS = ["aime_2024", "aime_2025", "aime_2026", "amc23", "MATH-lighteval"]
NGRAM = 13
JACCARD_THRESH = 0.7

_WS = re.compile(r"\s+")
_TEX = re.compile(r"\\(?:left|right|,|;|!|quad|qquad|displaystyle|textstyle)")
_PUNC = re.compile(r"[^\w\s]")


def norm(t: str) -> str:
    """归一化：去 LaTeX 装饰、去标点、压空白、小写。"""
    t = _TEX.sub(" ", str(t))
    t = _PUNC.sub(" ", t)
    return _WS.sub(" ", t).strip().lower()


def h(t: str) -> str:
    return hashlib.sha1(norm(t).encode()).hexdigest()


def ngrams(t: str, n=NGRAM):
    w = norm(t).split()
    return {" ".join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))} or {" ".join(w)}


def load_bench():
    out = {}
    for b in BENCHMARKS:
        p = f"{ROOT}/my_data/{b}/test.parquet"
        if not os.path.exists(p):
            print(f"  ⚠ 缺 {b}，跳过"); continue
        d = pd.read_parquet(p)
        probs = [x[0]["content"] if not isinstance(x, str) else x for x in d["prompt"]]
        out[b] = probs
        print(f"  {b:18s} {len(probs)} 题")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=f"{ROOT}/data/opd_dapo_clean.parquet")
    ap.add_argument("--dst", default=f"{ROOT}/data/opd_dapo_dedup.parquet")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()

    d = pd.read_parquet(a.src).reset_index(drop=True)
    n0 = len(d)
    print(f"[1] 载入 {n0} 条\n")

    # ── 1. 精确去重 ────────────────────────────────────────────────────────
    d["_h"] = [h(p) for p in d["problem"]]
    dup_exact = int(d["_h"].duplicated().sum())
    d = d.drop_duplicates("_h").reset_index(drop=True)
    print(f"[2] 精确去重: 剔除 {dup_exact} 条 → {len(d)}")

    # ── 2. 近重复去重（同长度桶内比 13-gram Jaccard）────────────────────────
    sigs = [ngrams(p) for p in d["problem"]]
    buckets = defaultdict(list)
    for i, s in enumerate(sigs):
        buckets[len(s) // 5].append(i)          # 粗分桶，避免 O(n²)
    drop = set()
    for _, idxs in buckets.items():
        for ii, i in enumerate(idxs):
            if i in drop:
                continue
            for j in idxs[ii + 1:]:
                if j in drop:
                    continue
                inter = len(sigs[i] & sigs[j])
                if inter and inter / len(sigs[i] | sigs[j]) >= JACCARD_THRESH:
                    drop.add(j)
    d = d.drop(index=list(drop)).reset_index(drop=True)
    print(f"[3] 近重复去重(Jaccard≥{JACCARD_THRESH}): 剔除 {len(drop)} 条 → {len(d)}")

    # ── 3. 去污染 ──────────────────────────────────────────────────────────
    print(f"\n[4] 去污染，比对评测集:")
    bench = load_bench()
    bench_h, bench_ng = set(), []
    for b, probs in bench.items():
        for p in probs:
            bench_h.add(h(p))
            bench_ng.append((b, ngrams(p)))

    hit_exact, hit_near = [], []
    for i, p in enumerate(d["problem"]):
        if h(p) in bench_h:
            hit_exact.append(i); continue
        g = ngrams(p)
        for b, bg in bench_ng:
            inter = len(g & bg)
            if inter and inter / min(len(g), len(bg)) >= 0.5:
                hit_near.append((i, b)); break

    contam = sorted({i for i in hit_exact} | {i for i, _ in hit_near})
    print(f"  精确命中: {len(hit_exact)}")
    print(f"  近似命中(13-gram 覆盖≥50%): {len(hit_near)}")
    if hit_near[:3]:
        for i, b in hit_near[:3]:
            print(f"    · 与 {b} 近似: {str(d.iloc[i]['problem'])[:90]}...")
    d = d.drop(index=contam).reset_index(drop=True)
    print(f"[5] 去污染: 剔除 {len(contam)} 条 → {len(d)}")

    d = d.drop(columns=["_h"])
    print(f"\n{'='*62}")
    print(f"  {n0} → {len(d)}   (共剔除 {n0-len(d)} 条, {100*(n0-len(d))/n0:.2f}%)")
    print(f"  步数: ceil({len(d)}/128) × 2 epoch = {-(-len(d)//128)*2}")
    print(f"{'='*62}")

    if a.report_only:
        print("\n--report-only，未写文件")
        return
    d.to_parquet(a.dst, index=False)
    print(f"\n写入 {a.dst}")
    print("下一步: python scripts/data/prepare_dapo_eopd.py --src " + a.dst)


if __name__ == "__main__":
    main()
