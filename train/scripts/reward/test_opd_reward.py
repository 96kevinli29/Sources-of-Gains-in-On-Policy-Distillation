"""opd_reward.py 全量 debug 测试集。
覆盖: 已修 bug 回归 / 整数答案主路径 / latex 等价 / 危险边界(假阳/假阴) / 截断 / 真实 GT。
跑: venv_opd/bin/python scripts/test_opd_reward.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from opd_reward import compute_score, extract_answer, answer_match  # noqa


def _score(ds, resp, gt):
    """compute_score 现返回 dict（含 closed_think 等分量），此处只要标量分数。"""
    r = compute_score(ds, resp, gt)
    return float(r["score"] if isinstance(r, dict) else r)

# (response, gt, expected, 说明, 是否"危险用例"已知风险)
CASES = [
    # ---- 主路径: 整数答案(DAPO/AIME/AMC 全是整数) ----
    ("blah\nAnswer: 34", "34", 1, "纯 Answer 整数", False),
    ("blah \\boxed{34}", "34", 1, "纯 boxed 整数", False),
    ("Answer: 34\nmore text", "34", 1, "Answer 后还有行", False),
    ("...final answer is 70", "70", 1, "final answer is X", False),
    ("reasoning... \\boxed{70}", "70", 1, "AIME 风格 boxed", False),
    ("no answer at all here", "5", 0, "没答案→0", False),
    ("Answer: 12", "5", 0, "答错→0", False),
    ("(reasoning cut off mid-think because 12K truncation", "42", 0, "截断无答案→0(artifact)", False),
    # ---- 已修 bug 回归: boxed 必须优先于 Answer: ----
    ("text Answer: \\boxed{27}", "27", 1, "[回归]Answer:+boxed→boxed优先", False),
    ("Answer: 99\n...\\boxed{27}", "27", 1, "[回归]前面有假Answer,boxed在后", False),
    # ---- 负数 / 符号 ----
    ("Answer: -3", "-3", 1, "负整数", False),
    ("\\boxed{-3}", "-3", 1, "boxed 负数", False),
    ("Answer: +5", "5", 1, "前导+号 归一", False),
    # ---- latex 等价(GT 万一是 latex) ----
    ("\\boxed{\\frac{1}{2}}", "\\frac{1}{2}", 1, "frac 归一", False),
    ("\\boxed{\\dfrac{1}{2}}", "\\frac{1}{2}", 1, "dfrac=frac", False),
    ("\\boxed{\\frac{a\\sqrt{b}}{c}}", "\\frac{a\\sqrt{b}}{c}", 1, "嵌套 boxed 平衡括号", False),
    # ---- 格式噪声 ----
    ("Answer: 1,000", "1000", 1, "千分位逗号", False),
    ("Answer: $34$", "34", 1, "美元符", False),
    ("Answer:   34   ", "34", 1, "前后空格", False),
    # ---- 🔴 危险用例: 已知潜在假阳/假阴 ----
    ("\\boxed{\\frac{3}{4}}", "34", 0, "[危险]分数→剥数字 3,4 拼成 34 假阳?", True),
    ("Answer: 34 (only 3 valid cases)", "34", 1, "[危险]同行尾随数字污染→假阴?", True),
    ("\\boxed{3.0}", "3", 1, "[危险]小数 3.0 vs 整数 3→假阴?", True),
    ("Answer: 5\nWait, reconsider.\nAnswer: 7", "7", 1, "[危险]多个 Answer: 取首=5 还是末=7?", True),
    ("The answer: 34.", "34", 1, "[危险]'The answer:'也被 Answer: 命中?", True),
]


def run():
    print(f"{'exp':>3} {'got':>3} {'ok':>3}  说明")
    print("-" * 70)
    fails, danger_issues = [], []
    for resp, gt, exp, desc, danger in CASES:
        got = int(_score("opd_dapo_math", resp, gt))
        ok = (got == exp)
        flag = "✅" if ok else ("⚠️" if danger else "🔴")
        if not ok:
            (danger_issues if danger else fails).append((desc, exp, got, extract_answer(resp)))
        print(f"{exp:>3} {got:>3}  {flag}  {desc}  | ext={extract_answer(resp)!r}")
    print("-" * 70)
    print(f"硬失败(非危险用例): {len(fails)}  | 危险用例暴露: {len(danger_issues)}")
    for d, e, g, ext in fails:
        print(f"  🔴 {d}: 期望{e} 得{g} (抽到 {ext!r})")
    for d, e, g, ext in danger_issues:
        print(f"  ⚠️ {d}: 期望{e} 得{g} (抽到 {ext!r})")
    return fails, danger_issues


if __name__ == "__main__":
    # 真实 GT 抽样核对(确认都是整数 → 危险边界是否真会被触发)
    try:
        import pandas as pd
        for path, name in [
            ("data/opd_dapo_17k.parquet", "DAPO-train"),
            ("$AUX_ROOT/my_data/aime_2025/test.parquet", "AIME-eval"),
            ("$AUX_ROOT/my_data/amc23/test.parquet", "AMC-eval"),
        ]:
            df = pd.read_parquet(path)
            gts = [d.get("ground_truth") for d in df["reward_model"]]
            n_int = sum(1 for g in gts if str(g).lstrip("-").isdigit())
            print(f"[{name}] {len(gts)} 条, 纯整数 GT: {n_int}/{len(gts)} ({100*n_int/len(gts):.1f}%) | 样例 {gts[:6]}")
    except Exception as e:
        print("真实 GT 核对跳过:", e)
    print()
    run()
