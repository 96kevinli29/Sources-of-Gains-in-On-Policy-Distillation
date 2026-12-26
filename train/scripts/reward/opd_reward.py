"""OPD 自定义 reward：抽取答案与 ground_truth 比对，所有 data_source 通吃。

注：OPD 用 use_task_rewards=False，此 reward **不进训练 loss**，仅用于
(a) 避开 verl 对未知 data_source 的 NotImplementedError，
(b) 给 in-training validation(aime/amc) 一个有意义的准确率监控。
签名须为 verl 的 default_compute_score 形式。

打分逻辑移植自 aux_project/paper/2_code/scoring/scoring_v2.py（更全面）：
  FIX#2 平衡括号 \boxed{} 解析（旧 regex 漏 22-42% 合法 boxed，如 \boxed{\frac{1}{2}}）
  FIX#3 LaTeX 等价归一化（frac/sqrt/pi/deg）
  3 层匹配：精确 → 纯数字 → LaTeX 归一
  关键修复：**\boxed 优先于 "Answer:"**，解决 "Answer: \boxed{27}" 被误判 0 的 bug。
"""
import re


# ─── 平衡括号 \boxed{...} 解析（处理嵌套，如 \boxed{\frac{1}{2}}） ───
def extract_boxed_balanced(text: str):
    last = text.rfind(r'\boxed{')
    if last < 0:
        return None
    i = last + len(r'\boxed{')
    depth = 1
    start = i
    while i < len(text) and depth > 0:
        if text[i] == '{':
            depth += 1
        elif text[i] == '}':
            depth -= 1
            if depth == 0:
                return text[start:i].strip()
        i += 1
    return None


ANSWER_PATTERNS_SIMPLE = [
    re.compile(r"Answer:\s*([^\n]+)", re.IGNORECASE),
    re.compile(r"final answer (?:is|:)\s*([^\n.]+)", re.IGNORECASE),
]


# ─── 只从"最终答案区"抽，不从思考过程里抽 ───
def final_answer_region(response: str):
    """有 <think> 就必须闭合，且只返回 </think> 之后的部分。

    为什么：rfind 会取最后一个 \boxed{}，不区分 think 内外。生成被 max_tokens 截断时，
    思考中途的 \boxed{}（试错值或中间量）会被当成最终答案判对 —— 实测两种假阳性。
    而**截断率随模型变小而升高**，这会系统性抬高高压缩比端点的分数，
    正好是容量轴上最关键的数据点。

    返回 None 表示"思考未闭合，没有最终答案" → 判 0。
    没有 <think> 的（裸 base / 非思考 regime）走全文，维持原行为。
    """
    if "<think>" not in response:
        return response
    idx = response.rfind("</think>")
    if idx < 0:
        return None
    return response[idx + len("</think>"):]


def extract_answer(response: str):
    response = str(response)
    region = final_answer_region(response)
    if region is None:
        return None
    response = region
    # 优先级 1: 平衡括号 \boxed{}（先于 Answer:，修 "Answer: \boxed{X}" bug）
    b = extract_boxed_balanced(response)
    if b is not None:
        return b.strip().rstrip(".,;:!?$")
    # 优先级 2: "Answer: ..." 然后 "final answer is ..."
    #   FIX: 取**最后一个**匹配(与 boxed 的 rfind 一致), 修"Answer:5...Answer:7 取到首"的假阴。
    for pat in ANSWER_PATTERNS_SIMPLE:
        matches = list(pat.finditer(response))
        if matches:
            return matches[-1].group(1).strip().rstrip(".,;:!?$")
    return None


# ─── 取首个数字 token（逗号已剥），用于整数答案 float 比较 ───
def _first_number(s: str):
    m = re.search(r"-?\d+\.?\d*", s.replace(",", ""))
    return m.group(0) if m else None


# ─── LaTeX 等价归一化 ───
_FRAC_RE     = re.compile(r"\\d?frac\{([^{}]+)\}\{([^{}]+)\}")
_SQRT_RE     = re.compile(r"\\sqrt\{([^{}]+)\}")
_PI_RE       = re.compile(r"\\pi")
_DEG_RE      = re.compile(r"\\circ|\^\\circ|°")
_BRACE_STRIP = re.compile(r"^\{+|\}+$")
_DOLLARS     = re.compile(r"\$+")
_WHITESPACE  = re.compile(r"\s+")


def latex_normalize(s: str) -> str:
    if s is None:
        return ""
    s = s.strip()
    s = _DOLLARS.sub("", s)
    s = _FRAC_RE.sub(r"(\1)/(\2)", s)      # \frac{a}{b} → (a)/(b)
    s = _SQRT_RE.sub(r"sqrt(\1)", s)       # \sqrt{n} → sqrt(n)
    s = _PI_RE.sub("pi", s)                # \pi → pi
    s = _DEG_RE.sub("deg", s)              # \circ / ° → deg
    s = _BRACE_STRIP.sub("", s).strip()    # 去外层花括号
    s = _WHITESPACE.sub("", s)             # 压缩空白
    s = s.rstrip(".,;:!?")
    if s.startswith("+") and not s.startswith("++"):
        s = s[1:]
    return s


# ─── 3 层匹配（无 substring fallback，避免误判） ───
def answer_match(response: str, gt: str) -> int:
    ext = extract_answer(response)
    if ext is None:
        return 0
    gt = str(gt).strip()
    # 层 0: 单字母选项（GPQA 等选择题）—— 大小写不敏感。
    #   GPQA 的选项以小写 a) b) c) d) 呈现、ground_truth 却是大写 D，
    #   模型多半答小写，逐字比较会全判错。只对单个 A-Za-z 生效，不影响数学。
    if len(ext) == 1 and len(gt) == 1 and ext.isalpha() and gt.isalpha():
        return 1 if ext.lower() == gt.lower() else 0
    # 层 1: 精确
    if ext == gt:
        return 1
    # 层 2: 数值相等 —— 取 ext **首个数字** 与 gt 做 float 比较。
    #   修旧"剥所有非数字再拼接"的两宗错: 假阳(\frac{3}{4}→"34") + 假阴(尾随数字污染);
    #   float 比较顺带修 "3.0" vs "3"。gt 非数值(如分数)时跳到层 3。
    try:
        g_val = float(gt.replace(",", ""))
    except ValueError:
        g_val = None
    if g_val is not None:
        tok = _first_number(ext)
        if tok is not None:
            try:
                if float(tok) == g_val:
                    return 1
            except ValueError:
                pass
    # 层 3: LaTeX 归一后相等（gt 为分数/根号等非纯数值时）
    e_norm = latex_normalize(ext)
    g_norm = latex_normalize(gt)
    if e_norm and g_norm and e_norm == g_norm:
        return 1
    return 0


def apply_completion_rule(score, finish_reason, thinking, response=None,
                          think_in_prompt=False, ground_truth=None):
    """严格口径：没有"完成"的回答不算有最终答案。

    三种情形：
    - think_in_prompt=True：思考块在 prompt 里就已打开（如 DeepSeek-R1-Distill 模板恒以 "<think>\\n" 结尾）。
      回答里不会出现 <think>，final_answer_region() 会把整段当答案区，截断在思考中途也可能判对。
      完成 = 回答中出现 </think>；答案只从最后一个 </think> 之后抽取并重新比对（需传 response 与 ground_truth）。
    - thinking=True（思考块由模型自己打开）：完成 = 闭合 </think>，已在 final_answer_region() 里处理，原样返回。
    - thinking=False（不开思考）：<think></think> 在 prompt 里且已闭合，完成 = 自然停止（finish_reason == "stop"）。
      2026-09-13 定：E 层 4B-EOPD 的 amc23 截断样本 173/537 被判对，全是"写出答案后无限复读"。

    ⚠ 2026-09-13：没有改 final_answer_region() 的全局行为。A 层 ColdStart-TR 的回答里也大量是
      "有 </think> 无 <think>"，全局改会回头变动已报告的 A 层分数 —— 那几格需单独核查。
    ⚠ 训练侧（verl 调 compute_score）拿不到 finish_reason / prompt，这些规则只在离线评测生效。
    """
    if think_in_prompt:
        if response is None or ground_truth is None:
            raise ValueError("think_in_prompt=True 需要传 response 和 ground_truth")
        if "</think>" not in response:
            return 0.0
        tail = response[response.rfind("</think>") + len("</think>"):]
        return float(answer_match(tail, ground_truth))
    if thinking:
        return float(score)
    return float(score) if finish_reason == "stop" else 0.0


def _bbh_norm(s):
    # BBH 自由作答（2026-11-07）：括号序列与单词列表的书写差异（空格、逗号、\text{}、大小写）不算错
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", str(s))
    s = s.replace("\\ ", " ").replace("\\,", " ").replace("~", " ")  # LaTeX 空格 "\ " "\," "~"
    return re.sub(r"[\s,]+", "", s).lower().rstrip(".")


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    """返回 dict，verl 会把 score 之外的键记进 reward_extra_info 并上报 wandb。

    ⚠ 为什么必须拆开（2026-09-05 的教训）：
      OPD 训练中 critic/score/mean 从 0.359 掉到 0.186，看着像"训练坏了"。
      实际是  score = 完成率 × 仅完成正确率 = 0.26 × 0.708，
      而冷启动时是 0.71 × 0.511 —— **能力涨了 39%，完成率掉了 63%**。
      只看合成后的 score 完全看不出这一点，我们是事后翻 rollout dump 才发现的。
      OPD 会显著改变完成率，所以这两个分量必须分开记录。
    """
    try:
        # ⚠ 判 0 的真实条件由 final_answer_region() 定义：
        #     没有 <think>            → 全文当答案区（裸 base / 非思考 regime，正常打分）
        #     有 <think> 但未闭合      → None，判 0（真截断）
        #   我 2026-09-05 一度写成 '"</think>" not in resp 就判 0'，把"根本没用 think 格式"
        #   的响应也判成 0，打分器单测立刻大面积失败。不要重犯。
        if str(data_source).startswith("bbh"):
            ext = extract_answer(solution_str)
            s = float(ext is not None and _bbh_norm(ext) == _bbh_norm(ground_truth))
            # dyck_languages：题目要的是"补全部分"，模型常把整条序列（题给前缀 + 补全）写出来。两种都算对。
            if not s and ext is not None and str(data_source) == "bbh_dyck_languages" and extra_info and extra_info.get("prefix"):
                s = float(_bbh_norm(ext) == _bbh_norm(extra_info["prefix"]) + _bbh_norm(ground_truth))
        else:
            s = float(answer_match(solution_str, ground_truth))
        closed = final_answer_region(solution_str) is not None
        return {
            "score": s,
            # 完成率：注意与 response_length/clip_ratio 不同 —— 后者只测"是否触顶"，
            # 一条没触顶但没闭合 think 的响应，clip_ratio 不计但得分为 0。
            "closed_think": float(closed),
            # 仅完成口径的分子/分母，wandb 上两者相除即得"仅完成正确率"
            "score_if_closed": s if closed else float("nan"),
            "resp_chars": float(len(solution_str)),
        }
    except Exception:
        return {"score": 0.0, "closed_think": 0.0,
                "score_if_closed": float("nan"), "resp_chars": 0.0}
