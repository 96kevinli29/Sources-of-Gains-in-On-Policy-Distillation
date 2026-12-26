#!/usr/bin/env python
"""修 cold-start 检查点的 eos_token_id —— 不修模型不会停。

问题：cold-start 从 -Base 出发，继承了 base 的 eos = 151643 (<|endoftext|>)。
但训练数据经 chat template 渲染后每个 assistant turn 以 <|im_end|> (151645) 结尾，
模型学会了吐 <|im_end|>，可它不在 eos 列表里 → **生成不会停，一路跑到 max_tokens**。

后果：rollout 长度虚高、截断率失真、<|im_end|> 之后的垃圾文本污染打分。

参考 SeaFill2025/Qwen3-4B-SFT（base+SFT 的正确配置）:
    generation_config.eos_token_id = 151645
    config.eos_token_id            = 151645
    config.pad_token_id            = 151643
    tokenizer_config.eos_token     = <|im_end|>

我们取 [151645, 151643] —— 与 teacher (Qwen3-8B) 一致，两个都能停。
OPD 里 teacher 要给 student 的 token 打分，停止条件一致才不会引入偏差。

用法: python scripts/data/fix_eos.py            # 全部 cold-start
      python scripts/data/fix_eos.py --dry-run
"""
import argparse, glob, json, os

IM_END, ENDOFTEXT = 151645, 151643

def fix(d, dry=False):
    changed = []
    # generation_config.json
    p = f"{d}/generation_config.json"
    if os.path.exists(p):
        g = json.load(open(p))
        # ⚠ eos 和 pad 要分开判断。原来 pad 只在 eos 也错时才被顺带修正，
        #   导致 eos 已对但 pad 缺失的模型永远补不上（2026-09-07 审计发现）。
        if g.get("eos_token_id") != [IM_END, ENDOFTEXT]:
            changed.append(f"gen.eos {g.get('eos_token_id')} → [{IM_END}, {ENDOFTEXT}]")
            g["eos_token_id"] = [IM_END, ENDOFTEXT]
        if g.get("pad_token_id") != ENDOFTEXT:
            changed.append(f"gen.pad {g.get('pad_token_id')} → {ENDOFTEXT}")
            g["pad_token_id"] = ENDOFTEXT
        if changed and not dry: json.dump(g, open(p, "w"), indent=2)
    # config.json
    p = f"{d}/config.json"
    c = json.load(open(p))
    if c.get("eos_token_id") != IM_END:
        changed.append(f"cfg.eos {c.get('eos_token_id')} → {IM_END}")
        c["eos_token_id"] = IM_END; c["pad_token_id"] = ENDOFTEXT
        if not dry: json.dump(c, open(p, "w"), indent=2)
    # tokenizer_config.json
    p = f"{d}/tokenizer_config.json"
    t = json.load(open(p))
    if t.get("eos_token") != "<|im_end|>":
        changed.append(f"tok.eos {t.get('eos_token')} → <|im_end|>")
        t["eos_token"] = "<|im_end|>"; t["pad_token"] = "<|endoftext|>"
        if not dry: json.dump(t, open(p, "w"), indent=2)
    return changed

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--glob", default="$OPD_ROOT/ckpts/coldstart_*/global_step_*/huggingface")
    # ⚠ 2026-09-06：coldstart.sbatch 一直在调 `--model "$MODEL_OUT"`，但这个参数从不存在。
    #   argparse 报错被 2>/dev/null 吞掉，回退到默认 glob —— 修的是 ckpts/ 里的检查点，
    #   而 models/ 那份自持副本是**在修之前**复制出去的，于是永远保留错的 eos。
    #   后果：Qwen3-4B-ColdStart-TR 的 eos=151643(<|endoftext|>)，模型永不停止。
    ap.add_argument("--model", default=None, help="直接修某一个模型目录（而非按 glob 扫检查点）")
    a = ap.parse_args()
    targets = [a.model] if a.model else sorted(glob.glob(a.glob))
    if a.model and not os.path.isdir(a.model):
        raise SystemExit(f"❌ 目录不存在: {a.model}")
    for d in targets:
        ch = fix(d, a.dry_run)
        tag = d.replace("$OPD_ROOT/", "")
        print(f"{'[dry] ' if a.dry_run else ''}{tag}")
        for c in ch: print(f"    {c}")
        if not ch: print("    已正确，无需修改")
