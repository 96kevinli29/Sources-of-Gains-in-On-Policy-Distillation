"""Locate where a run-on response has already solved the problem, by forced answering (2026-11-07).

Used by the stop-demonstration intervention (stop_demo.py).  For a training response that did not close its reasoning,
candidate cut points are placed every CUT_EVERY tokens, each moved forward to the end of a line.  At each candidate the
student is given  <prompt> + <response up to the cut> + "</think>\n\n"  and answers greedily in at most ANSWER_TOKENS
tokens.  The earliest cut whose forced answer is correct is the place where the student had already solved the problem.
This is the forced-stop probe of Section 5, applied during training.

The reference answer only decides whether a forced answer is correct, so the intervention is an oracle-located stop:
a diagnostic, not a method.

Env:
    OPD_FORCED_CUT_EVERY       candidate spacing in tokens (default 1024)
    OPD_FORCED_ANSWER_TOKENS   forced-answer budget (default 128)
"""

from __future__ import annotations

import asyncio
import os
import sys
from uuid import uuid4

import numpy as np

sys.path.insert(0, "$OPD_ROOT/scripts/reward")
from opd_reward import compute_score  # noqa: E402  (same matcher as training rewards and evaluation)

THINK_SUFFIX = "</think>\n\n"


def cut_every() -> int:
    return int(os.environ.get("OPD_FORCED_CUT_EVERY", "1024"))


def answer_tokens() -> int:
    return int(os.environ.get("OPD_FORCED_ANSWER_TOKENS", "128"))


def newline_flags(tokenizer, ids: list[int]) -> np.ndarray:
    """True for tokens whose text ends a line (byte-level BPE renders \\n as 'Ċ')."""
    toks = tokenizer.convert_ids_to_tokens(ids)
    return np.array([t is not None and ("Ċ" in t or "\n" in t) for t in toks], dtype=bool)


def candidate_cuts(ids: list[int], nl: np.ndarray, every: int) -> list[int]:
    """Cut lengths k (keep ids[:k]): for each multiple of `every`, the first line end at or after it."""
    nl_pos = np.flatnonzero(nl)
    cuts = []
    for target in range(every, len(ids), every):
        j = np.searchsorted(nl_pos, target - 1)
        if j < len(nl_pos):
            k = int(nl_pos[j]) + 1
            if k < len(ids) and (not cuts or k > cuts[-1]):
                cuts.append(k)
    return cuts


def is_correct(answer_text: str, gt) -> bool:
    r = compute_score("opd_dapo_math", answer_text, str(gt))
    return float(r["score"] if isinstance(r, dict) else r) >= 1.0


def sampling_params() -> dict:
    return dict(temperature=0.0, top_p=1.0, top_k=-1, max_tokens=answer_tokens(), repetition_penalty=1.0, logprobs=False)


async def find_forced_cuts(llm_client, tokenizer, prompt_ids_list, resp_ids_list, gts, think_id) -> tuple[np.ndarray, dict]:
    """For each row return the earliest cut length whose forced answer is correct, else -1.  Rows that already contain
    </think> are skipped.  All forced answers of a step are sent at once; the load balancer spreads them."""
    suffix = tokenizer(THINK_SUFFIX, add_special_tokens=False)["input_ids"]
    every = cut_every()
    jobs = []  # (row, k, prompt)
    n_unclosed = 0
    for i, (p, r, g) in enumerate(zip(prompt_ids_list, resp_ids_list, gts, strict=True)):
        if g is None or think_id in r:
            continue
        n_unclosed += 1
        for k in candidate_cuts(r, newline_flags(tokenizer, r), every):
            jobs.append((i, k, list(p) + list(r[:k]) + suffix))
    sp = sampling_params()

    async def one(prompt):
        out = await llm_client.generate(uuid4().hex, prompt_ids=prompt, sampling_params=sp)
        return tokenizer.decode(out.token_ids, skip_special_tokens=True)

    texts = await asyncio.gather(*[one(j[2]) for j in jobs])
    best = np.full(len(resp_ids_list), -1, dtype=np.int64)
    n_ok = 0
    for (i, k, _), t in zip(jobs, texts, strict=True):
        if is_correct(t, gts[i]):
            n_ok += 1
            if best[i] < 0 or k < best[i]:
                best[i] = k
    touched = int((best >= 0).sum())
    lens = [len(r) for r in resp_ids_list]
    metrics = {
        "forced_cut/unclosed": float(n_unclosed),
        "forced_cut/candidates": float(len(jobs)),
        "forced_cut/candidates_correct_frac": n_ok / max(len(jobs), 1),
        "forced_cut/rows_solved": float(touched),
        "forced_cut/rows_solved_frac_of_unclosed": touched / max(n_unclosed, 1),
        "forced_cut/cut_at_frac_of_response": float(np.mean([best[i] / lens[i] for i in range(len(best)) if best[i] >= 0]))
        if touched
        else 0.0,
    }
    return best, metrics
