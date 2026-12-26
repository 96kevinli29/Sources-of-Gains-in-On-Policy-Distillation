"""Stop demonstration for on-policy distillation (diagnostic intervention, 2026-11-07).

Question it answers (Reviewer dXGb): if a stop signal is supplied where the student has already solved the problem, does
thinking-mode on-policy distillation still lose stopping?  Plain OPD cannot supply one: the advantage only acts on tokens
the student sampled, and a response that runs on contains no `</think>` to reinforce.

Where: forced_cut.py marks, for each response that did not close its reasoning, the earliest line end at which a forced
answer (`</think>` appended, greedy answer) is correct; the trainer stores it as non-tensor "stop_demo_cut" (-1 if none).
What, with mode="stop": the response is cut there, `</think>` is placed as the next token, and that single token later
receives a fixed advantage (OPD_STOP_ADV, default +1, the clip bound of the per-token distillation advantage).  The kept
prefix receives the usual distillation signal.  With mode="truncate" the response is cut at the same place but no
`</think>` is added: the control that removes the run-on tail without supplying a stop.

The reference answer only decides whether a forced answer is correct, so the stop is oracle-located: a diagnostic, not a
method.

Env:
    OPD_STOP_DEMO   off | stop | truncate      (default off)
    OPD_STOP_ADV    advantage on the inserted </think> token (default 1.0)
"""

from __future__ import annotations

import os

import numpy as np
import torch


def stop_demo_mode() -> str:
    m = os.environ.get("OPD_STOP_DEMO", "off").strip().lower()
    assert m in ("off", "stop", "truncate"), f"OPD_STOP_DEMO must be off|stop|truncate, got {m!r}"
    return m


def stop_demo_adv() -> float:
    return float(os.environ.get("OPD_STOP_ADV", "1.0"))


def apply_stop_demo(batch, tokenizer, mode: str) -> dict:
    """Modify `batch` (DataProto, left-padded prompts | right-padded responses) in place, using the cut lengths in
    batch.non_tensor_batch["stop_demo_cut"].

    Adds batch.batch["stop_demo_mask"] (bsz, resp_len) float: the advantage at the inserted </think> position, 0
    elsewhere; the loss reads the value from this tensor, so workers need no env var.
    Adds non-tensor "stop_demo_pos" (int, -1 if untouched) and "stop_demo_orig" (original response text or "") so that
    rollout dumps keep the student's own output.
    """
    B = batch.batch
    responses, prompts = B["responses"], B["prompts"]
    bsz, R = responses.shape
    P = prompts.shape[1]
    think_id = tokenizer.convert_tokens_to_ids("</think>")
    assert isinstance(think_id, int) and think_id != tokenizer.unk_token_id, "tokenizer has no </think> token"
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    adv = stop_demo_adv()
    assert adv != 0, "OPD_STOP_ADV must be nonzero (0 marks untouched positions); use OPD_STOP_DEMO=truncate as control"
    cuts = batch.non_tensor_batch["stop_demo_cut"]

    attn = B["attention_mask"]
    stop_mask = torch.zeros((bsz, R), dtype=torch.float32)
    pos = np.full(bsz, -1, dtype=np.int64)
    orig = np.array([""] * bsz, dtype=object)
    cut_frac = []

    for i in range(bsz):
        k = int(cuts[i])
        L0 = int(attn[i, P:].sum())
        if k < 0 or k >= L0 or (mode == "stop" and k + 1 > R):
            continue
        orig[i] = tokenizer.decode(responses[i, :L0].tolist(), skip_special_tokens=False)
        L = k + 1 if mode == "stop" else k  # new response length
        if mode == "stop":
            responses[i, k] = think_id
            B["input_ids"][i, P + k] = think_id
            stop_mask[i, k] = adv
        responses[i, L:] = pad_id
        B["input_ids"][i, P + L:] = pad_id
        attn[i, P:P + L] = 1
        attn[i, P + L:] = 0
        B["response_mask"][i, :L] = 1  # every kept position is a model-sampled token, or the inserted stop
        B["response_mask"][i, L:] = 0
        if "rollout_log_probs" in B.keys():
            B["rollout_log_probs"][i, k:] = 0.0
        for key in ("teacher_logprobs", "teacher_ids"):  # full-sequence width P + R
            if key in B.keys():
                B[key][i, P + k:] = 0
        pos[i] = k
        cut_frac.append(k / max(L0, 1))

    B["stop_demo_mask"] = stop_mask.to(responses.device)
    batch.non_tensor_batch["stop_demo_pos"] = pos
    batch.non_tensor_batch["stop_demo_orig"] = orig
    return {
        "stop_demo/touched": float(len(cut_frac)),
        "stop_demo/cut_at_frac_of_response": float(np.mean(cut_frac)) if cut_frac else 0.0,
    }
