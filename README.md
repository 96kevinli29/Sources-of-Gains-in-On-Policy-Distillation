# On the Sources of Gains in On-Policy Distillation

[Interactive results](https://seafill.info/opd/) · [Paper PDF](https://seafill.info/opd/paper.pdf) · [arXiv record](https://arxiv.org/abs/2609.37326) · [BibTeX](https://seafill.info/opd/citation.bib)

Hongyang Li, Yiming Zhu, Xiao Li, Caesar Wu, Said Mammar, Pascal Bouvry

**Where do gains come from?** Across 14 mathematics comparisons, problems solved at least once before distillation account for 80.1–100% of the net pass@1 gain. Coverage can increase, decrease or stay fixed. Longer responses and more attempts can change which checkpoint performs better.

## Public checkpoints

Thinking mode only. Each row links the initial SFT model and its distilled counterpart on Hugging Face.

| Student | SFT solutions | Teacher | Before | After |
|---|---|---|---|---|
| 0.6B | Qwen3-8B | 8B | [SFT](https://huggingface.co/96kevinli29/Qwen3-0.6B-Qwen3-8B-SFT) | [OPD](https://huggingface.co/96kevinli29/Qwen3-0.6B-Qwen3-8B-OPD-Distill-TeacherSFT) |
| 0.6B | DeepSeek-R1 | 8B | [SFT](https://huggingface.co/96kevinli29/Qwen3-0.6B-R1-SFT) | [OPD](https://huggingface.co/96kevinli29/Qwen3-0.6B-Qwen3-8B-OPD-Distill) |
| 1.7B | Qwen3-8B | 8B | [SFT](https://huggingface.co/96kevinli29/Qwen3-1.7B-Qwen3-8B-SFT) | [OPD](https://huggingface.co/96kevinli29/Qwen3-1.7B-Qwen3-8B-OPD-Distill-TeacherSFT) |
| 1.7B | DeepSeek-R1 | 8B | [SFT](https://huggingface.co/96kevinli29/Qwen3-1.7B-R1-SFT) | [OPD](https://huggingface.co/96kevinli29/Qwen3-1.7B-Qwen3-8B-OPD-Distill) |
| 4B | Qwen3-8B | 8B | [SFT](https://huggingface.co/96kevinli29/Qwen3-4B-Qwen3-8B-SFT) | [OPD](https://huggingface.co/96kevinli29/Qwen3-4B-Qwen3-8B-OPD-Distill-TeacherSFT) |
| 4B | DeepSeek-R1 | 8B | [SFT](https://huggingface.co/96kevinli29/Qwen3-4B-R1-SFT) | [OPD](https://huggingface.co/96kevinli29/Qwen3-4B-Qwen3-8B-OPD-Distill) |
| 1.7B | Qwen3-8B | 4B | [SFT](https://huggingface.co/96kevinli29/Qwen3-1.7B-Qwen3-8B-SFT) | [OPD](https://huggingface.co/96kevinli29/Qwen3-1.7B-Qwen3-4B-OPD-Distill) |

## Reproduce the main analyses

Use Python 3.11 or 3.12, GNU Make and TeX Live with `kpsewhich` and TeX Gyre fonts. No GPU or model download is needed for this check.

```bash
git clone https://github.com/96kevinli29/Sources-of-Gains-in-On-Policy-Distillation.git
cd Sources-of-Gains-in-On-Policy-Distillation
python -m pip install -r requirements.txt
make verify PY=python
```

The check regenerates eleven tables, two CSVs and two figures in `generated/`. It compares table numbers, both CSVs and figure text with the supplied reference results. The reference TeX files are table fragments. See the [paper](https://seafill.info/opd/paper.pdf) for full typesetting.

| Question | Entry point |
| --- | --- |
| Which problems contribute to pass@1? | [Gain decomposition](code_rev/gain_decomposition.py) |
| How uncertain are the estimated gains? | [Paired bootstrap](code_rev/paired_intervals.py) |
| Does reasoning closure decline at a longer training limit? | [Seven-step comparison](code_rev/closure_budget.py) · [Closure indicators](data/tables/closure_budget.csv) |
| What if we change the sampling protocol or teacher? | [Robustness checks](code_rev/robustness_tables.py) |
| How do attempts and token limits interact? | [Budget figure](code_rev/paired_budgets.py) · [Scores](data/tables/paired_budgets.csv) |
| Do different SFT starts lead to the same solved set? | [Initialization figure](code_rev/paired_converge.py) |

## Scope and data

The optional [overlap screen](code_rev/overlap.py) requires PyArrow and the prepared training and evaluation files under `datasets/`. Run `make overlap` after preparing those files. The longer rollout probe covers seven steps with different prompt batches across runs.

- [Compact scores](data/tables/rev_samples.csv.gz) contain ordered outcomes, without response text. The main mathematics decomposition uses 32 attempts per GSM8K problem and 48 per AMC23 or AIME 2026 problem. The [extended coverage file](data/tables/paired_coverage120.csv) uses targeted sampling up to 120 attempts. It is not a uniform 120-sample estimate.
- [Run inventory](data/runs.csv), [training configs](train/configs), [scripts](train/scripts) and [verl changes](train/verl) document training and evaluation. Adapt cluster paths, environments and scheduler settings before use. The historical control run uses DeepSeek-R1 solutions.
- [Data preparation](train/scripts/data) covers DAPO, OpenR1-Math, teacher generation and evaluation tasks. Obtain upstream datasets and models under their respective terms. Raw prompts, model weights, generation text and job logs are excluded.
- See Appendix E for the reconstruction protocol. The stricter BBH completion check and training probes require additional records. Older analysis utilities outside the verification target can require additional dependencies.
