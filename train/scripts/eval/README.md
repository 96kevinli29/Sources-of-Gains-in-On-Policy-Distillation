# 评测（D1–D2 建）

Pre 基线与 teacher@K 的评测是所有指标的分母，在关键路径最前端。
分析侧已就绪：`scripts/analysis/passk.py`（无偏 pass@K、bootstrap CI、噪声地板、迁移）。

待建：
- `gen_passk.py` —— 按 K 序列 {1…256} 采样，AIME26/AMC23 用 n=512；
  记录 `clip_ratio` 与**解析失败率**（与答错分开，base 的格式护栏）。
- `score.py` —— 复用 `scripts/reward/opd_reward.py` 的 boxed 优先打分。
- 温度敏感性：锚点跑 {0.6, 0.8, 1.0}。

生成参数照 EOPD：temperature 1.0、top-p 0.8、max seq 8192（G1 可上调）。
