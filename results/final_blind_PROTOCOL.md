# 最终盲测预先登记协议（`final_blind/` 一次性解封）

- **日期与授权**：2026-12-07 23:22，用户已明确授权一次性解封 `slh/artifacts/final_blind/` 执行完整 5 组盲测，并将真实盲测结果写入最终论文。
- **不可变红线**：
  1. 严格只读 `slh/artifacts/final_blind/sealed.jsonl` 与 `manifest.json`（启动前校验 SHA-256），绝不修改原始封存文件；
  2. 所有预测与汇总仅写入新建子目录 `slh/artifacts/final_blind/eval_stage1_4/`；
  3. **零调参 / 一次性原则**：任何模型权重、提示词模板、检测器阈值（`cos_thresh=0.985`, `min_think=160`, 冻结 `calibration.json` 中 `q_dev=0.7469`）均沿用既有冻结配置，盲测产出后绝不回改配置或二次挑数。

---

## 1. 盲测集构成（来自 `slh/final_panel.py`，与所有训练/开发/评测集严格无交集）

- **数学（64 题）**：GSM8K 测试集未见子集（题干归一化去重，与 `train`/`test`/`eval_frozen`/`feedback_v1`/`distill_v1` 严格零重叠）。
- **代码（64 题）**：MBPP 未见子集（AST 签名去重 + 3 条以上隐藏测试验证通过，WASI Python 沙盒判分）。
- **长文检索（8 篇，4 篇 8K + 4 篇 16K）**：4 本全新 Gutenberg 书籍（`chesterton-ball`、`milton-paradise`、`whitman-leaves`、`austen-sense`），记录严格格式分（`strict`）与数值按序诊断分（`ordered`）。
- 合计 **136 题**（非思考组跑全 136 题；思考组跑 128 题数学 + 代码）。

---

## 2. 预先锁定的 5 组评测矩阵（1× RTX 5090 Laptop 24 GB，BF16，贪心解码）

| 组别 | 权重与架构 | 评测范围 | 生成预算 | 单 token 速度 / 额外 KV |
|---|---|---|---|---|
| **Arm 1 · `Base_NoThink`** | 原版 `Qwen3.5-4B`（非思考） | 136 题（64M+64C+8R） | 224 / 256 / 64 | `1.000×` / `0 B` |
| **Arm 2 · `A_LongMix`** | Stage 1 冠军（全 32 层 `r=8` LoRA 合并） | 136 题（64M+64C+8R） | 224 / 256 / 64 | `1.000×` / `0 B` |
| **Arm 3 · `Twinkle_LandOnly`** | 原版 `Qwen3.5-4B` + Stage 2 零训练控制器（`LandOnly`） | 128 题（64M+64C） | `think_budget=2048, reserve_ans=256` | `1.000×` / `0 B` |
| **Arm 4 · `Base_Think_2048`** | 原版 `Qwen3.5-4B`（思考模式，固定 2048 预算 + 软着陆） | 128 题（64M+64C） | `think_budget=2048, reserve_ans=256` | `1.000×` / `0 B` |
| **Arm 5 · `RFT_Think`（单分叉）** | S2.2 `RFT_Think` 合并权重 + S4.1 同前缀单分叉（冻结 `q_dev=0.7469`） | 128 题（64M+64C） | `think_budget=2048, reserve_ans=256` | `1.000×` / `0 B` |

> 说明：Arm 5 通过同前缀活体缓存逐位等价单分叉，在单次运行内同时给出 **无早停 `RFT_Think_Raw`（`Continue` 分支）** 与 **两块同段重播早停 `S4.1_ReplayStop`（`Stop` 分支）** 在全部 128 道盲测题上的精确配对反事实账本。

---

## 3. 预先登记的假设与成败标准（在读取任何盲测题之前写定）

- **H1（Stage 1 盲测泛化）**：`A_LongMix` 在盲测 128 题总分与 8K/16K 严格检索上均超过 `Base_NoThink`（`1.000×` 延迟）。
- **H2（`Twinkle-Think` 零训练控制器泛化）**：在盲测 128 题上，`Twinkle_LandOnly` 相对 `Base_Think_2048` 端到端墙钟提速 **`≥ 1.80×`**，循环题数大幅下降，且净分差 **`≥ -5` 题**（无论是否通过，均如实报告精确双侧 McNemar $p$ 与 20,000 次 bootstrap 95% 置信区间）。
- **H3（`RFT_Think_Raw` 支配性与 S4.1 盲测反事实）**：`RFT_Think_Raw` 在盲测 128 题上总分不低于 `Base_Think_2048` 且平均墙钟更短；`S4.1_ReplayStop` 在盲测 64 道代码题上墙钟降幅 **`≥ 30%`** 且停错续对 **`≤ 4` 题**。

无论结果正向、负向或持平，均原样写入 `specs/final-blind/RESULTS.md`、`slh/实验核算.md` 与 `report/latex/twinkle_think_arxiv.tex`。
