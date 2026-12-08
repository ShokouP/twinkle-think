# Twinkle-Think

**Where Does Inference Compute Actually Pay Off? Zero-Layer-Loop Thinking Control, Counterfactual Early-Stopping Boundaries, and Post-Hoc Looping Limits on a Frozen 4B Hybrid Linear-Attention Base**

**Yian Wang** · Independent Research · Technical Report, December 2026

📄 **Paper:** [PDF (18 pp.)](paper/twinkle_think_arxiv.pdf) · [LaTeX Source](paper/twinkle_think_arxiv.tex) · [Figure Generator](paper/make_figs.py)
🤗 **Twinkle-Think / Twinkle-Stop Weights:** [Full Merged 4B BF16](https://huggingface.co/Shokou1/Qwen3.5-4B-Twinkle-Think-Merged) · [PEFT LoRA + Lookahead Indexer](https://huggingface.co/Shokou1/Qwen3.5-4B-Twinkle-Think)
🤗 **Stage 1 Companion:** [Stage 1 PEFT & Dual-Clock](https://huggingface.co/Shokou1/Qwen3.5-4B-Twinkle-Stage1) · [Stage 1 Merged 4B](https://huggingface.co/Shokou1/Qwen3.5-4B-Twinkle-Stage1-Merged) · [Interactive Explorer Space](https://huggingface.co/spaces/Shokou1/Twinkle-4B-Stage1-Explorer)
📦 **Collection:** [Twinkle-4B: Qwen3.5-4B Hybrid Recurrence & Pareto Study](https://huggingface.co/collections/Shokou1/twinkle-4b-qwen35-4b-hybrid-recurrence-and-pareto-study-6b160d40f60c9646a513e939)

[![Paper PDF](https://img.shields.io/badge/paper-PDF%20(18p)-1f4e8c.svg)](paper/twinkle_think_arxiv.pdf)
[![Merged 4B](https://img.shields.io/badge/Hugging%20Face-Twinkle--Think--Merged%204B-brightgreen.svg)](https://huggingface.co/Shokou1/Qwen3.5-4B-Twinkle-Think-Merged)
[![PEFT & Indexer](https://img.shields.io/badge/Hugging%20Face-Twinkle--Think%20PEFT-yellow.svg)](https://huggingface.co/Shokou1/Qwen3.5-4B-Twinkle-Think)
[![Collection](https://img.shields.io/badge/Hugging%20Face-Collection-orange.svg)](https://huggingface.co/collections/Shokou1/twinkle-4b-qwen35-4b-hybrid-recurrence-and-pareto-study-6b160d40f60c9646a513e939)
[![Explorer Space](https://img.shields.io/badge/Hugging%20Face-Space-blue.svg)](https://huggingface.co/spaces/Shokou1/Twinkle-4B-Stage1-Explorer)
[![License](https://img.shields.io/badge/license-Apache%202.0%20%2F%20CC--BY--4.0-green.svg)](LICENSE)

---

### Paper-Aligned Repository Map / 与论文完全对齐的分仓库对照

| Paper Name | Stage / Role | Separate Repository | Weights & Verified Blind Performance (`final_blind/`, 136 items) |
|---|---|---|---|
| **`A_LongMix`** (`Twinkle-Stage1`) | Stage 1 single-pass LoRA | [PEFT](https://huggingface.co/Shokou1/Qwen3.5-4B-Twinkle-Stage1) · [Merged 4B](https://huggingface.co/Shokou1/Qwen3.5-4B-Twinkle-Stage1-Merged) | Non-thinking `1.000×`: **8/8** blind 8K/16K strict retrieval, `3.07s`, `84/128` |
| **`Twinkle-Chunk`** (`T2_Fast_Coda128`) | Stage 1 dual-clock slow wave | [`Qwen3.5-4B-Twinkle-Stage1`](https://huggingface.co/Shokou1/Qwen3.5-4B-Twinkle-Stage1) (`dual_clock_t2_fast_coda128/`) | `K=16` Spark + Coda weights (`1.034×` quiet-clock decode, `0` extra KV) |
| **`Twinkle-Think`** (`LandOnly`, 0-train) | Stage 2 zero-train controller | **This Repo** (`controllers/twinkle_shift.py`) | **0 extra weights** on untouched `Qwen/Qwen3.5-4B`: **`2.01×`** blind (`100/128 @ 31.6s`, loops `84→8`) |
| **`RFT_Think_Raw`** (`Twinkle-Think-RFT`) | Stage 2.2 short-trace RFT | [PEFT](https://huggingface.co/Shokou1/Qwen3.5-4B-Twinkle-Think) · [**Merged 4B**](https://huggingface.co/Shokou1/Qwen3.5-4B-Twinkle-Think-Merged) | 77-trace LoRA (`1.000×` merged): **`105/128 @ 46.4s`** (`1.37×` blind) |
| **`S4.1 Replay-Stop`** (`Twinkle-Shut` on RFT) | Stage 4.1 calibrated replay gate | [**Merged 4B**](https://huggingface.co/Shokou1/Qwen3.5-4B-Twinkle-Think-Merged) + `controllers/replay_detector.py` | Same `RFT_Think` weights + frozen `q_dev=0.7469` gate: **`104/128 @ 29.9s` (`2.13×`)** blind, **`0/64`** math false stops |
| **`Lookahead Indexer`** (`S4.2` + `S4.3`) | Stage 4 `Twinkle-Shut` indexer | [`Qwen3.5-4B-Twinkle-Think`](https://huggingface.co/Shokou1/Qwen3.5-4B-Twinkle-Think) (`lookahead_indexer/`) | 2.72M 3-layer Lookahead Indexer (`28.6%→38.7%` 1L, `84.4%` 8L) + `+0.64%` async `side_stream` |

---

<p align="center">
  <img src="assets/fig_final_blind.png" width="96%" alt="One-Shot Blind Pareto Frontier and S4.1 Counterfactual Ledgers"/>
</p>

## Core Thesis / 核心结论

Across four controlled stages and a **pre-registered, one-shot 136-item blind audit** (`final_blind/`, zero hyperparameter edits after unsealing) on a single RTX 5090 Laptop (24 GB, BF16, `Qwen/Qwen3.5-4B`, 32 layers 3:1 Gated DeltaNet + GQA):

1. **Post-hoc vertical depth reuse does not sit on the Pareto frontier (Stage 1):** Dense 2× middle-layer looping (`SLH`, 1.54–1.63× latency) and a chunk-level dual-clock slow wave (`Twinkle-Chunk`, compressed down to `1.034×` quiet-clock decode and `0` extra KV) are both dominated by well-mixed full-layer single-pass LoRA (`A_LongMix`).
2. **Uncontrolled `<think>` repetition is the dominant wall-clock bottleneck (Stage 2–3):** Under a 2048-token thinking cap (`Base_Think (2048)`), **exactly 84/128 (65.6%)** of math and code problems fall into 16-gram repetition loops and **~35%** of thinking tokens are burned post-loop—reproducing identically on both development (`35.4%`) and strictly unseen blind (`35.0%`) splits.
3. **Zero-layer-loop control + calibrated replay stopping strictly dominates `Base_Think (2048)` on unseen blind items:**
   - Zero-training **`Twinkle-Think (LandOnly)`** (`1.000×`/tok, `0` extra KV): **`2.40×` faster** in-sample (`100/128 @ 25.94s`) and **`2.01×` faster** on blind (`100/128 @ 31.62s`, loops `84 → 8`, `p = 0.791`).
   - Short-trace **`RFT_Think_Raw`** (77 WASI-verified traces, 91.7s): **`105/128 @ 46.37s` (`1.37×`)** on blind.
   - **`S4.1 Replay-Stop` (`RFT` + frozen `q_dev = 0.7469`)**: **`104/128 @ 29.85s` (`2.13×` faster, `-53.0%` wall-clock)** on blind—strictly dominating `Base_Think (2048)` (`102/128 @ 63.52s`) in **both accuracy (`+2`) and speed** under a strictly 1-turn, tool-free protocol (**`0/64` false stops on blind math**, `2/64` on blind code).
4. **Sharp negative & decoupling boundaries (Stage 4):**
   - **Long-context early-stopping fails (16K/24K Probe B):** Unconstrained thinking reaches `16–18/24` (beating `A_LongMix` `12/24`), whereas early stopping loses `4–8` items (`SW/CR = 6..8`) because legitimate multi-step ledger re-verification mimics text replay.
   - **Neon-sign formatting illusion in sparse indexing (S4.0 & S4.3):** Zero-training block indexing drops from `100%` (`#10`) on prose needles to `28.6%` (`#338`) on 24.7K homogeneous 920-line agent logs, falsifying zero-training `Shut-Recent` (`+2.6%`). Our trained 2.72M 3-layer `Lookahead Indexer` generalizes zero-shot `8K → 24.7K` (`28.6% → 38.7%` 1L, `84.4%` 8L-union, `#368 → #226`) alongside `+0.64%` async CUDA `side_stream` monitoring (`0` false triggers), yet still falls short of natively pretrained sparse indexers (`>= 85%` 1L).
   - **Honest `A_LongMix` blind audit:** Delivers a perfect **`8/8`** (vs `0/8`) on unseen 8K/16K strict retrieval and `1.80×` conciseness (`3.07s` vs `5.53s`), while short math+code ties `Base_NoThink` (`84 vs 84`, `p = 1.00`).

---

## One-Shot Pre-Registered Blind Results (`final_blind/`, 136 Unseen Items)

Protocol locked in [`results/final_blind_PROTOCOL.md`](results/final_blind_PROTOCOL.md) prior to unsealing.

| Blind Arm (1-turn, tool-free, `1.000×`/tok, `0` extra KV) | Math /64 | Code /64 | Total /128 | 8K/16K Strict | Wall (s) | Speedup | Loops /128 | Post-Loop Waste | Paired vs Base |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Base_NoThink` | 47 | 37 | 84 | 0/8 | 5.53 | 11.5× | 0 | 0.0% | reference |
| `A_LongMix` (Stage 1) | 48 | 36 | 84 | **8/8** | **3.07** | **20.7×** | 0 | 0.0% | `0`, `p=1.00` |
| `Base_Think (2048)` | 59 | 43 | 102 | — | 63.52 | 1.00× | 84 | 34.96% | reference |
| **`Twinkle-Think` (0-train)** | 59 | 41 | **100** | — | **31.62** | **2.01×** | **8** | **0.55%** | `-2`, `p=0.791` |
| **`RFT_Think_Raw`** | **62** | **43** | **105** | — | 46.37 | 1.37× | 57 | 26.44% | `+3`, `p=0.581` |
| **`S4.1 Replay-Stop` (RFT)** | **62** | 42 | **104** | — | **29.85** | **2.13×** | — | — | `+2`, `p=0.804` |

### Blind S4.1 Bit-Exact Counterfactual Ledgers (`q_dev = 0.7469`, `tau==1`: 0 chunks)

| Blind Subset | Continue | Stop | Net | Triggered | False Stops (SW/CR) | Saved by Stop (SR/CW) | Both Right (Mean Saved) | Wall (Cont → Stop) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Blind Math (64)** | 62/64 | **62/64** | **0** | 50/64 | **0** | 0 | **48 (`-20.73s`)** | `47.20s → 30.90s (-34.5%)` |
| **Blind Code (64)** | 43/64 | **42/64** | **-1** | 30/64 | **2** | **1** | **20 (`-35.85s`)** | `45.55s → 28.81s (-36.8%)` |
| **Blind All (128)** | **105/128** | **104/128** | **-1** | 80/128 | **2** | **1** | **68 (`-25.18s`)** | `46.37s → 29.85s (-35.6%)` |

<p align="center">
  <img src="assets/fig_wallclock_pareto.png" width="92%" alt="Development 128-Item Wall-Clock Pareto Frontier"/>
</p>

---

## Repository Structure

```text
.
├── paper/
│   ├── twinkle_think_arxiv.pdf        # Complete 18-page camera-ready PDF
│   ├── twinkle_think_arxiv.tex        # Portable LaTeX source (compiles with pdflatex)
│   ├── make_figs.py                   # Deterministic figure generator
│   └── fig_*.png                      # Embedded high-resolution paper figures
├── controllers/
│   ├── twinkle_shift.py               # Stage 2 zero-train Twinkle-Think live-cache controller
│   ├── replay_detector.py             # Stage 4.1 calibrated 2-block replay detector + bit-exact cache fork
│   ├── side_indexer_detector.py       # Stage 4.2 async CUDA side_stream "rerank"-only detector
│   ├── lookahead_indexer.py           # Stage 4.3 2.72M 3-layer Lookahead Indexer
│   ├── twinkle_chunk.py               # Stage 1 dual-clock T2_Fast wrapper
│   ├── hybrid_loop_wrapper.py         # Stage 1 SLH wrapper
│   └── calibration.json               # Frozen disjoint dev calibration (q_dev = 0.7469 / 0.7188 / 0.9562)
├── tests/                             # Standalone regression tests (CPU + CUDA bit-exact cache fork)
├── results/                           # Frozen verified JSON summaries (Stages 2–4 & final_blind/) + PROTOCOL.md
├── assets/                            # English & Chinese summary charts
├── CITATION.cff
└── LICENSE
```

## Building the Paper Locally

```bash
cd paper
pdflatex twinkle_think_arxiv.tex
pdflatex twinkle_think_arxiv.tex
```

## Citation

See [`CITATION.cff`](CITATION.cff) or use:

```bibtex
@techreport{wang2026twinklethink,
  title={Where Does Inference Compute Actually Pay Off? Zero-Layer-Loop Thinking Control, Counterfactual Early-Stopping Boundaries, and Post-Hoc Looping Limits on a Frozen 4B Hybrid Linear-Attention Base},
  author={Yian Wang},
  institution={Independent Research},
  year={2026},
  month={12},
  url={https://github.com/ShokouP/twinkle-think}
}
```
