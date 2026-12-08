"""Stage 4 (S4.3): Lightweight 2M 3-Layer Lookahead Block-Sparse Indexer for Homogeneous Long Logs.

Architecture (~2.68M total params across all 8 GQA layers of Qwen3.5-4B, 100% frozen 4B backbone):
  - For each GQA layer l in (3, 7, 11, 15, 19, 23, 27, 31), reads hidden states from Layer l - 3
    (3 full GDN layers ahead -> natural lookahead window!).
  - Independent narrow projections: W_q, W_k (D -> n_heads * d_idx, default 4 * 16 = 64 dims) +
    per-token salience gate W_gate (D -> n_heads) so entity tokens (e.g. `REG_07`) dominate each
    4-token sub-block instead of being washed out by naive uniform mean pooling.
  - Exp-free block scoring: dot(q_idx, k_comp) -> max over 4 compressed sub-keys per 16-token block ->
    mean across n_heads.
  - Optional Pre-TopK recent-block downweighting (`shut_recent_alpha`) strictly inside Indexer scoring
    (never alters MoE router structure or active expert count).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

GQA_LAYERS_4B = (3, 7, 11, 15, 19, 23, 27, 31)


@dataclass
class LookaheadIndexerConfig:
    hidden_size: int = 2560
    gqa_layers: tuple[int, ...] = GQA_LAYERS_4B
    lookahead_gap: int = 3
    n_heads: int = 4
    head_dim: int = 16
    block_size: int = 16
    sub_group: int = 4  # 4x key compression: 4 compressed keys per 16-token block


class SingleLayerLookaheadIndexer(nn.Module):
    """Salience-gated 4x-compressed exp-free block Indexer for one GQA layer."""

    def __init__(self, hidden_size: int, n_heads: int = 4, head_dim: int = 16, block_size: int = 16, sub_group: int = 4):
        super().__init__()
        self.hidden_size = hidden_size
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.block_size = block_size
        self.sub_group = sub_group
        self.scale = head_dim ** -0.5

        self.norm = nn.RMSNorm(hidden_size, eps=1e-6)
        self.q_proj = nn.Linear(hidden_size, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, n_heads * head_dim, bias=False)
        self.salience_gate = nn.Linear(hidden_size, n_heads, bias=True)
        self.logit_scale = nn.Parameter(torch.tensor(8.0))
        nn.init.zeros_(self.salience_gate.weight)
        nn.init.zeros_(self.salience_gate.bias)

    def compress_keys(self, h_seq: torch.Tensor) -> torch.Tensor:
        """Compress sequence hidden states `[B, L, D]` into `[B, H, n_blocks, block_size//sub_group, d]`."""
        B, L, D = h_seq.shape
        n_blk = (L + self.block_size - 1) // self.block_size
        pad = n_blk * self.block_size - L
        hn = self.norm(h_seq)
        k = self.k_proj(hn).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)  # [B, H, L, d]
        k = F.normalize(k.float(), dim=-1).to(h_seq.dtype)
        g = self.salience_gate(hn).transpose(1, 2)                                   # [B, H, L]

        if pad > 0:
            k = F.pad(k, (0, 0, 0, pad), value=0.0)
            g = F.pad(g, (0, pad), value=-1e4)

        n_sub = self.block_size // self.sub_group
        k = k.view(B, self.n_heads, n_blk, n_sub, self.sub_group, self.head_dim)
        g = g.view(B, self.n_heads, n_blk, n_sub, self.sub_group)
        w = F.softmax(g.float(), dim=-1).to(k.dtype)  # [B, H, n_blk, n_sub, sub_group]
        # Salience-weighted 4x compression, L2-normalized so dot-products remain strictly bounded!
        k_comp = F.normalize((k * w.unsqueeze(-1)).sum(dim=-2).float(), dim=-1).to(k.dtype)
        return k_comp

    def score_blocks(
        self,
        h_query: torch.Tensor,
        k_comp: torch.Tensor,
        shut_recent_blocks: int = 0,
        shut_recent_alpha: float = 0.0,
        sink_blocks: int = 4,
    ) -> torch.Tensor:
        """Score all blocks for query `[B, D]` against compressed keys `[B, H, n_blk, n_sub, d]` -> `[B, n_blk]`."""
        B = h_query.size(0)
        q = self.q_proj(self.norm(h_query)).view(B, self.n_heads, self.head_dim)  # [B, H, d]
        q = F.normalize(q.float(), dim=-1)
        scale = self.logit_scale.float().clamp(1.0, 20.0)
        # Bounded exp-free cosine dot product -> max over sub-keys inside each 16-tok block -> mean across heads
        logits = torch.einsum("bhd,bhnsd->bhns", q, k_comp.float()) * scale
        blk_scores = logits.max(dim=-1).values.mean(dim=1)  # [B, n_blk]

        if shut_recent_blocks > 0 and shut_recent_alpha > 0.0:
            n_blk = blk_scores.size(1)
            r_start = max(sink_blocks, n_blk - shut_recent_blocks)
            if r_start < n_blk:
                blk_scores = blk_scores.clone()
                blk_scores[:, r_start:] = blk_scores[:, r_start:] - shut_recent_alpha
        return blk_scores


class MultiLayerLookaheadIndexer(nn.Module):
    """Bank of lightweight 3-layer lookahead Indexers for all 8 GQA layers of Qwen3.5-4B."""

    def __init__(self, cfg: LookaheadIndexerConfig):
        super().__init__()
        self.cfg = cfg
        self.heads = nn.ModuleDict(
            {
                str(l_idx): SingleLayerLookaheadIndexer(
                    cfg.hidden_size, cfg.n_heads, cfg.head_dim, cfg.block_size, cfg.sub_group
                )
                for l_idx in cfg.gqa_layers
            }
        )

    def source_layer(self, gqa_layer: int) -> int:
        return max(0, gqa_layer - self.cfg.lookahead_gap)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def multi_positive_ranking_loss(
    scores_1d: torch.Tensor,
    pos_indices: list[int],
    sink_blocks: int = 4,
    margin: float = 1.5,
    temp: float = 0.5,
) -> torch.Tensor:
    """Multi-positive contrastive InfoNCE + hard-negative margin loss for needle block ranking."""
    n_blk = scores_1d.numel()
    pos_mask = torch.zeros(n_blk, dtype=torch.bool, device=scores_1d.device)
    for idx in pos_indices:
        if 0 <= idx < n_blk:
            pos_mask[idx] = True
        if 0 <= idx + 1 < n_blk:
            pos_mask[idx + 1] = True
    # Exclude sink blocks from hard negatives
    neg_mask = ~pos_mask
    neg_mask[:sink_blocks] = False

    if not pos_mask.any() or not neg_mask.any():
        return scores_1d.sum() * 0.0

    pos_scores = scores_1d[pos_mask]
    neg_scores = scores_1d[neg_mask]

    # 1. InfoNCE against top-256 hardest negatives (focuses gradient on lookalike distant logs!)
    k_hard = min(256, neg_scores.numel())
    hard_neg = torch.topk(neg_scores, k_hard).values
    scaled_pos = pos_scores / temp
    scaled_neg = hard_neg / temp
    # For each positive p: -log(exp(p) / (exp(p) + sum(exp(hard_neg))))
    neg_lse = torch.logsumexp(scaled_neg, dim=0)
    nce = F.softplus(neg_lse - scaled_pos).mean()

    # 2. Pairwise top-16 hard-negative margin term for crisp separation
    top_neg = hard_neg[: min(16, k_hard)]
    hinge = F.relu(margin - (pos_scores.unsqueeze(1) - top_neg.unsqueeze(0))).mean()
    return nce + 0.5 * hinge
