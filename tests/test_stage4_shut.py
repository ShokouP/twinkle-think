"""CPU unit tests for Stage 4 (S4.2 SideIndexerDetector & S4.3 2M MultiLayerLookaheadIndexer)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from slh.models.lookahead_indexer import (
    LookaheadIndexerConfig,
    MultiLayerLookaheadIndexer,
    multi_positive_ranking_loss,
)
from slh.models.side_indexer_detector import SideDetectorConfig, SideIndexerDetector


def test_side_indexer_detector():
    cfg = SideDetectorConfig(
        jaccard_thresh=0.85,
        recent_occ_thresh=0.50,
        consec_chunks=2,
        sink_blocks=4,
        local_window_blocks=4,
        recent_region_blocks=32,
        use_cuda_side_stream=False,
    )
    det = SideIndexerDetector(cfg)
    total_blks = 200  # selectable: [4..195], recent region: [168..195]

    # Chunk 1: distant blocks -> initial baseline
    det.submit_chunk_async(torch.arange(10, 26), total_blocks=total_blks)
    assert det.poll_decision(16) is None

    # Chunk 2: staring at SAME distant ledger blocks (high Jaccard=1.0, low recent_occ=0.0) -> MUST NOT trigger!
    det.submit_chunk_async(torch.arange(10, 26), total_blocks=total_blks)
    assert det.poll_decision(32) is None
    assert det.consec_crowded == 0

    # Chunk 3 & 4: locked on RECENT blocks (high Jaccard AND high recent_occ) -> MUST trigger ONLY 'rerank', NEVER 'land'!
    rec_ids = torch.arange(175, 191)
    det.submit_chunk_async(rec_ids, total_blocks=total_blks)
    assert det.poll_decision(48) is None  # 1st time switching to recent -> Jaccard low vs distant!
    det.submit_chunk_async(rec_ids, total_blocks=total_blks)
    assert det.poll_decision(64) is None  # consec = 1
    det.submit_chunk_async(rec_ids, total_blocks=total_blks)
    act = det.poll_decision(80)
    assert act == "rerank", f"Expected 'rerank' (never 'land'), got {act}"
    print("PASS SideIndexerDetector: distant ledger reuse ignored; recent crowding -> 'rerank' only")


def test_lookahead_indexer_params_grads_and_rerank():
    cfg = LookaheadIndexerConfig(hidden_size=2560, n_heads=4, head_dim=16)
    bank = MultiLayerLookaheadIndexer(cfg)
    n_params = bank.num_parameters()
    assert 2_000_000 < n_params < 3_000_000, f"Unexpected param count: {n_params}"
    assert bank.source_layer(3) == 0 and bank.source_layer(31) == 28

    # Tiny dimension fast gradient + salience-gate + Pre-TopK rerank check
    tiny_cfg = LookaheadIndexerConfig(hidden_size=32, gqa_layers=(3,), n_heads=4, head_dim=8, block_size=16, sub_group=4)
    tiny = MultiLayerLookaheadIndexer(tiny_cfg)
    head = tiny.heads["3"]
    torch.manual_seed(0)
    h_seq = torch.randn(1, 256, 32)  # 16 blocks
    h_q = torch.randn(1, 32)
    k_comp = head.compress_keys(h_seq)
    assert k_comp.shape == (1, 4, 16, 4, 8)

    s_raw = head.score_blocks(h_q, k_comp)
    s_shut = head.score_blocks(h_q, k_comp, shut_recent_blocks=4, shut_recent_alpha=5.0)
    assert torch.allclose(s_raw[:, :12], s_shut[:, :12])
    assert torch.allclose(s_raw[:, 12:] - 5.0, s_shut[:, 12:])

    loss = multi_positive_ranking_loss(s_raw[0], pos_indices=[5, 8])
    loss.backward()
    for name, p in head.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0, f"Bad grad: {name}"
    print(f"PASS LookaheadIndexer: 4B params={n_params:,}, shapes, Pre-TopK rerank, and all gradients finite/nonzero")


if __name__ == "__main__":
    test_side_indexer_detector()
    test_lookahead_indexer_params_grads_and_rerank()
    print("ALL STAGE 4 UNIT TESTS PASSED")
