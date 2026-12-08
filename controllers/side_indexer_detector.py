"""Stage 4 (S4.2): Decoupled Side-Stream Indexer-Stat Gate (Attention Rerank ONLY — NEVER Early-Stops Thinking!).

Strictly separated from the text-repetition early-stopping gate (`ReplayCoverageDetector`):
  - Staring at the same KV blocks across consecutive chunks is NORMAL during multi-step ledger/math
    calculation, so Indexer block overlap MUST NEVER trigger `land`!
  - Instead, this side-stream gate reads pre-rerank Top-k block IDs (excluding mandatory sink blocks
    and local window) and computes two metrics on an async CUDA `side_stream`:
      1. `block_jaccard`: overlap |T_m ∩ T_{m-1}| / |T_m ∪ T_{m-1}| across consecutive chunks
      2. `recent_occ`: fraction of selectable Top-k slots occupied by recent blocks
  - Only when BOTH exceed calibrated thresholds for `consec_chunks` consecutive chunks does it emit
    `"rerank"` to lightly downweight recent blocks before the next Top-k selection.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class SideDetectorConfig:
    jaccard_thresh: float = 0.85
    recent_occ_thresh: float = 0.55
    consec_chunks: int = 2
    sink_blocks: int = 4
    local_window_blocks: int = 4
    recent_region_blocks: int = 128  # 2048 tokens / 16
    chunk_size: int = 16
    use_cuda_side_stream: bool = True


class SideIndexerDetector:
    """Asynchronous side-stream attention-adjustment gate fed exclusively by pre-rerank Indexer Top-k IDs."""

    def __init__(self, cfg: SideDetectorConfig, device: Optional[torch.device] = None):
        self.cfg = cfg
        self.device = device or torch.device("cpu")
        self.side_stream: Optional[torch.cuda.Stream] = None
        if cfg.use_cuda_side_stream and self.device.type == "cuda" and torch.cuda.is_available():
            self.side_stream = torch.cuda.Stream(device=self.device)

        self._prev_sel: Optional[torch.Tensor] = None
        self._pending_metrics: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        self._pending_event: Optional[torch.cuda.Event] = None
        self.consec_crowded: int = 0
        self.history: list[dict] = []

    def reset(self):
        self._prev_sel = None
        self._pending_metrics = None
        self._pending_event = None
        self.consec_crowded = 0
        self.history.clear()

    def _filter_selectable(self, topk_ids: torch.Tensor, total_blocks: int) -> torch.Tensor:
        """Exclude mandatory sink blocks [0..sink-1] and mandatory local window [total-local..total-1]."""
        lo = self.cfg.sink_blocks
        hi = max(lo, total_blocks - self.cfg.local_window_blocks)
        mask = (topk_ids >= lo) & (topk_ids < hi)
        sel = topk_ids[mask]
        return sel

    def _compute_metrics(self, prev_sel: torch.Tensor, cur_sel: torch.Tensor, total_blocks: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Pure tensor ops (zero CPU sync) returning (jaccard_scalar, recent_occ_scalar)."""
        if cur_sel.numel() == 0 or prev_sel.numel() == 0:
            z = torch.zeros((), device=cur_sel.device, dtype=torch.float32)
            return z, z
        matches = (cur_sel.unsqueeze(1) == prev_sel.unsqueeze(0)).any(dim=1).float().sum()
        union = (float(cur_sel.numel() + prev_sel.numel()) - matches).clamp_min(1.0)
        jaccard = matches / union

        rec_start = max(self.cfg.sink_blocks, total_blocks - self.cfg.recent_region_blocks)
        rec_occ = (cur_sel >= rec_start).float().mean()
        return jaccard, rec_occ

    def submit_chunk_async(self, topk_ids: torch.Tensor, total_blocks: int) -> None:
        """Launch Indexer crowding computation on side_stream (non-blocking w.r.t. main stream)."""
        raw_ids = topk_ids.detach().view(-1)
        cur_sel = self._filter_selectable(raw_ids, total_blocks)
        if self._prev_sel is None:
            self._prev_sel = cur_sel
            return

        prev_sel = self._prev_sel
        self._prev_sel = cur_sel

        if self.side_stream is not None:
            main_ev = torch.cuda.Event()
            main_ev.record(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(self.side_stream):
                self.side_stream.wait_event(main_ev)
                jacc, rocc = self._compute_metrics(prev_sel, cur_sel, total_blocks)
                done_ev = torch.cuda.Event()
                done_ev.record(self.side_stream)
            self._pending_metrics = (jacc, rocc)
            self._pending_event = done_ev
        else:
            jacc, rocc = self._compute_metrics(prev_sel, cur_sel, total_blocks)
            self._pending_metrics = (jacc, rocc)
            self._pending_event = None

    def poll_decision(self, think_pos: int) -> Optional[str]:
        """Consume previous side-stream result. Returns ONLY None or 'rerank' (NEVER 'land'!)."""
        if self._pending_metrics is None:
            return None
        if self._pending_event is not None:
            self._pending_event.synchronize()
        jacc_t, rocc_t = self._pending_metrics
        self._pending_metrics = None
        self._pending_event = None

        jacc = float(jacc_t.item())
        rocc = float(rocc_t.item())
        crowded = (jacc >= self.cfg.jaccard_thresh) and (rocc >= self.cfg.recent_occ_thresh)
        if crowded:
            self.consec_crowded += 1
        else:
            self.consec_crowded = 0

        self.history.append(
            dict(pos=think_pos, jaccard=round(jacc, 4), recent_occ=round(rocc, 4), consec=self.consec_crowded)
        )
        if self.consec_crowded >= self.cfg.consec_chunks:
            return "rerank"
        return None
