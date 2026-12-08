"""Stage 4 (S4.1): Repetition-Coverage (R) Early-Stopping Gate with Empirical-Bayes Adaptive Frozen Threshold.

Strictly decoupled from Indexer attention adjustments — governs ONLY when to stop `<think>`:
  - Every `chunk_size=16` new `<think>` tokens, computes repetition coverage `R in [0, 1]`:
    fraction of positions in the 16-token chunk covered by any `gram_len=8` span that appeared in
    the previous `history_window=512` generated `<think>` tokens (overlapping positions counted once).
  - First-time quotation of any 8-gram from the ENTIRE prompt is exempted (2nd+ echo counts normally).
  - Adaptive threshold: `tau = (prior_n * q_dev + m * q_hist) / (prior_n + m)` where `q_hist` is the
    `quantile` (0.95) of the last `<= max_hist_chunks` (32) normal chunks' `R`. Cold start (`m=0`) uses `q_dev`.
  - Freezes `tau` on the first `R > tau` crossing; gives 1 extra chunk. Lands ONLY if the immediately
    following chunk ALSO has `R > frozen_tau` AND aligns contiguously (`delta == chunk_size +- align_tol`)
    to the same historical segment. If not aligned or `R <= frozen_tau`, UNFREEZES `tau` and continues.
  - Explicitly counts chunks where `tau >= 1.0` (strict `R > tau` impossible).
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Optional

import torch


@dataclass
class ReplayDetectorConfig:
    chunk_size: int = 16
    gram_len: int = 8
    history_window: int = 512
    quantile: float = 0.95
    prior_n: int = 32
    max_hist_chunks: int = 32
    align_tol: int = 4
    min_think_tokens: int = 64  # require at least 4 chunks before confirming 2-block replay
    q_dev: float = 0.50

    def config_hash(self) -> str:
        raw = json.dumps(asdict(self), sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]


def linear_quantile(vals: list[float], q: float) -> float:
    """Exact linear-interpolation quantile matching numpy/torch quantile(method='linear')."""
    if not vals:
        return 0.0
    s = sorted(vals)
    if len(s) == 1:
        return float(s[0])
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return float(s[lo] + frac * (s[hi] - s[lo]))


def clone_live_cache(cache):
    """Bit-exact clone of a Transformers DynamicCache (clones all GQA KV & GDN conv/recurrent tensors)."""
    if cache is None:
        return None
    cloned = copy.copy(cache)
    new_layers = []
    for layer in cache.layers:
        lc = copy.copy(layer)
        for attr, val in list(vars(layer).items()):
            if isinstance(val, torch.Tensor):
                setattr(lc, attr, val.clone())
            elif isinstance(val, list):
                setattr(lc, attr, [x.clone() if isinstance(x, torch.Tensor) else copy.deepcopy(x) for x in val])
        new_layers.append(lc)
    cloned.layers = new_layers
    return cloned


class ReplayCoverageDetector:
    """Online 16-token-block repetition coverage detector with adaptive frozen threshold & 2-block replay alignment."""

    def __init__(self, cfg: ReplayDetectorConfig, prompt_ids: Optional[list[int]] = None):
        self.cfg = cfg
        self.tokens: list[int] = []
        self.prompt_8grams: set[tuple[int, ...]] = set()
        self.used_prompt_8grams: set[tuple[int, ...]] = set()
        if prompt_ids and len(prompt_ids) >= cfg.gram_len:
            g = cfg.gram_len
            for i in range(len(prompt_ids) - g + 1):
                self.prompt_8grams.add(tuple(prompt_ids[i : i + g]))

        # Index of generated 8-grams -> list of start positions in `self.tokens` (fast O(1) lookup!)
        self._gen_index: dict[tuple[int, ...], list[int]] = {}
        self.normal_hist: list[float] = []
        self.frozen_tau: Optional[float] = None
        self.pending: Optional[dict] = None
        self.tau_eq_one_chunks: int = 0
        self.unfreeze_count: int = 0
        self.chunk_log: list[dict] = []
        self.first_trigger: Optional[dict] = None

    def _current_tau(self) -> float:
        if self.frozen_tau is not None:
            return self.frozen_tau
        m = len(self.normal_hist)
        if m == 0:
            return float(self.cfg.q_dev)
        q_hist = linear_quantile(self.normal_hist, self.cfg.quantile)
        p = float(self.cfg.prior_n)
        return (p * float(self.cfg.q_dev) + m * q_hist) / (p + m)

    def _index_range(self, start: int, end: int) -> None:
        """Add generated 8-grams starting in `[start, end)` into `self._gen_index`."""
        g = self.cfg.gram_len
        n = len(self.tokens)
        hi = min(end, n - g + 1)
        for pos in range(max(0, start), hi):
            gram = tuple(self.tokens[pos : pos + g])
            lst = self._gen_index.get(gram)
            if lst is None:
                self._gen_index[gram] = [pos]
            else:
                lst.append(pos)

    def _eval_block(self, blk_start: int) -> tuple[float, dict[int, int]]:
        """Evaluate coverage `R` and candidate historical block-start offsets `{hist_blk_start: covered_count}`."""
        c = self.cfg.chunk_size
        g = self.cfg.gram_len
        win_lo = max(0, blk_start - self.cfg.history_window)
        covered = [False] * c
        # Map candidate historical block-start offset (h - j) -> bitmask of covered positions in [0..c-1]
        offset_masks: dict[int, int] = {}

        for j in range(c - g + 1):
            gram = tuple(self.tokens[blk_start + j : blk_start + j + g])
            # First-time quotation of any prompt 8-gram is exempted
            if gram in self.prompt_8grams and gram not in self.used_prompt_8grams:
                self.used_prompt_8grams.add(gram)
                continue

            hist_positions = self._gen_index.get(gram)
            if not hist_positions:
                continue

            # Keep only occurrences strictly inside preceding `[win_lo, blk_start - g]` (non-overlapping with current block!)
            valid_h = [h for h in hist_positions if win_lo <= h <= blk_start - g]
            if not valid_h:
                continue

            for p in range(j, j + g):
                covered[p] = True
            span_mask = ((1 << g) - 1) << j
            for h in valid_h:
                off = h - j
                offset_masks[off] = offset_masks.get(off, 0) | span_mask

        R = sum(covered) / float(c)
        offset_counts = {off: mask.bit_count() for off, mask in offset_masks.items()}
        return R, offset_counts

    def observe_token(self, tok_id: int) -> Optional[dict]:
        """Observe one `<think>` token. At every 16-token boundary returns trigger dict if confirmed, else None."""
        self.tokens.append(tok_id)
        n = len(self.tokens)
        c = self.cfg.chunk_size
        if n % c != 0:
            return None

        blk_start = n - c
        R, offset_counts = self._eval_block(blk_start)
        tau = self._current_tau()
        if tau >= 1.0 - 1e-9:
            self.tau_eq_one_chunks += 1

        # Add newly completed block's 8-grams into history index AFTER evaluating this block
        # Include cross-boundary grams ending inside this block (starting at blk_start - g + 1 .. blk_start + c - g)
        self._index_range(blk_start - self.cfg.gram_len + 1, n - self.cfg.gram_len + 1)

        best_hist = max(offset_counts, key=lambda k: (offset_counts[k], k)) if offset_counts else -1
        crossed = R > tau

        rec = dict(
            pos=n,
            R=round(R, 4),
            tau=round(tau, 4),
            frozen=(self.frozen_tau is not None),
            crossed=bool(crossed),
            best_hist=int(best_hist),
        )
        self.chunk_log.append(rec)

        if n < self.cfg.min_think_tokens:
            if not crossed:
                self.normal_hist.append(R)
                if len(self.normal_hist) > self.cfg.max_hist_chunks:
                    self.normal_hist.pop(0)
            return None

        if self.pending is None:
            if crossed:
                # 1st crossing: freeze tau and give 1 more block
                self.frozen_tau = tau
                self.pending = dict(
                    pos=n,
                    R=R,
                    tau=tau,
                    offsets=offset_counts,
                    best_hist=best_hist,
                )
            else:
                self.normal_hist.append(R)
                if len(self.normal_hist) > self.cfg.max_hist_chunks:
                    self.normal_hist.pop(0)
            return None

        # We have a pending 1st crossing from the immediately preceding block
        aligned_pair = None
        if crossed and offset_counts and self.pending["offsets"]:
            best_score = -1
            for s1, c1 in self.pending["offsets"].items():
                for s2, c2 in offset_counts.items():
                    delta = s2 - s1
                    if abs(delta - c) <= self.cfg.align_tol:
                        sc = c1 + c2
                        if sc > best_score:
                            best_score = sc
                            aligned_pair = (s1, s2, delta)

        if crossed and aligned_pair is not None:
            s1, s2, delta = aligned_pair
            trig = dict(
                trigger_pos=n,
                reason="replay_2blk_aligned",
                block1_pos=self.pending["pos"],
                block1_R=round(self.pending["R"], 4),
                block1_hist=int(s1),
                block2_pos=n,
                block2_R=round(R, 4),
                block2_hist=int(s2),
                aligned_delta=int(delta),
                frozen_tau=round(float(self.frozen_tau), 4),
                tau_eq_one_chunks=int(self.tau_eq_one_chunks),
            )
            if self.first_trigger is None:
                self.first_trigger = trig
            # Reset pending/freeze cleanly in case caller continues observing after first trigger
            self.pending = None
            self.frozen_tau = None
            return trig

        # Failed 2nd block or failed contiguous alignment -> UNFREEZE tau!
        self.unfreeze_count += 1
        self.pending = None
        self.frozen_tau = None
        if not crossed:
            self.normal_hist.append(R)
            if len(self.normal_hist) > self.cfg.max_hist_chunks:
                self.normal_hist.pop(0)
        return None
