"""Stage 2 (S2.1): TwinkleThink (No-Loop) zero-layer-loop inference controller.

Maintains 1.000x single-pass speed (0 extra layers, 0 extra KV bytes, 0 rollback) and intervenes
ONLY when `<think>` shows structural repetition or semantic hidden-state stagnation:

1. `TwinkleDetector`:
   - Layer 1 (Surface rolling hash): 16-gram repeat >=2 in 512-tok window OR 8-gram repeat >=4 in 128-tok window.
   - Layer 2 (Semantic chunk stagnation): K=16 chunk-mean cosine similarity at layer 23 > cos_thresh
     for 2 consecutive chunks (zero extra forward passes).
   - Layer 3 (Action router): selects `shift` (in-place recent-64 GQA flash) vs `land` (soft `\n</think>\n\n`).
2. `TwinkleShiftHook`:
   - Hooks `ALL_ATTENTION_FUNCTIONS["sdpa"]`; when inactive (95%+ tokens), exact 0-overhead passthrough
     to `bounded_sdpa` (rtol=0, atol=0).
   - When active during a 32-token flash on core GQA layers `[11, 15, 19, 23]` (`seq_len == 1`),
     subtracts `alpha` from attention logits over recent `window=64` `<think>` tokens while leaving
     all prompt tokens (`0..prompt_len`) and self (`kv_len-1`) untouched.
3. `Twinkle-Land`:
   - Feeds `\n</think>\n\n` 1 token at a time onto the live KV/GDN cache (0 recomputation) and runs
     the clean 256-token answer phase.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn.functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from slh.ab_eval import bounded_sdpa


@dataclass
class TwinkleShiftConfig:
    mode: str = "shift_then_land"  # "land_only" | "shift_only" | "shift_then_land"
    think_budget: int = 2048
    reserve_ans: int = 256
    min_think_tokens: int = 160
    # Layer 1: Surface repetition thresholds
    long_gram: int = 16
    long_window: int = 512
    long_min_count: int = 2
    short_gram: int = 8
    short_window: int = 128
    short_min_count: int = 4
    # Layer 2: Semantic hidden-state stagnation (K=16 chunk mean cosine at core exit layer)
    use_hidden_stagnation: bool = True
    chunk_size: int = 16
    cos_thresh: float = 0.985
    cos_consecutive: int = 2
    # Twinkle-Shift parameters (in-place recent-64 GQA suppression, 0 extra layers!)
    core_gqa_layers: tuple[int, ...] = (11, 15, 19, 23)
    flash_tokens: int = 32
    complementary_alpha: float = 2.0
    complementary_window: int = 64
    max_flashes: int = 1          # in shift_then_land: 1 escape flash before landing; in shift_only: up to 3
    shift_cooldown: int = 48      # min tokens between triggers after a flash ends
    early_shift_cutoff: int = 640 # if first loop triggers before this token (or low margin), try shift first
    # Stage 4 (S4.1): Long-context adaptive cos guard & prompt-echo n-gram exemption (default False = 100% backward compatible)
    prompt_adaptive_cos: bool = False
    long_prompt_cos_disable_len: int = 4096
    ignore_prompt_ngrams: bool = False


class TwinkleShiftController:
    """Mutable per-request state read by `twinkle_sdpa_attention`."""

    def __init__(self, cfg: TwinkleShiftConfig):
        self.cfg = cfg
        self.prompt_len: int = 0
        self.flash_remaining: int = 0
        self.target_layer_set: set[int] = set(cfg.core_gqa_layers)
        self.flash_steps_executed: int = 0

    def reset(self, prompt_len: int):
        self.prompt_len = prompt_len
        self.flash_remaining = 0
        self.flash_steps_executed = 0

    def trigger_flash(self):
        self.flash_remaining = self.cfg.flash_tokens

    def step_done(self):
        if self.flash_remaining > 0:
            self.flash_remaining -= 1
            self.flash_steps_executed += 1

    def is_flash_active(self, module) -> bool:
        if self.flash_remaining <= 0:
            return False
        layer_idx = getattr(module, "layer_idx", None)
        return layer_idx in self.target_layer_set


_ACTIVE_CONTROLLER: Optional[TwinkleShiftController] = None


def twinkle_sdpa_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kwargs):
    """SDPA hook: exact zero-overhead passthrough unless a Twinkle-Shift flash is active on a core GQA layer."""
    ctrl = _ACTIVE_CONTROLLER
    if ctrl is None or not ctrl.is_flash_active(module) or query.size(-2) != 1:
        return bounded_sdpa(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs)

    # Active Twinkle-Shift on a core GQA layer during 1-token decode:
    # Suppress ONLY recent `window` thinking tokens, strictly AFTER `prompt_len` and BEFORE self (`kv_len - 1`).
    kv_len = key.size(-2)
    start = max(ctrl.prompt_len, kv_len - 1 - ctrl.cfg.complementary_window)
    end = kv_len - 1
    if end <= start:
        return bounded_sdpa(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs)

    bias = torch.zeros((1, 1, 1, kv_len), dtype=query.dtype, device=query.device)
    bias[..., start:end] = -ctrl.cfg.complementary_alpha
    if attention_mask is not None:
        bias = bias + attention_mask[..., :kv_len].to(dtype=query.dtype)

    num_groups = getattr(module, "num_key_value_groups", query.size(1) // key.size(1))
    if num_groups > 1:
        key_use = key.repeat_interleave(num_groups, dim=1)
        val_use = value.repeat_interleave(num_groups, dim=1)
    else:
        key_use, val_use = key, value

    out = F.scaled_dot_product_attention(
        query, key_use, val_use, attn_mask=bias, dropout_p=0.0, scale=scaling, is_causal=False
    )
    return out.transpose(1, 2).contiguous(), None


class TwinkleDetector:
    """Online 3-layer loop & semantic-stagnation detector inside `<think>`."""

    def __init__(self, cfg: TwinkleShiftConfig, prompt_ids: Optional[list[int]] = None):
        self.cfg = cfg
        self.prompt_len: int = len(prompt_ids) if prompt_ids is not None else 0
        self.use_cos: bool = cfg.use_hidden_stagnation and not (
            cfg.prompt_adaptive_cos and self.prompt_len >= cfg.long_prompt_cos_disable_len
        )
        self.prompt_long_grams: set[tuple[int, ...]] = set()
        if cfg.ignore_prompt_ngrams and prompt_ids:
            gL = cfg.long_gram
            tail_p = prompt_ids[-2048:]
            for i in range(max(0, len(tail_p) - gL + 1)):
                self.prompt_long_grams.add(tuple(tail_p[i : i + gL]))
        self.tokens: list[int] = []
        self.chunk_sum: Optional[torch.Tensor] = None
        self.chunk_count: int = 0
        self.chunk_vecs: list[torch.Tensor] = []
        self.consec_stagnant: int = 0
        self.flashes_used: int = 0
        self.cooldown_until: int = 0
        self.events: list[dict] = []

    def observe_step(self, tok_id: int, layer_hidden: Optional[torch.Tensor] = None) -> Optional[str]:
        """Observe one `<think>` token (and optional core-exit hidden `[D]`). Returns None, 'shift', or 'land'."""
        self.tokens.append(tok_id)
        n = len(self.tokens)

        # Accumulate chunk hidden mean on GPU (0 CPU sync until chunk boundary)
        sem_hit = False
        max_cos = 0.0
        if self.use_cos and layer_hidden is not None:
            h_f = layer_hidden.detach().float()
            self.chunk_sum = h_f if self.chunk_sum is None else (self.chunk_sum + h_f)
            self.chunk_count += 1
            if self.chunk_count == self.cfg.chunk_size:
                mean_vec = F.normalize(self.chunk_sum / float(self.cfg.chunk_size), dim=-1)
                if self.chunk_vecs:
                    recent_vecs = torch.stack(self.chunk_vecs[-4:], dim=0)
                    max_cos = float((recent_vecs @ mean_vec).max().item())
                    if max_cos > self.cfg.cos_thresh:
                        self.consec_stagnant += 1
                    else:
                        self.consec_stagnant = 0
                self.chunk_vecs.append(mean_vec)
                self.chunk_sum = None
                self.chunk_count = 0
                if self.consec_stagnant >= self.cfg.cos_consecutive:
                    sem_hit = True

        if n < self.cfg.min_think_tokens or n < self.cooldown_until:
            return None

        # Layer 1: Surface repetition checks (only need to check suffixes ending at current token -> O(window) tiny!)
        rep_reason = None
        gL = self.cfg.long_gram
        if n >= gL * 2:
            tail = tuple(self.tokens[-gL:])
            if tail not in self.prompt_long_grams:
                win_start = max(0, n - self.cfg.long_window)
                cnt = 0
                # Count occurrences of `tail` inside [win_start, n]
                for i in range(win_start, n - gL + 1):
                    if tuple(self.tokens[i : i + gL]) == tail:
                        cnt += 1
                        if cnt >= self.cfg.long_min_count:
                            rep_reason = f"ngram{gL}_x{cnt}"
                            break

        if rep_reason is None:
            gS = self.cfg.short_gram
            if n >= gS * self.cfg.short_min_count:
                tail_s = tuple(self.tokens[-gS:])
                win_start_s = max(0, n - self.cfg.short_window)
                cnt_s = 0
                for i in range(win_start_s, n - gS + 1):
                    if tuple(self.tokens[i : i + gS]) == tail_s:
                        cnt_s += 1
                        if cnt_s >= self.cfg.short_min_count:
                            rep_reason = f"ngram{gS}_x{cnt_s}"
                            break

        if rep_reason is None and not sem_hit:
            return None

        reason = rep_reason if rep_reason is not None else f"cos_{max_cos:.4f}"
        mode = self.cfg.mode

        if mode == "land_only":
            self.events.append(dict(pos=n, action="land", reason=reason))
            return "land"

        if mode == "shift_only":
            if self.flashes_used < self.cfg.max_flashes:
                self.flashes_used += 1
                self.cooldown_until = n + self.cfg.flash_tokens + self.cfg.shift_cooldown
                self.consec_stagnant = 0
                self.events.append(dict(pos=n, action="shift", reason=reason))
                return "shift"
            return None

        # mode == "shift_then_land"
        if self.flashes_used < self.cfg.max_flashes and n < self.cfg.early_shift_cutoff:
            self.flashes_used += 1
            self.cooldown_until = n + self.cfg.flash_tokens + self.cfg.shift_cooldown
            self.consec_stagnant = 0
            self.events.append(dict(pos=n, action="shift", reason=reason))
            return "shift"

        self.events.append(dict(pos=n, action="land", reason=reason))
        return "land"


@torch.inference_mode()
def generate_twinkle_think(
    model,
    ids: list[int],
    stop_ids: set[int],
    end_think_id: int,
    landing_ids: list[int],
    cfg: TwinkleShiftConfig,
) -> dict:
    """Single-pass 1.000x greedy cached decode with TwinkleDetector + Twinkle-Shift + Twinkle-Land."""
    global _ACTIVE_CONTROLLER

    ctrl = TwinkleShiftController(cfg)
    ctrl.reset(prompt_len=len(ids))
    det = TwinkleDetector(cfg, prompt_ids=ids)

    # Capture core-exit layer hidden vector with zero extra compute
    captured = {"h": None}
    hook_handle = None
    if det.use_cos:
        exit_idx = max(cfg.core_gqa_layers)
        layers = model.model.layers
        if exit_idx < len(layers):
            def _cap_hook(_mod, _inp, out):
                hs = out[0] if isinstance(out, tuple) else out
                captured["h"] = hs[0, -1]
            hook_handle = layers[exit_idx].register_forward_hook(_cap_hook)

    prev_sdpa = ALL_ATTENTION_FUNCTIONS.get("sdpa")
    ALL_ATTENTION_FUNCTIONS["sdpa"] = twinkle_sdpa_attention
    _ACTIVE_CONTROLLER = ctrl

    try:
        inputs = torch.tensor([ids], device=next(model.parameters()).device)
        step = model(input_ids=inputs, use_cache=True, logits_to_keep=1)
        cache = step["past_key_values"]

        think_tokens: list[int] = []
        answer_tokens: list[int] = []
        in_think = True
        natural_close = False
        forced_landing = False
        early_landed = False
        ended = False

        while in_think and len(think_tokens) < cfg.think_budget:
            nxt = step["logits"][:, -1].argmax(-1, keepdim=True)
            tok_id = nxt.item()
            if tok_id in stop_ids:
                ended = True
                break
            if tok_id == end_think_id:
                in_think = False
                natural_close = True
                ctrl.flash_remaining = 0
                step = model(input_ids=nxt, past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache = step["past_key_values"]
                break

            think_tokens.append(tok_id)
            action = det.observe_step(tok_id, layer_hidden=captured["h"])
            if action == "shift":
                ctrl.trigger_flash()
            elif action == "land":
                early_landed = True
                ctrl.flash_remaining = 0
                # Feed the just-chosen token, then soft-land cleanly
                step = model(input_ids=nxt, past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache = step["past_key_values"]
                break

            step = model(input_ids=nxt, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = step["past_key_values"]
            ctrl.step_done()

        # Soft landing if budget reached OR early_landed triggered
        if in_think and not ended:
            forced_landing = True
            in_think = False
            ctrl.flash_remaining = 0
            for tid in landing_ids:
                t_in = torch.tensor([[tid]], device=inputs.device)
                step = model(input_ids=t_in, past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache = step["past_key_values"]

        # Phase 2: clean final answer generation
        if not ended:
            for _ in range(cfg.reserve_ans):
                nxt = step["logits"][:, -1].argmax(-1, keepdim=True)
                tok_id = nxt.item()
                if tok_id in stop_ids:
                    ended = True
                    break
                answer_tokens.append(tok_id)
                step = model(input_ids=nxt, past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache = step["past_key_values"]

        return dict(
            think_tokens=think_tokens,
            answer_tokens=answer_tokens,
            natural_close_think=natural_close,
            forced_landing=forced_landing,
            early_landed=early_landed,
            ended=ended,
            flashes_used=det.flashes_used,
            flash_steps_executed=ctrl.flash_steps_executed,
            events=det.events,
        )
    finally:
        _ACTIVE_CONTROLLER = None
        if prev_sdpa is not None:
            ALL_ATTENTION_FUNCTIONS["sdpa"] = prev_sdpa
        if hook_handle is not None:
            hook_handle.remove()
