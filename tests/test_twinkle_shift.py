"""CPU unit tests for Stage 2 TwinkleThink (No-Loop): TwinkleDetector & TwinkleShiftHook."""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from slh.models import twinkle_shift as ts


def test_detector_surface_and_semantic():
    cfg = ts.TwinkleShiftConfig(
        mode="shift_then_land",
        min_think_tokens=32,
        long_gram=8,
        long_window=64,
        long_min_count=2,
        short_gram=4,
        short_window=32,
        short_min_count=4,
        chunk_size=4,
        cos_thresh=0.98,
        cos_consecutive=2,
        max_flashes=1,
        flash_tokens=8,
        shift_cooldown=8,
        early_shift_cutoff=200,
    )
    det = ts.TwinkleDetector(cfg)
    # Feed 40 distinct tokens -> must NOT trigger
    for t in range(40):
        h = torch.randn(16)
        assert det.observe_step(t, h) is None

    # Repeat an 8-gram twice -> first trigger must be 'shift'
    pattern = [101, 102, 103, 104, 105, 106, 107, 108]
    acts = []
    for tok in pattern * 2:
        a = det.observe_step(tok, torch.randn(16))
        if a:
            acts.append(a)
    assert acts == ["shift"], f"Expected ['shift'], got {acts}"

    # Advance past cooldown (flash_tokens=8 + cooldown=8 = 16) with distinct tokens
    for t in range(200, 220):
        assert det.observe_step(t, torch.randn(16)) is None

    # Now trigger semantic stagnation (identical chunk hidden vectors for 3 chunks) -> 2nd trigger must be 'land'
    fixed_h = torch.ones(16)
    acts2 = []
    for t in range(300, 320):
        a = det.observe_step(t, fixed_h)
        if a:
            acts2.append(a)
            break
    assert acts2 == ["land"], f"Expected ['land'], got {acts2}"
    print("PASS TwinkleDetector: warmup, 1st->shift, cooldown, 2nd semantic->land")


def test_sdpa_hook_exact_identity_and_prompt_protection():
    class DummyAttn:
        def __init__(self, layer_idx: int):
            self.layer_idx = layer_idx
            self.num_key_value_groups = 2

    torch.manual_seed(0)
    q = torch.randn(1, 4, 1, 16)
    k = torch.randn(1, 2, 40, 16)
    v = torch.randn(1, 2, 40, 16)
    scaling = 16 ** -0.5

    cfg = ts.TwinkleShiftConfig(core_gqa_layers=(3,), complementary_alpha=2.0, complementary_window=10)
    ctrl = ts.TwinkleShiftController(cfg)
    ctrl.reset(prompt_len=32)  # prompt occupies 0..31; thinking occupies 32..39 (self=39)

    ts._ACTIVE_CONTROLLER = ctrl
    try:
        # 1. Inactive flash -> exact rtol=0, atol=0 match with bounded_sdpa
        m3 = DummyAttn(3)
        ref, _ = ts.bounded_sdpa(m3, q, k, v, None, scaling=scaling, is_causal=False)
        out_off, _ = ts.twinkle_sdpa_attention(m3, q, k, v, None, scaling=scaling, is_causal=False)
        torch.testing.assert_close(out_off, ref, rtol=0, atol=0)

        # 2. Active flash on NON-target layer -> exact identity
        ctrl.trigger_flash()
        m1 = DummyAttn(1)
        out_other, _ = ts.twinkle_sdpa_attention(m1, q, k, v, None, scaling=scaling, is_causal=False)
        torch.testing.assert_close(out_other, ref, rtol=0, atol=0)

        # 3. Active flash on target layer -> matches exact manual mask suppressing ONLY [32..38] (NOT prompt 0..31, NOT self 39!)
        out_flash, _ = ts.twinkle_sdpa_attention(m3, q, k, v, None, scaling=scaling, is_causal=False)
        k_rep = k.repeat_interleave(2, dim=1)
        v_rep = v.repeat_interleave(2, dim=1)
        scores = torch.matmul(q, k_rep.transpose(-2, -1)) * scaling
        scores[..., 32:39] -= 2.0
        manual = torch.matmul(scores.softmax(dim=-1), v_rep).transpose(1, 2).contiguous()
        torch.testing.assert_close(out_flash, manual, atol=1e-6, rtol=1e-6)
        assert (out_flash - ref).abs().max().item() > 1e-3
    finally:
        ts._ACTIVE_CONTROLLER = None
    print("PASS TwinkleShiftHook: exact 0-overhead identity + surgical recent-think-only mask (prompt protected)")


def test_s4_1_adaptive_cos_and_prompt_exemption():
    # 1. Long prompt (>= 4096) with prompt_adaptive_cos=True disables fixed-cos early stop, keeps loop guard
    cfg = ts.TwinkleShiftConfig(
        mode="land_only",
        min_think_tokens=16,
        long_gram=8,
        long_window=64,
        long_min_count=2,
        chunk_size=4,
        cos_thresh=0.98,
        cos_consecutive=2,
        prompt_adaptive_cos=True,
        long_prompt_cos_disable_len=64,
        ignore_prompt_ngrams=True,
    )
    prompt_pattern = [501, 502, 503, 504, 505, 506, 507, 508]
    long_prompt = list(range(1000, 1064)) + prompt_pattern
    det = ts.TwinkleDetector(cfg, prompt_ids=long_prompt)
    assert not det.use_cos, "Long prompt must disable fixed-cos stagnation"

    # Constant hidden state must NOT trigger landing on long prompt
    fixed_h = torch.ones(16)
    for t in range(32):
        assert det.observe_step(2000 + t, fixed_h) is None

    # Repeating an 8-gram copied from the prompt must NOT trigger ngram8_x2
    for tok in prompt_pattern * 2:
        assert det.observe_step(tok, fixed_h) is None

    # Repeating a NON-prompt 8-gram twice MUST still trigger 'land'
    loop_pat = [901, 902, 903, 904, 905, 906, 907, 908]
    got = [det.observe_step(tok, fixed_h) for tok in loop_pat * 2]
    assert "land" in got, f"Expected real loop to trigger land, got {got}"
    print("PASS S4.1 Adaptive Cos & Prompt-Echo Exemption")


if __name__ == "__main__":
    test_detector_surface_and_semantic()
    test_sdpa_hook_exact_identity_and_prompt_protection()
    test_s4_1_adaptive_cos_and_prompt_exemption()
    print("ALL TWINKLE_SHIFT UNIT TESTS PASSED")
