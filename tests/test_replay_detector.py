"""CPU unit tests for S4.1 ReplayCoverageDetector & bit-exact Qwen3.5 live-cache cloning."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from slh.models.replay_detector import (
    ReplayCoverageDetector,
    ReplayDetectorConfig,
    clone_live_cache,
    linear_quantile,
)


def test_coverage_prompt_exemption_and_contiguous_replay():
    prompt = list(range(100, 140))  # contains 8-gram 110..117
    cfg = ReplayDetectorConfig(
        chunk_size=16, gram_len=8, history_window=512,
        quantile=0.95, prior_n=32, max_hist_chunks=32,
        align_tol=4, min_think_tokens=64, q_dev=0.40,
    )
    det = ReplayCoverageDetector(cfg, prompt_ids=prompt)

    # 1. Feed 4 unique chunks (64 tokens: 1000..1063) -> R=0.0 on all 4
    for t in range(1000, 1064):
        assert det.observe_token(t) is None
    assert all(c["R"] == 0.0 for c in det.chunk_log)
    assert len(det.normal_hist) == 4

    # 2. First-time quote of prompt tokens (110..125) MUST be exempted -> R=0.0!
    for t in range(110, 126):
        assert det.observe_token(t) is None
    assert det.chunk_log[-1]["R"] == 0.0, f"Prompt 1st quote should be exempt, got {det.chunk_log[-1]}"

    # 3. 1st crossing (replay chunk 0: 1000..1015) -> freezes tau, does NOT land yet!
    for t in range(1000, 1016):
        assert det.observe_token(t) is None
    assert det.frozen_tau is not None and det.pending is not None
    frozen_val = det.frozen_tau

    # 4. Non-aligned 2nd crossing (jump back to non-contiguous 1032..1047 instead of 1016..1031) -> MUST UNFREEZE!
    for t in range(1032, 1048):
        assert det.observe_token(t) is None
    assert det.frozen_tau is None and det.pending is None and det.unfreeze_count == 1

    # 5. Now do TRUE contiguous 2-block replay (1000..1015 followed immediately by 1016..1031) -> MUST CONFIRM!
    for t in range(1000, 1016):
        assert det.observe_token(t) is None
    assert det.frozen_tau is not None
    trig = None
    for t in range(1016, 1032):
        res = det.observe_token(t)
        if res is not None:
            trig = res
    assert trig is not None, "Expected confirmed 2-block contiguous replay!"
    assert trig["block1_R"] == 1.0 and trig["block2_R"] == 1.0
    assert trig["aligned_delta"] == 16
    assert abs(trig["frozen_tau"] - frozen_val) < 0.05
    print(f"PASS ReplayCoverageDetector: prompt exemption, unfreeze on non-alignment, confirmed 2-blk replay ({trig})")


def test_tau_eq_one_tracking():
    cfg = ReplayDetectorConfig(q_dev=1.0, min_think_tokens=32)
    det = ReplayCoverageDetector(cfg)
    for t in range(100, 164):
        assert det.observe_token(t) is None
    # With q_dev=1.0 and m=0 on chunk 1, tau == 1.0 must be counted!
    assert det.tau_eq_one_chunks >= 1, f"Expected tau_eq_one_chunks >= 1, got {det.tau_eq_one_chunks}"
    print(f"PASS tau==1.0 tracking (count={det.tau_eq_one_chunks})")


@torch.inference_mode()
def test_bit_exact_live_cache_fork():
    # Tiny 4-layer Qwen3.5 (3 GDN + 1 GQA) to verify bit-exact KV + GDN live-cache cloning!
    tcfg = Qwen3_5TextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    )
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = Qwen3_5ForCausalLM(tcfg).to(dev).eval()
    prefix = torch.randint(0, 256, (1, 18), device=dev)
    step0 = m(input_ids=prefix, use_cache=True, logits_to_keep=1)
    cache_a = step0["past_key_values"]
    cache_b = clone_live_cache(cache_a)

    # Mutate cache_a by advancing 5 steps on Branch A
    tok_a = torch.tensor([[7]], device=dev)
    for _ in range(5):
        sa = m(input_ids=tok_a, past_key_values=cache_a, use_cache=True, logits_to_keep=1)
        cache_a = sa["past_key_values"]
        tok_a = sa["logits"][:, -1:].argmax(-1)

    # Now advance cache_b with the exact same landing tokens and compare against a fresh clean run from prefix!
    land = torch.tensor([[11, 12, 13]], device=dev)
    # Fresh reference: prefix + land step-by-step
    s_ref = m(input_ids=prefix, use_cache=True, logits_to_keep=1)
    c_ref = s_ref["past_key_values"]
    for i in range(land.size(1)):
        s_ref = m(input_ids=land[:, i : i + 1], past_key_values=c_ref, use_cache=True, logits_to_keep=1)
        c_ref = s_ref["past_key_values"]

    # Forked Branch B from cache_b (after cache_a was heavily mutated!)
    for i in range(land.size(1)):
        s_b = m(input_ids=land[:, i : i + 1], past_key_values=cache_b, use_cache=True, logits_to_keep=1)
        cache_b = s_b["past_key_values"]

    torch.testing.assert_close(s_b["logits"], s_ref["logits"], rtol=0, atol=0)
    print(f"PASS bit-exact live-cache fork on {dev} (3 GDN + 1 GQA, rtol=0, atol=0)")


if __name__ == "__main__":
    test_coverage_prompt_exemption_and_contiguous_replay()
    test_tau_eq_one_tracking()
    test_bit_exact_live_cache_fork()
    print("ALL REPLAY DETECTOR UNIT TESTS PASSED")
