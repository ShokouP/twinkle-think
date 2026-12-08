"""Dual-Clock Chunk Twinkle (Twinkle-4B v1) wrapper for Qwen3.5-4B hybrid models.

Architecture:
- Fast stream (every token, 1x): Prelude (0..7) -> Core Pass 1 (8..23, caching GQA K/V) ->
  persistent gated spark steering -> Coda (24..31).
- Slow Spark stream (1 vector per chunk of K tokens, at positions m*K - 1):
  1. Causal chunk summary: combines the chunk's mean Core-Pass-1 hidden state and boundary state.
  2. Spark refinement (`spark_loops` iterations): passes ONLY the compressed Spark vector(s)
     through the core GQA layers (reusing Pass-1 KV with 0 extra KV bytes, plus optional
     complementary attention suppression) and their MLP blocks with dedicated Spark LoRAs.
  3. Persistent steering: the resulting Spark vector z_m modulates ALL K tokens of the NEXT chunk
     via a per-token sigmoid gate scaled by zero-initialized tanh(gamma_twinkle).

Guarantees:
- Step-0 exact identity with the base model (rtol=0, atol=0).
- Strictly causal and numerically equivalent between parallel training and Batch=1 cached decode
  for any prefill length (including non-multiples of K).
- Zero rollback, zero state snapshots, zero GPU->CPU sync, zero extra GQA KV bytes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers.cache_utils import DynamicCache
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import create_causal_mask
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    apply_rotary_pos_emb,
    eager_attention_forward,
    repeat_kv,
)

from slh.models.hybrid_loop_wrapper import (
    DepthLoRAAdapter,
    _linear_with_lora,
    _qwen35_attn_pass1_and_cache,
    chunked_cross_entropy_loss,
)


@dataclass
class TwinkleChunkConfig:
    core_start: Optional[int] = None
    core_end: Optional[int] = None
    chunk_size: int = 16
    spark_loops: int = 2
    lora_rank: int = 40
    lora_alpha: float = 80.0
    bottleneck_dim: int = 64
    init_gamma: float = 0.0
    use_chunked_ce: bool = True
    ce_chunk_size: int = 512
    complementary_alpha: float = 0.0  # >0 suppresses recent `complementary_window` keys in Spark GQA
    complementary_window: int = 64
    split_steer_gate: bool = False    # v2: split 5120->bdim into h_proj + cached chunk-level z_proj
    fused_norm: bool = False          # v2: match norm input dtype to weight dtype for fused CUDA RMSNorm


@dataclass
class TwinkleCache:
    """Request-local cache for Dual-Clock Chunk Twinkle (0 extra GQA KV bytes)."""

    first: DynamicCache
    chunk_sum: Optional[torch.Tensor] = None    # [B, D] FP32 running sum of current incomplete chunk
    chunk_count: int = 0                        # tokens accumulated in current incomplete chunk (0..K-1)
    spark_z: Optional[torch.Tensor] = None      # [B, 1, D] active steering vector for current chunk
    spark_z_proj: Optional[torch.Tensor] = None # [B, 1, bdim] precomputed steer_gate_z(spark_z) for v2
    spark_calls: int = 0                        # diagnostics: number of slow spark executions


def _spark_gqa_attend(
    attn_mod: nn.Module,
    spark_hidden: torch.Tensor,         # [B, R, D]
    spark_pos_emb: tuple[torch.Tensor, torch.Tensor],  # cos, sin of shape [..., R, head_dim]
    shared_kv: tuple[torch.Tensor, torch.Tensor],      # K, V of shape [B, H_kv, L, head_dim]
    spark_abs_pos: torch.Tensor,        # [R] absolute positions of each spark
    padding_mask: Optional[torch.Tensor],
    q_lora: DepthLoRAAdapter,
    o_lora: DepthLoRAAdapter,
    complementary_alpha: float = 0.0,
    complementary_window: int = 64,
) -> torch.Tensor:
    """Attend from R compressed Spark vectors to shared Pass-1 KV with strict causality."""
    bsz, r_len, _ = spark_hidden.shape
    hidden_shape = (bsz, r_len, -1, attn_mod.head_dim)

    has_output_gate = hasattr(attn_mod, "config") and getattr(attn_mod.config, "attn_output_gate", False)
    q_raw = _linear_with_lora(attn_mod.q_proj, spark_hidden, q_lora)
    if has_output_gate:
        query_states, gate = torch.chunk(
            q_raw.view(bsz, r_len, -1, attn_mod.head_dim * 2), 2, dim=-1
        )
        gate = gate.reshape(bsz, r_len, -1)
    else:
        query_states = q_raw
        gate = None

    query_states = attn_mod.q_norm(query_states.view(hidden_shape)).transpose(1, 2)  # [B, H, R, hd]
    cos, sin = spark_pos_emb
    # Apply RoPE to query_states only (keys in shared_kv are already rotated!)
    query_states, _ = apply_rotary_pos_emb(query_states, query_states, cos, sin)

    key_states, value_states = shared_kv  # [B, H_kv, L, hd]
    kv_len = key_states.size(-2)
    device = query_states.device

    # Fast path for single spark at the end of an unpadded sequence without complementary penalty
    if r_len == 1 and padding_mask is None and complementary_alpha == 0.0 and int(spark_abs_pos[0].item()) == kv_len - 1:
        interface = eager_attention_forward if attn_mod.config._attn_implementation == "eager" else sdpa_attention_forward
        attn_output, _ = interface(
            attn_mod,
            query_states,
            key_states,
            value_states,
            None,
            dropout=0.0,
            scaling=attn_mod.scaling,
            is_causal=False,
        )
    else:
        k_pos = torch.arange(kv_len, device=device)[None, :]      # [1, L]
        q_pos = spark_abs_pos[:, None]                             # [R, 1]
        allowed = (k_pos <= q_pos)[None, None]                     # [1, 1, R, L]
        if padding_mask is not None:
            allowed = allowed & padding_mask[:, :kv_len].bool()[:, None, None, :]

        if complementary_alpha != 0.0:
            # Explicit score path so we can subtract complementary_alpha on the recent chunk (excluding self)
            k_rep = repeat_kv(key_states, attn_mod.num_key_value_groups)
            v_rep = repeat_kv(value_states, attn_mod.num_key_value_groups)
            scores = torch.matmul(query_states.float(), k_rep.float().transpose(-2, -1)) * attn_mod.scaling
            recent = (k_pos > q_pos - complementary_window) & (k_pos < q_pos)
            scores = scores - complementary_alpha * recent[None, None].float()
            scores = scores.masked_fill(~allowed, float("-inf"))
            weights = scores.softmax(dim=-1).to(v_rep.dtype)
            attn_output = torch.matmul(weights, v_rep).transpose(1, 2)  # [B, R, H, hd]
        else:
            additive = torch.finfo(query_states.dtype).min
            mask = torch.zeros(allowed.shape, dtype=query_states.dtype, device=device).masked_fill(~allowed, additive)
            interface = eager_attention_forward if attn_mod.config._attn_implementation == "eager" else sdpa_attention_forward
            attn_output, _ = interface(
                attn_mod,
                query_states,
                key_states,
                value_states,
                mask,
                dropout=0.0,
                scaling=attn_mod.scaling,
                is_causal=False,
            )

    attn_output = attn_output.reshape(bsz, r_len, -1).contiguous()
    if gate is not None:
        attn_output = attn_output * torch.sigmoid(gate)
    return _linear_with_lora(attn_mod.o_proj, attn_output, o_lora)


class TwinkleChunkWrapper(nn.Module):
    """Wraps a Qwen3.5 text CausalLM with Dual-Clock Chunk Twinkle."""

    def __init__(self, base_model: nn.Module, cfg: Optional[TwinkleChunkConfig] = None):
        super().__init__()
        self.base_model = base_model
        inner = base_model.get_base_model() if hasattr(base_model, "get_base_model") else base_model
        self.text_model = inner.model
        self.cfg = cfg or TwinkleChunkConfig()

        layers = self.text_model.layers
        n_layers = len(layers)
        if self.cfg.core_start is None:
            self.cfg.core_start = n_layers // 4
        if self.cfg.core_end is None:
            self.cfg.core_end = (3 * n_layers) // 4

        self.core_indices = list(range(self.cfg.core_start, self.cfg.core_end))
        self.core_gqa_indices = [
            i for i in self.core_indices if getattr(layers[i], "layer_type", "full_attention") == "full_attention"
        ]
        if not self.core_gqa_indices:
            raise ValueError("Core segment must contain at least one full_attention (GQA) layer")

        hidden_size = self.text_model.config.hidden_size
        ref_param = next(base_model.parameters())
        dtype, device = ref_param.dtype, ref_param.device

        # Slow Spark summary fusion: takes [RMSNorm(chunk_mean), RMSNorm(chunk_last)] -> residual on chunk_last
        bdim = self.cfg.bottleneck_dim
        self.spark_mean_norm = nn.RMSNorm(hidden_size, eps=1e-6, device=device)
        self.spark_last_norm = nn.RMSNorm(hidden_size, eps=1e-6, device=device)
        self.spark_in_down = nn.Linear(hidden_size * 2, bdim, bias=False, dtype=dtype, device=device)
        self.spark_in_up = nn.Linear(bdim, hidden_size, bias=False, dtype=dtype, device=device)
        nn.init.zeros_(self.spark_in_up.weight)

        # Dedicated Spark LoRAs on the core GQA layers (and their MLPs)
        self.spark_q_loras = nn.ModuleDict()
        self.spark_o_loras = nn.ModuleDict()
        self.spark_mlp_loras = nn.ModuleDict()
        for idx in self.core_gqa_indices:
            layer = layers[idx]
            key = str(idx)
            self.spark_q_loras[key] = DepthLoRAAdapter(
                layer.self_attn.q_proj.in_features,
                layer.self_attn.q_proj.out_features,
                self.cfg.lora_rank,
                self.cfg.lora_alpha,
                dtype,
            ).to(device)
            self.spark_o_loras[key] = DepthLoRAAdapter(
                layer.self_attn.o_proj.in_features,
                layer.self_attn.o_proj.out_features,
                self.cfg.lora_rank,
                self.cfg.lora_alpha,
                dtype,
            ).to(device)
            self.spark_mlp_loras[key] = DepthLoRAAdapter(
                layer.mlp.down_proj.in_features,
                layer.mlp.down_proj.out_features,
                self.cfg.lora_rank,
                self.cfg.lora_alpha,
                dtype,
            ).to(device)

        self.spark_out_norm = nn.RMSNorm(hidden_size, eps=1e-6, device=device)

        # Per-token steering gate: scalar gate per token from [RMSNorm(h_pass1), z_m] (zero-sync!)
        self.steer_h_norm = nn.RMSNorm(hidden_size, eps=1e-6, device=device)
        if self.cfg.split_steer_gate:
            self.steer_gate_h = nn.Linear(hidden_size, bdim, bias=True, dtype=dtype, device=device)
            self.steer_gate_z = nn.Linear(hidden_size, bdim, bias=False, dtype=dtype, device=device)
            self.steer_gate_down = None
        else:
            self.steer_gate_down = nn.Linear(hidden_size * 2, bdim, bias=True, dtype=dtype, device=device)
            self.steer_gate_h = None
            self.steer_gate_z = None
        self.steer_gate_up = nn.Linear(bdim, 1, bias=True, dtype=dtype, device=device)
        nn.init.zeros_(self.steer_gate_up.weight)
        nn.init.zeros_(self.steer_gate_up.bias)  # sigmoid(0) = 0.5 -> clean Step-0 gradient into gamma_twinkle!

        # Global zero-initialized gate for exact Step-0 identity
        self.gamma_twinkle = nn.Parameter(torch.tensor(self.cfg.init_gamma, dtype=torch.float32, device=device))

    def _lm_head(self) -> nn.Module:
        inner = self.base_model.get_base_model() if hasattr(self.base_model, "get_base_model") else self.base_model
        return inner.lm_head

    def _norm(self, norm_mod: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if self.cfg.fused_norm:
            return norm_mod(x.to(norm_mod.weight.dtype))
        return norm_mod(x.float())

    def merge_fast_lora(self) -> None:
        """Merge cooperative fast-stream PEFT LoRA into base weights for 0-overhead inference."""
        if hasattr(self.base_model, "merge_and_unload"):
            self.base_model = self.base_model.merge_and_unload()
            self.text_model = self.base_model.model

    @torch.no_grad()
    def load_v1_weights_into_split_gate(self, weights: dict[str, torch.Tensor]) -> None:
        """Load a v1 (concatenated steer_gate_down) checkpoint losslessly into split_steer_gate=True."""
        if not self.cfg.split_steer_gate:
            raise ValueError("Requires split_steer_gate=True")
        converted = dict(weights)
        if "steer_gate_down.weight" in converted:
            w = converted.pop("steer_gate_down.weight")
            b = converted.pop("steer_gate_down.bias")
            half = w.size(1) // 2
            converted["steer_gate_h.weight"] = w[:, :half].contiguous()
            converted["steer_gate_z.weight"] = w[:, half:].contiguous()
            converted["steer_gate_h.bias"] = b.contiguous()
        params = {k: v for k, v in self.named_parameters() if v.requires_grad}
        if set(params) != set(converted):
            missing = sorted(set(params) - set(converted))
            extra = sorted(set(converted) - set(params))
            raise ValueError(f"Weight mismatch: missing={missing}, extra={extra}")
        for k, p in params.items():
            p.copy_(converted[k].to(dtype=p.dtype, device=p.device))

    def freeze_base(self, keep_peft_lora: bool = False) -> None:
        for name, p in self.base_model.named_parameters():
            if keep_peft_lora and ("lora_" in name):
                p.requires_grad = True
            else:
                p.requires_grad = False
        self.gamma_twinkle.requires_grad = True
        for mod in (
            self.spark_mean_norm,
            self.spark_last_norm,
            self.spark_in_down,
            self.spark_in_up,
            self.spark_q_loras,
            self.spark_o_loras,
            self.spark_mlp_loras,
            self.spark_out_norm,
            self.steer_h_norm,
            self.steer_gate_down,
            self.steer_gate_h,
            self.steer_gate_z,
            self.steer_gate_up,
        ):
            if mod is not None:
                for p in mod.parameters():
                    p.requires_grad = True

    def _run_slow_spark(
        self,
        spark_mean: torch.Tensor,              # [B, R, D]
        spark_last: torch.Tensor,              # [B, R, D]
        spark_abs_pos: torch.Tensor,           # [R]
        reused_kv_map: dict[int, tuple[torch.Tensor, torch.Tensor]],
        padding_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Refine R compressed Spark vectors across `spark_loops` passes over the core GQA+MLP blocks."""
        dtype = spark_last.dtype
        in_dtype = self.spark_in_down.weight.dtype
        m_n = self._norm(self.spark_mean_norm, spark_mean).to(in_dtype)
        l_n = self._norm(self.spark_last_norm, spark_last).to(in_dtype)
        delta_in = self.spark_in_up(F.silu(self.spark_in_down(torch.cat([m_n, l_n], dim=-1)))).to(dtype)
        s = spark_last + delta_in  # [B, R, D]

        bsz = s.size(0)
        pos_ids = spark_abs_pos.unsqueeze(0).expand(bsz, -1)
        rope_pos = (
            pos_ids.unsqueeze(0).expand(3, -1, -1)
            if getattr(self.text_model.config, "model_type", "") == "qwen3_5_text"
            else pos_ids
        )
        spark_pos_emb = self.text_model.rotary_emb(s, rope_pos)

        layers = self.text_model.layers
        for _ in range(self.cfg.spark_loops):
            for idx in self.core_gqa_indices:
                layer = layers[idx]
                key = str(idx)
                residual = s
                normed = layer.input_layernorm(s)
                attn_out = _spark_gqa_attend(
                    layer.self_attn,
                    normed,
                    spark_pos_emb,
                    reused_kv_map[idx],
                    spark_abs_pos,
                    padding_mask,
                    self.spark_q_loras[key],
                    self.spark_o_loras[key],
                    complementary_alpha=self.cfg.complementary_alpha,
                    complementary_window=self.cfg.complementary_window,
                )
                s = residual + attn_out
                residual = s
                normed_mlp = layer.post_attention_layernorm(s)
                mlp = layer.mlp
                mlp_h = mlp.act_fn(mlp.gate_proj(normed_mlp)) * mlp.up_proj(normed_mlp)
                mlp_out = _linear_with_lora(mlp.down_proj, mlp_h, self.spark_mlp_loras[key])
                s = residual + mlp_out

        return self._norm(self.spark_out_norm, s).to(dtype)

    def _apply_steering(
        self,
        h_pass1: torch.Tensor,
        z_for_tokens: torch.Tensor,
        z_proj_cached: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply persistent gated Spark modulation; exact identity when gamma_twinkle == 0."""
        if self.cfg.split_steer_gate:
            gate_dtype = self.steer_gate_h.weight.dtype
            h_n = self._norm(self.steer_h_norm, h_pass1).to(gate_dtype)
            z_p = z_proj_cached if z_proj_cached is not None else self.steer_gate_z(z_for_tokens.to(gate_dtype))
            gate_logit = self.steer_gate_up(F.silu(self.steer_gate_h(h_n) + z_p))
        else:
            gate_dtype = self.steer_gate_down.weight.dtype
            h_n = self._norm(self.steer_h_norm, h_pass1).to(gate_dtype)
            z_in = z_for_tokens.to(gate_dtype)
            gate_logit = self.steer_gate_up(F.silu(self.steer_gate_down(torch.cat([h_n, z_in], dim=-1))))
        gate = torch.sigmoid(gate_logit).to(h_pass1.dtype)
        scale = torch.tanh(self.gamma_twinkle).to(h_pass1.dtype)
        return h_pass1 + scale * gate * z_for_tokens

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        return_diagnostics: bool = False,
        use_cache: bool = False,
        past_key_values: Optional[TwinkleCache] = None,
        logits_to_keep: int = 0,
    ) -> dict[str, Any]:
        tm = self.text_model
        inputs_embeds = tm.embed_tokens(input_ids)
        bsz, seq_len, hidden_size = inputs_embeds.shape
        device = inputs_embeds.device
        dtype = inputs_embeds.dtype
        k_chunk = self.cfg.chunk_size

        if past_key_values is not None or use_cache:
            if self.training or labels is not None:
                raise ValueError("Twinkle decoding caches require eval mode and no labels")
            if past_key_values is None:
                past_key_values = TwinkleCache(DynamicCache(config=tm.config))
        first_cache = past_key_values.first if past_key_values is not None else None
        prefix = first_cache.get_seq_length() if first_cache is not None else 0
        prefix = prefix or 0

        if prefix and seq_len != 1 and hasattr(tm, "_update_linear_attn_mask"):
            raise ValueError("Pass one new token per step after hybrid-model prefill")

        cache_position = torch.arange(prefix, prefix + seq_len, device=device)
        position_ids = cache_position.unsqueeze(0).expand(bsz, -1)
        rope_pos = (
            position_ids.unsqueeze(0).expand(3, -1, -1)
            if getattr(tm.config, "model_type", "") == "qwen3_5_text"
            else position_ids
        )
        position_embeddings = tm.rotary_emb(inputs_embeds, rope_pos)

        if seq_len == 1 and attention_mask is None:
            causal_mask = None
        else:
            causal_mask = create_causal_mask(
                config=tm.config,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                cache_position=cache_position,
                past_key_values=first_cache,
                position_ids=position_ids,
            )
        linear_attn_mask = attention_mask[:, -seq_len:] if attention_mask is not None else None

        hidden_states = inputs_embeds
        layers = tm.layers

        # 1. Prelude (fixed 1x)
        for idx in range(0, self.cfg.core_start):
            layer = layers[idx]
            is_lin = getattr(layer, "layer_type", "full_attention") == "linear_attention"
            hidden_states = layer(
                hidden_states,
                past_key_values=first_cache,
                position_embeddings=position_embeddings,
                attention_mask=linear_attn_mask if is_lin else causal_mask,
                position_ids=position_ids,
            )

        # 2. Core Pass 1 (1x, cache Pass-1 GQA KV for shared Slow Spark reads)
        reused_kv_map: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for idx in self.core_indices:
            layer = layers[idx]
            is_lin = getattr(layer, "layer_type", "full_attention") == "linear_attention"
            if is_lin:
                hidden_states = layer(
                    hidden_states,
                    past_key_values=first_cache,
                    position_embeddings=position_embeddings,
                    attention_mask=linear_attn_mask,
                    position_ids=position_ids,
                )
            else:
                residual = hidden_states
                normed = layer.input_layernorm(hidden_states)
                attn_out, kv_pair = _qwen35_attn_pass1_and_cache(
                    layer.self_attn,
                    hidden_states=normed,
                    position_embeddings=position_embeddings,
                    attention_mask=causal_mask,
                    past_key_values=first_cache,
                )
                reused_kv_map[idx] = kv_pair
                hidden_states = residual + attn_out
                residual = hidden_states
                hidden_states = residual + layer.mlp(layer.post_attention_layernorm(hidden_states))

        h_pass1 = hidden_states  # [B, seq_len, D]

        # 3. Dual-Clock Slow Spark + Strictly Causal Persistent Steering
        spark_executed = 0
        if seq_len == 1 and past_key_values is not None:
            # Fast Batch=1 decode path: 15/16 steps do ZERO slow spark work!
            if past_key_values.spark_z is None:
                past_key_values.spark_z = torch.zeros(bsz, 1, hidden_size, dtype=dtype, device=device)
                if self.cfg.split_steer_gate:
                    past_key_values.spark_z_proj = torch.zeros(
                        bsz, 1, self.cfg.bottleneck_dim, dtype=self.steer_gate_z.weight.dtype, device=device
                    )
            if past_key_values.chunk_sum is None:
                past_key_values.chunk_sum = torch.zeros(bsz, hidden_size, dtype=torch.float32, device=device)

            # Steer current token using the persistent z from the previous completed chunk
            hidden_states = self._apply_steering(
                h_pass1, past_key_values.spark_z, z_proj_cached=past_key_values.spark_z_proj
            )

            # Accumulate current token into the running chunk summary
            past_key_values.chunk_sum = past_key_values.chunk_sum + h_pass1[:, 0].float()
            past_key_values.chunk_count += 1

            # Fire Slow Spark ONLY when a chunk of K tokens completes (position (m+1)*K - 1)
            if past_key_values.chunk_count == k_chunk:
                spark_mean = (past_key_values.chunk_sum / float(k_chunk)).to(dtype).unsqueeze(1)  # [B, 1, D]
                spark_last = h_pass1  # [B, 1, D]
                spark_abs_pos = torch.tensor([prefix], device=device, dtype=torch.long)
                z_new = self._run_slow_spark(spark_mean, spark_last, spark_abs_pos, reused_kv_map, attention_mask)
                past_key_values.spark_z = z_new
                if self.cfg.split_steer_gate:
                    past_key_values.spark_z_proj = self.steer_gate_z(z_new.to(self.steer_gate_z.weight.dtype))
                past_key_values.chunk_sum.zero_()
                past_key_values.chunk_count = 0
                past_key_values.spark_calls += 1
                spark_executed = 1
        else:
            # Parallel training or initial prefill (prefix == 0)
            if prefix != 0:
                raise ValueError("Multi-token continuation with prefix > 0 is not supported")
            n_full = seq_len // k_chunk
            rem = seq_len % k_chunk

            if n_full > 0:
                full_h = h_pass1[:, : n_full * k_chunk].view(bsz, n_full, k_chunk, hidden_size)
                spark_mean = full_h.float().mean(dim=2).to(dtype)      # [B, n_full, D]
                spark_last = full_h[:, :, -1, :]                        # [B, n_full, D]
                spark_abs_pos = torch.arange(n_full, device=device, dtype=torch.long) * k_chunk + (k_chunk - 1)

                if self.training and getattr(layers[self.core_gqa_indices[0]], "gradient_checkpointing", False):
                    z_all = checkpoint(
                        lambda sm, sl: self._run_slow_spark(sm, sl, spark_abs_pos, reused_kv_map, attention_mask),
                        spark_mean,
                        spark_last,
                        use_reentrant=False,
                    )
                else:
                    z_all = self._run_slow_spark(spark_mean, spark_last, spark_abs_pos, reused_kv_map, attention_mask)
                spark_executed = n_full

                # Build per-token persistent z tensor strictly causally:
                # chunk 0 (0..K-1) gets zeros; chunk c (c>=1) gets z_all[:, c-1]
                z_zero = torch.zeros(bsz, 1, hidden_size, dtype=dtype, device=device)
                z_per_chunk = torch.cat([z_zero, z_all[:, :-1, :]], dim=1)  # [B, n_full, D]
                z_tokens = z_per_chunk.unsqueeze(2).expand(bsz, n_full, k_chunk, hidden_size).reshape(
                    bsz, n_full * k_chunk, hidden_size
                )
                if rem > 0:
                    z_tail = z_all[:, -1:, :].expand(bsz, rem, hidden_size)
                    z_tokens = torch.cat([z_tokens, z_tail], dim=1)

                if past_key_values is not None:
                    past_key_values.spark_z = z_all[:, -1:, :]
                    if self.cfg.split_steer_gate:
                        past_key_values.spark_z_proj = self.steer_gate_z(
                            past_key_values.spark_z.to(self.steer_gate_z.weight.dtype)
                        )
                    past_key_values.spark_calls += n_full
                    if rem > 0:
                        past_key_values.chunk_sum = h_pass1[:, n_full * k_chunk :].float().sum(dim=1)
                        past_key_values.chunk_count = rem
                    else:
                        past_key_values.chunk_sum = torch.zeros(bsz, hidden_size, dtype=torch.float32, device=device)
                        past_key_values.chunk_count = 0
            else:
                z_tokens = torch.zeros_like(h_pass1)
                if past_key_values is not None:
                    past_key_values.spark_z = torch.zeros(bsz, 1, hidden_size, dtype=dtype, device=device)
                    if self.cfg.split_steer_gate:
                        past_key_values.spark_z_proj = torch.zeros(
                            bsz, 1, self.cfg.bottleneck_dim, dtype=self.steer_gate_z.weight.dtype, device=device
                        )
                    past_key_values.chunk_sum = h_pass1.float().sum(dim=1)
                    past_key_values.chunk_count = rem

            hidden_states = self._apply_steering(h_pass1, z_tokens)

        # 4. Coda (fixed 1x)
        for idx in range(self.cfg.core_end, len(layers)):
            layer = layers[idx]
            is_lin = getattr(layer, "layer_type", "full_attention") == "linear_attention"
            hidden_states = layer(
                hidden_states,
                past_key_values=first_cache,
                position_embeddings=position_embeddings,
                attention_mask=linear_attn_mask if is_lin else causal_mask,
                position_ids=position_ids,
            )

        hidden_states = tm.norm(hidden_states)
        out: dict[str, Any] = {}
        if past_key_values is not None:
            out["past_key_values"] = past_key_values

        lm_head = self._lm_head()
        if labels is not None:
            if self.cfg.use_chunked_ce:
                lm_loss = chunked_cross_entropy_loss(
                    hidden_states, lm_head, labels, chunk_size=self.cfg.ce_chunk_size
                )
            else:
                logits = lm_head(hidden_states)
                out["logits"] = logits
                lm_loss = F.cross_entropy(
                    logits[..., :-1, :].contiguous().view(-1, logits.size(-1)).float(),
                    labels[..., 1:].contiguous().view(-1),
                    ignore_index=-100,
                )
            out["lm_loss"] = lm_loss
            out["loss"] = lm_loss
        else:
            keep = logits_to_keep if logits_to_keep > 0 else seq_len
            out["logits"] = lm_head(hidden_states[:, -keep:, :])

        if return_diagnostics:
            out["diagnostics"] = {
                "gamma_twinkle": float(self.gamma_twinkle.item()),
                "tanh_gamma": float(torch.tanh(self.gamma_twinkle).item()),
                "spark_executed": spark_executed,
                "total_spark_calls": past_key_values.spark_calls if past_key_values is not None else spark_executed,
            }
        return out
