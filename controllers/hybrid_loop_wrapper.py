"""State-Decoupled Partial Recursion + Loop-2 Token-Sparse FFN wrapper for 4B Hybrid LLMs.

Implements SLH and its dense and private-KV controls:
- SMELT 25%-50%-25% partition: Prelude (fixed 1x) -> Core (looped 2x) -> Coda (fixed 1x).
- Loop r=1: standard Core execution; caches GQA (K^(1), V^(1)) per full-attention layer.
- Loop r=2:
  * Gated DeltaNet layers (75%): independent zero-initialized O(1) recurrence (native FLA kernel).
  * GQA layers (25%): cross-loop attention with Q^(2) attending to reused (K^(1), V^(1)) -> 0 extra KV.
  * FFN layers: Loop-2-only token-level sigmoid router with a straight-through hard-rate budget.
  * Depth-wise LoRA (zero-init B) on Loop-2 projections + zero-init core residual gate tanh(gamma).
"""

from __future__ import annotations

import math
from copy import copy
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers.cache_utils import DynamicCache
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    ALL_ATTENTION_FUNCTIONS,
    apply_mask_to_padding_states,
    apply_rotary_pos_emb,
    eager_attention_forward,
)


@dataclass
class SLHConfig:
    core_start: Optional[int] = None
    core_end: Optional[int] = None
    num_loops: int = 2
    lora_rank: int = 16
    lora_alpha: float = 32.0
    enable_ffn_skip: bool = True
    target_ffn_active_ratio: float = 0.4
    budget_loss_weight: float = 0.05
    router_init_bias: float = 0.5  # starts slightly open so early gradients flow cleanly
    init_gamma: float = 0.0
    use_chunked_ce: bool = True
    ce_chunk_size: int = 512
    reuse_loop2_kv: bool = True
    # With a window, Loop-2 attention also sees Loop-2's own keys and values of the last
    # `second_pass_window` positions, next to the shared first-pass KV. None: shared KV only.
    second_pass_window: Optional[int] = None
    # Latent ticks (group F). After a cached prefill, `num_ticks` learned embeddings pass through
    # the whole model: keys and values stay read-only, every Gated DeltaNet state moves and is
    # blended back with a zero-init tanh gate, convolution states are restored. The tick
    # embeddings start from the embeddings of `tick_token_ids`: " ", newline, period, comma.
    num_ticks: int = 0
    tick_token_ids: tuple = (220, 198, 13, 11)


@dataclass
class SLHCache:
    """Request-local cache. Loop 2 has its own GDN states and optional private GQA KV."""

    first: DynamicCache
    second: DynamicCache
    # Loop-2 keys and values of the most recent positions, per full-attention core layer.
    window: dict = field(default_factory=dict)


class DepthLoRAAdapter(nn.Module):
    """Low-rank delta applied strictly during Loop r >= 2 without mutating Loop 1 weights."""

    def __init__(self, in_features: int, out_features: int, rank: int, alpha: float, dtype: torch.dtype):
        super().__init__()
        self.scaling = alpha / max(rank, 1)
        self.lora_A = nn.Linear(in_features, rank, bias=False, dtype=dtype)
        self.lora_B = nn.Linear(rank, out_features, bias=False, dtype=dtype)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lora_B(self.lora_A(x)) * self.scaling


class TokenFFNSkipRouter(nn.Module):
    """Token-level Sigmoid + Straight-Through Estimator (STE) sparse FFN gate.

    Fully causal and identical between parallel training and Batch=1 autoregressive decode.
    """

    def __init__(self, hidden_size: int, init_bias: float = 0.5, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.norm = nn.RMSNorm(hidden_size, eps=1e-6)
        self.proj = nn.Linear(hidden_size, 1, bias=True, dtype=dtype)
        nn.init.zeros_(self.proj.weight)
        nn.init.constant_(self.proj.bias, init_bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (ste_binary_mask [B, T, 1], soft_probs [B, T, 1])."""
        normed = self.norm(x.float()).to(self.proj.weight.dtype)
        logits = self.proj(normed)
        probs = torch.sigmoid(logits)
        hard = (probs > 0.5).to(probs.dtype)
        ste_mask = hard + probs - probs.detach()
        return ste_mask, probs


class _AdjustedProjection(nn.Module):
    def __init__(self, base: nn.Linear, adapter: DepthLoRAAdapter):
        super().__init__()
        self.base = base
        self.adapter = adapter

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.adapter(x)


def _linear_with_lora(
    base_linear: nn.Linear, x: torch.Tensor, adapter: Optional[DepthLoRAAdapter]
) -> torch.Tensor:
    out = base_linear(x)
    if adapter is not None:
        out = out + adapter(x)
    return out


class _ReadOnlyKV:
    """Cache view for the ticks: attention keys and values are read, never stored."""

    def __init__(self, cache: DynamicCache):
        self._cache = cache

    def __getattr__(self, name: str) -> Any:
        return getattr(self._cache, name)

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int):
        layer = self._cache.layers[layer_idx]
        return torch.cat([layer.keys, key_states], dim=-2), torch.cat([layer.values, value_states], dim=-2)


def gdn_forward(
    gdn: nn.Module, hidden_states: torch.Tensor, cache_params: Any, attention_mask: Optional[torch.Tensor]
) -> torch.Tensor:
    """`Qwen3_5GatedDeltaNet.forward` that can also continue a cached prefix with several tokens.

    The depth-wise convolution reads the saved left context and the chunk kernel starts from the
    saved recurrent state. States are replaced by assignment rather than overwritten in place,
    so autograd keeps every tensor that a tick reads and restores.
    """
    hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
    batch_size, seq_len, _ = hidden_states.shape
    layer = cache_params.layers[gdn.layer_idx] if cache_params is not None else None
    state = layer is not None and layer.has_previous_state
    mixed_qkv = gdn.in_proj_qkv(hidden_states).transpose(1, 2)
    z = gdn.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, gdn.head_v_dim)
    b = gdn.in_proj_b(hidden_states)
    a = gdn.in_proj_a(hidden_states)
    weight = gdn.conv1d.weight.squeeze(1)
    if state:
        # [saved inputs | new inputs] turns the convolution into a causal one without padding
        joined = torch.cat([layer.conv_states, mixed_qkv], dim=-1).to(weight.dtype)
        mixed_qkv = F.silu(F.conv1d(joined, gdn.conv1d.weight, gdn.conv1d.bias, padding=0, groups=joined.shape[1]))
        layer.conv_states = joined[..., -gdn.conv_kernel_size:]
        mixed_qkv = mixed_qkv[..., -seq_len:].to(hidden_states.dtype)
    else:
        if cache_params is not None:
            layer.conv_states = F.pad(mixed_qkv, (gdn.conv_kernel_size - mixed_qkv.shape[-1], 0))
            layer.is_conv_states_initialized = True
        if gdn.causal_conv1d_fn is not None:
            mixed_qkv = gdn.causal_conv1d_fn(
                x=mixed_qkv, weight=weight, bias=gdn.conv1d.bias, activation=gdn.activation, seq_idx=None
            )
        else:
            mixed_qkv = F.silu(gdn.conv1d(mixed_qkv)[:, :, :seq_len])

    mixed_qkv = mixed_qkv.transpose(1, 2)
    query, key, value = torch.split(mixed_qkv, [gdn.key_dim, gdn.key_dim, gdn.value_dim], dim=-1)
    query = query.reshape(batch_size, seq_len, -1, gdn.head_k_dim)
    key = key.reshape(batch_size, seq_len, -1, gdn.head_k_dim)
    value = value.reshape(batch_size, seq_len, -1, gdn.head_v_dim)
    beta = b.sigmoid()
    # If the model is loaded in fp16, without the .float() here, A might be -inf
    g = -gdn.A_log.float().exp() * F.softplus(a.float() + gdn.dt_bias)
    if gdn.num_v_heads // gdn.num_k_heads > 1:
        query = query.repeat_interleave(gdn.num_v_heads // gdn.num_k_heads, dim=2)
        key = key.repeat_interleave(gdn.num_v_heads // gdn.num_k_heads, dim=2)
    # The fused single-token kernel of FLA has no backward, so ticks that need gradients
    # (group F in training) take the chunk kernel from the saved state instead.
    single = state and seq_len == 1 and not torch.is_grad_enabled()
    if single:
        core_attn_out, last_recurrent_state = gdn.recurrent_gated_delta_rule(
            query, key, value, g=g, beta=beta, initial_state=layer.recurrent_states,
            output_final_state=True, use_qk_l2norm_in_kernel=True,
        )
    else:
        core_attn_out, last_recurrent_state = gdn.chunk_gated_delta_rule(
            query, key, value, g=g, beta=beta, initial_state=layer.recurrent_states if state else None,
            output_final_state=cache_params is not None, use_qk_l2norm_in_kernel=True,
        )
    if cache_params is not None:
        layer.has_previous_state = True
        layer.recurrent_states = last_recurrent_state
        layer.is_recurrent_states_initialized = True

    core_attn_out = core_attn_out.reshape(-1, gdn.head_v_dim)
    z = z.reshape(-1, gdn.head_v_dim)
    core_attn_out = gdn.norm(core_attn_out, z)
    core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)
    return gdn.out_proj(core_attn_out)


def _qwen35_attn_pass1_and_cache(
    attn_mod: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: Optional[torch.Tensor],
    past_key_values: Any = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Run standard Qwen3_5Attention (or Qwen3Attention) in Pass 1 and return (out, (K, V))."""
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, attn_mod.head_dim)

    has_output_gate = hasattr(attn_mod, "config") and getattr(attn_mod.config, "attn_output_gate", False)
    q_raw = attn_mod.q_proj(hidden_states)
    if has_output_gate:
        query_states, gate = torch.chunk(
            q_raw.view(*input_shape, -1, attn_mod.head_dim * 2), 2, dim=-1
        )
        gate = gate.reshape(*input_shape, -1)
    else:
        query_states = q_raw
        gate = None

    query_states = attn_mod.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
    key_states = attn_mod.k_norm(attn_mod.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value_states = attn_mod.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    if past_key_values is not None:
        key_states, value_states = past_key_values.update(key_states, value_states, attn_mod.layer_idx)

    attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
        attn_mod.config._attn_implementation, eager_attention_forward
    )
    attn_output, _ = attention_interface(
        attn_mod,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not attn_mod.training else attn_mod.attention_dropout,
        scaling=attn_mod.scaling,
        **kwargs,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    if gate is not None:
        attn_output = attn_output * torch.sigmoid(gate)
    attn_output = attn_mod.o_proj(attn_output)
    return attn_output, (key_states, value_states)


def _windowed_pass2_attention(
    attn_mod: nn.Module,
    query_states: torch.Tensor,
    shared_key: torch.Tensor,
    shared_value: torch.Tensor,
    own_key: torch.Tensor,
    own_value: torch.Tensor,
    own_start: int,
    prefix: int,
    window: int,
    padding_mask: Optional[torch.Tensor],
    block_size: int = 512,
) -> torch.Tensor:
    """Loop-2 attention over the shared first-pass KV plus a window of Loop-2's own KV.

    A query at absolute position p attends to shared positions j <= p and to own positions
    with p - window < j <= p. `own_key` starts at absolute position `own_start`. Queries are
    processed in blocks so that the explicit mask stays bounded on long prefills.
    """
    eager = attn_mod.config._attn_implementation == "eager"
    interface = eager_attention_forward if eager else sdpa_attention_forward
    length, device = query_states.size(-2), query_states.device
    kept = padding_mask.bool() if padding_mask is not None else None

    def attend(queries, key, value, mask):
        part, _ = interface(
            attn_mod, queries, key, value, mask, dropout=0.0, scaling=attn_mod.scaling, is_causal=False
        )
        return part.transpose(1, 2)  # [B, heads, Q, D], blocks are joined along the query axis

    if length == 1 and prefix and kept is None:
        # One unpadded decode step: every cached shared position and the whole window qualify.
        return attend(
            query_states,
            torch.cat([shared_key, own_key], dim=-2),
            torch.cat([shared_value, own_value], dim=-2),
            None,
        ).transpose(1, 2)

    additive = torch.finfo(query_states.dtype).min
    outputs = []
    for lo in range(0, length, block_size):
        hi = min(lo + block_size, length)
        queries = torch.arange(prefix + lo, prefix + hi, device=device)
        first = max(0, prefix + lo - window + 1 - own_start)
        last = min(own_key.size(-2), prefix + hi - own_start)
        shared = torch.arange(prefix + hi, device=device)
        own = torch.arange(own_start + first, own_start + last, device=device)
        key = torch.cat([shared_key[:, :, : prefix + hi], own_key[:, :, first:last]], dim=-2)
        value = torch.cat([shared_value[:, :, : prefix + hi], own_value[:, :, first:last]], dim=-2)
        allowed = torch.cat(
            [
                queries[:, None] >= shared[None, :],
                (own[None, :] <= queries[:, None]) & (own[None, :] > queries[:, None] - window),
            ],
            dim=-1,
        )[None, None]
        if kept is not None:
            valid = torch.cat([kept[:, : prefix + hi], kept[:, own_start + first : own_start + last]], dim=-1)
            allowed = allowed & valid[:, None, None, :]
        mask = torch.zeros(allowed.shape, dtype=query_states.dtype, device=device).masked_fill(~allowed, additive)
        outputs.append(attend(query_states[:, :, lo:hi], key, value, mask))
    return torch.cat(outputs, dim=-2).transpose(1, 2)  # [B, Q, heads, D] like the attention interfaces


def _qwen35_attn_pass2(
    attn_mod: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: Optional[torch.Tensor],
    reused_kv: Optional[tuple[torch.Tensor, torch.Tensor]],
    cache: Optional[DynamicCache],
    q_lora: Optional[DepthLoRAAdapter] = None,
    o_lora: Optional[DepthLoRAAdapter] = None,
    attention_override: Optional[Callable] = None,
    window: Optional[dict] = None,
    window_size: int = 0,
    prefix: int = 0,
    padding_mask: Optional[torch.Tensor] = None,
    **kwargs: Any,
) -> torch.Tensor:
    """Compute Loop-2 attention with shared, independent or shared-plus-window keys and values."""
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, attn_mod.head_dim)

    has_output_gate = hasattr(attn_mod, "config") and getattr(attn_mod.config, "attn_output_gate", False)
    q_raw = _linear_with_lora(attn_mod.q_proj, hidden_states, q_lora)
    if has_output_gate:
        query_states, gate = torch.chunk(
            q_raw.view(*input_shape, -1, attn_mod.head_dim * 2), 2, dim=-1
        )
        gate = gate.reshape(*input_shape, -1)
    else:
        query_states = q_raw
        gate = None

    query_states = attn_mod.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
    cos, sin = position_embeddings
    if reused_kv is not None and not window_size:
        key_states, value_states = reused_kv
        query_states, _ = apply_rotary_pos_emb(query_states, query_states, cos, sin)
    else:
        key_states = attn_mod.k_norm(attn_mod.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = attn_mod.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        own_start = prefix
        if window_size:
            # Loop-2 keys and values of the last `window_size` positions, this chunk included.
            previous = window.get(attn_mod.layer_idx) if window is not None else None
            if previous is not None:
                key_states = torch.cat([previous[0], key_states], dim=-2)
                value_states = torch.cat([previous[1], value_states], dim=-2)
                own_start -= previous[0].size(-2)
                # The oldest buffered position lies outside the window of every new query.
                drop = max(previous[0].size(-2) - window_size + 1, 0)
                key_states, value_states = key_states[:, :, drop:], value_states[:, :, drop:]
                own_start += drop
            if window is not None:
                keep = max(key_states.size(-2) - window_size, 0)
                window[attn_mod.layer_idx] = (
                    key_states[:, :, keep:].detach(),
                    value_states[:, :, keep:].detach(),
                )
        elif cache is not None:
            key_states, value_states = cache.update(key_states, value_states, attn_mod.layer_idx)

    if window_size:
        if attention_override is not None:
            raise ValueError("A windowed second pass cannot take an attention override")
        attn_output = _windowed_pass2_attention(
            attn_mod,
            query_states,
            reused_kv[0],
            reused_kv[1],
            key_states,
            value_states,
            own_start,
            prefix,
            window_size,
            padding_mask,
        )
    else:
        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            attn_mod.config._attn_implementation, eager_attention_forward
        )
        attn_output, _ = (attention_override or attention_interface)(
            attn_mod,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not attn_mod.training else attn_mod.attention_dropout,
            scaling=attn_mod.scaling,
            **kwargs,
        )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    if gate is not None:
        attn_output = attn_output * torch.sigmoid(gate)
    attn_output = _linear_with_lora(attn_mod.o_proj, attn_output, o_lora)
    return attn_output


def chunked_cross_entropy_loss(
    hidden_states: torch.Tensor,
    lm_head: nn.Linear,
    labels: torch.Tensor,
    chunk_size: int = 512,
) -> torch.Tensor:
    """Memory-efficient chunked LM cross-entropy to avoid materializing [B, T, 248320] logits."""
    shift_hidden = hidden_states[..., :-1, :].contiguous().view(-1, hidden_states.size(-1))
    shift_labels = labels[..., 1:].contiguous().view(-1)
    valid_mask = shift_labels != -100
    total_valid = valid_mask.sum()
    if total_valid == 0:
        return hidden_states.sum() * 0.0

    total_loss = hidden_states.new_zeros((), dtype=torch.float32)
    n_tokens = shift_hidden.size(0)
    for start in range(0, n_tokens, chunk_size):
        end = min(start + chunk_size, n_tokens)
        h_chunk = shift_hidden[start:end]
        l_chunk = shift_labels[start:end]
        if (l_chunk != -100).any():
            logits_chunk = lm_head(h_chunk).float()
            total_loss = total_loss + F.cross_entropy(
                logits_chunk, l_chunk, ignore_index=-100, reduction="sum"
            )
    return total_loss / total_valid.float()


class SLHModelWrapper(nn.Module):
    """Wraps Qwen3_5ForCausalLM (or Qwen3ForCausalLM) with State-Decoupled Partial Recursion + Sparse FFN."""

    def __init__(self, base_model: nn.Module, slh_cfg: Optional[SLHConfig] = None):
        super().__init__()
        self.base_model = base_model
        self.slh_cfg = slh_cfg or SLHConfig()
        if self.slh_cfg.second_pass_window and not self.slh_cfg.reuse_loop2_kv:
            raise ValueError("second_pass_window extends the shared Loop-2 KV; it needs reuse_loop2_kv=True")
        if self.slh_cfg.second_pass_window is not None and self.slh_cfg.second_pass_window <= 0:
            raise ValueError("second_pass_window must be a positive number of positions")

        # Support both Qwen3_5ForCausalLM (base_model.model.layers) and Qwen3ForCausalLM
        self.text_model = base_model.model
        layers = self.text_model.layers
        n_layers = len(layers)

        # Default SMELT 25%-50%-25% partition
        if self.slh_cfg.core_start is None:
            self.slh_cfg.core_start = n_layers // 4
        if self.slh_cfg.core_end is None:
            self.slh_cfg.core_end = n_layers - (n_layers // 4)

        self.core_indices = list(range(self.slh_cfg.core_start, self.slh_cfg.core_end))
        ref_param = next(base_model.parameters())
        dtype = ref_param.dtype
        device = ref_param.device
        hidden_size = base_model.config.hidden_size

        # Zero-init core residual blend parameter (step 0 = exact identity to base model)
        self.gamma = nn.Parameter(torch.tensor(self.slh_cfg.init_gamma, dtype=torch.float32, device=device))

        # Per-core-layer Loop-2 Depth-wise LoRA adapters & FFN Skip Routers
        self.loop2_q_loras = nn.ModuleDict()
        self.loop2_o_loras = nn.ModuleDict()
        self.loop2_gdn_out_loras = nn.ModuleDict()
        self.loop2_mlp_down_loras = nn.ModuleDict()
        self.loop2_ffn_routers = nn.ModuleDict()

        for idx in self.core_indices:
            layer = layers[idx]
            key = str(idx)
            layer_type = getattr(layer, "layer_type", "full_attention")
            if layer_type == "full_attention":
                attn = layer.self_attn
                self.loop2_q_loras[key] = DepthLoRAAdapter(
                    attn.q_proj.in_features, attn.q_proj.out_features,
                    self.slh_cfg.lora_rank, self.slh_cfg.lora_alpha, dtype
                ).to(device)
                self.loop2_o_loras[key] = DepthLoRAAdapter(
                    attn.o_proj.in_features, attn.o_proj.out_features,
                    self.slh_cfg.lora_rank, self.slh_cfg.lora_alpha, dtype
                ).to(device)
            elif layer_type == "linear_attention":
                gdn = layer.linear_attn
                self.loop2_gdn_out_loras[key] = DepthLoRAAdapter(
                    gdn.out_proj.in_features, gdn.out_proj.out_features,
                    self.slh_cfg.lora_rank, self.slh_cfg.lora_alpha, dtype
                ).to(device)

            mlp = layer.mlp
            self.loop2_mlp_down_loras[key] = DepthLoRAAdapter(
                mlp.down_proj.in_features, mlp.down_proj.out_features,
                self.slh_cfg.lora_rank, self.slh_cfg.lora_alpha, dtype
            ).to(device)

            if self.slh_cfg.enable_ffn_skip:
                self.loop2_ffn_routers[key] = TokenFFNSkipRouter(
                    hidden_size, init_bias=self.slh_cfg.router_init_bias, dtype=dtype
                ).to(device)

        # Latent ticks (group F): one embedding per tick, one gate per tick, GDN layer and pass.
        self.tick_slots = [
            (idx, 1) for idx in range(n_layers)
            if getattr(layers[idx], "layer_type", "full_attention") == "linear_attention"
        ]
        self.tick_slots += [
            (idx, 2) for idx in self.core_indices
            if getattr(layers[idx], "layer_type", "full_attention") == "linear_attention"
        ]
        self.tick_embeds = self.tick_gates = None
        if self.slh_cfg.num_ticks:
            ids = list(self.slh_cfg.tick_token_ids[: self.slh_cfg.num_ticks])
            if len(ids) < self.slh_cfg.num_ticks:
                raise ValueError("num_ticks exceeds the number of tick token ids")
            self.tick_embeds = nn.Parameter(self.text_model.embed_tokens.weight[ids].detach().float().clone())
            self.tick_gates = nn.Parameter(torch.zeros(self.slh_cfg.num_ticks, len(self.tick_slots)))

    def freeze_base_for_lora_retrofitting(self, unfreeze_core_full_rank: bool = False) -> None:
        """Freeze base model weights, keeping SLH Loop-2 adapters/routers/gamma (and optionally Core) trainable"""
        for p in self.base_model.parameters():
            p.requires_grad = False
        if unfreeze_core_full_rank:
            for idx in self.core_indices:
                for p in self.text_model.layers[idx].parameters():
                    p.requires_grad = True
        for p in (self.gamma, self.tick_embeds, self.tick_gates):
            if p is not None:
                p.requires_grad = True
        for mod in (
            self.loop2_q_loras,
            self.loop2_o_loras,
            self.loop2_gdn_out_loras,
            self.loop2_mlp_down_loras,
            self.loop2_ffn_routers,
        ):
            for p in mod.parameters():
                p.requires_grad = True

    def _run_loop2_mlp_sparse(
        self,
        layer: nn.Module,
        normed_x: torch.Tensor,
        down_lora: DepthLoRAAdapter,
        router: Optional[TokenFFNSkipRouter],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Run Loop-2 MLP with STE sparse skipping (actual sparse gather in eval mode!)."""
        mlp = layer.mlp

        def _mlp_fn(inp: torch.Tensor) -> torch.Tensor:
            h = mlp.act_fn(mlp.gate_proj(inp)) * mlp.up_proj(inp)
            return _linear_with_lora(mlp.down_proj, h, down_lora)

        if router is None:
            return _mlp_fn(normed_x), None

        ste_mask, probs = router(normed_x)

        if not self.training:
            # True sparse execution at inference: skip FFN GEMM completely for masked-out tokens
            flat_x = normed_x.reshape(-1, normed_x.size(-1))
            flat_mask = (probs.reshape(-1) > 0.5)
            active_idx = flat_mask.nonzero(as_tuple=True)[0]
            out = torch.zeros_like(flat_x)
            if active_idx.numel():
                out[active_idx] = _mlp_fn(flat_x[active_idx])
            return out.view_as(normed_x), probs

        # Training path: STE mask keeps exact binary forward while passing gradients cleanly
        return ste_mask * _mlp_fn(normed_x), probs

    def _gdn(self, gdn: nn.Module, normed: torch.Tensor, cache: Any, mask: Optional[torch.Tensor]) -> torch.Tensor:
        """One Gated DeltaNet call; group F needs the variant that continues a cached prefix."""
        if self.slh_cfg.num_ticks:
            return gdn_forward(gdn, normed, cache, mask)
        return gdn(hidden_states=normed, cache_params=cache, attention_mask=mask)

    def _gdn_layer(self, idx: int, hidden_states: torch.Tensor, cache: Any, mask: Optional[torch.Tensor]) -> torch.Tensor:
        """Decoder layer with a Gated DeltaNet mixer, for the passes that run it through `gdn_forward`."""
        layer = self.text_model.layers[idx]
        residual = hidden_states
        hidden_states = self._gdn(layer.linear_attn, layer.input_layernorm(hidden_states), cache, mask)
        hidden_states = residual + hidden_states
        return hidden_states + layer.mlp(layer.post_attention_layernorm(hidden_states))

    def _outer_layer(
        self,
        idx: int,
        hidden_states: torch.Tensor,
        kv: Any,
        causal_mask: Optional[torch.Tensor],
        linear_attn_mask: Optional[torch.Tensor],
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        position_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Prelude or coda layer: the native decoder layer, routed through `gdn_forward` for group F."""
        layer = self.text_model.layers[idx]
        linear = getattr(layer, "layer_type", "full_attention") == "linear_attention"
        if linear and self.slh_cfg.num_ticks:
            return self._gdn_layer(idx, hidden_states, kv, linear_attn_mask)
        return layer(
            hidden_states,
            past_key_values=kv,
            position_embeddings=position_embeddings,
            attention_mask=linear_attn_mask if linear else causal_mask,
            position_ids=position_ids,
        )

    def _run_loop2_core_layer(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        causal_mask: Optional[torch.Tensor],
        linear_attn_mask: Optional[torch.Tensor],
        reused_kv_map: dict[int, tuple[torch.Tensor, torch.Tensor]],
        cache: Optional[DynamicCache],
        window: Optional[dict] = None,
        window_size: int = 0,
        prefix: int = 0,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        layer = self.text_model.layers[layer_idx]
        key = str(layer_idx)
        layer_type = getattr(layer, "layer_type", "full_attention")

        residual = hidden_states
        normed = layer.input_layernorm(hidden_states)

        if layer_type == "linear_attention":
            # Share the native mixer weights and kernels. Override just this call's
            # output projection, leaving the first pass and concurrent requests untouched.
            gdn = copy(layer.linear_attn)
            gdn._modules = gdn._modules.copy()
            gdn.out_proj = _AdjustedProjection(gdn.out_proj, self.loop2_gdn_out_loras[key])
            gdn_out = self._gdn(gdn, normed, cache, linear_attn_mask)
            hidden_states = residual + gdn_out
        else:
            attn_out = _qwen35_attn_pass2(
                layer.self_attn,
                hidden_states=normed,
                position_embeddings=position_embeddings,
                attention_mask=causal_mask,
                reused_kv=reused_kv_map.get(layer_idx),
                cache=cache,
                q_lora=self.loop2_q_loras[key],
                o_lora=self.loop2_o_loras[key],
                attention_override=getattr(self,"second_attention",None),
                window=window,
                window_size=window_size,
                prefix=prefix,
                padding_mask=padding_mask,
            )
            hidden_states = residual + attn_out

        # Loop-2 Sparse FFN
        residual = hidden_states
        normed_mlp = layer.post_attention_layernorm(hidden_states)
        router = self.loop2_ffn_routers[key] if self.slh_cfg.enable_ffn_skip else None
        if hasattr(self,"partitioned_experts"):
            mlp_out=self.partitioned_experts[key](normed_mlp,layer.mlp,self.loop2_mlp_down_loras[key])
            probs=None
        else:
            mlp_out, probs = self._run_loop2_mlp_sparse(
                layer, normed_mlp, self.loop2_mlp_down_loras[key], router
            )
        hidden_states = residual + mlp_out
        return hidden_states, probs

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        return_diagnostics: bool = False,
        use_cache: bool = False,
        past_key_values: Optional[SLHCache] = None,
        logits_to_keep: int = 0,
        inputs_embeds: Optional[torch.Tensor] = None,
        kv_read_only: bool = False,
        skip_head: bool = False,
    ) -> dict[str, Any]:
        """Forward pass implementing SMELT partial 2x loop with state-decoupled GDN/GQA & sparse FFN.

        `inputs_embeds`, `kv_read_only` and `skip_head` serve the ticks of group F (see `run_ticks`).
        """
        tm = self.text_model
        if input_ids is not None:
            inputs_embeds = tm.embed_tokens(input_ids)
        bsz, seq_len, _ = inputs_embeds.shape
        device = inputs_embeds.device

        split = self.slh_cfg.num_ticks > 0
        if past_key_values is not None or use_cache:
            if (self.training or labels is not None) and not split:
                raise ValueError("SLH decoding caches require eval mode and no labels")
            if past_key_values is None:
                past_key_values = SLHCache(DynamicCache(config=tm.config), DynamicCache(config=tm.config))
        first_cache = past_key_values.first if past_key_values is not None else None
        second_cache = past_key_values.second if past_key_values is not None else None
        # Ticks read the attention keys and values of the first pass without storing their own.
        kv = _ReadOnlyKV(first_cache) if kv_read_only else first_cache
        prefix = first_cache.get_seq_length() if first_cache is not None else None
        if prefix and labels is not None:
            # A continuation carries the labels of its own positions only.
            labels = labels[:, prefix:]
        prefix = prefix or 0
        # The native Transformers 5.6 GDN update consumes one new token when cached.
        if prefix and seq_len != 1 and hasattr(tm, "_update_linear_attn_mask") and not split:
            raise ValueError("Pass one new token per step after hybrid-model prefill")
        if attention_mask is not None and attention_mask.shape != (bsz, prefix + seq_len):
            raise ValueError("attention_mask must cover the cached prefix and the current input")
        cache_position = torch.arange(prefix, prefix + seq_len, device=device)
        position_ids = cache_position.unsqueeze(0).expand(bsz, -1)
        if hasattr(tm, "rotary_emb"):
            # Qwen3.5 uses 3D mRoPE position_ids [3, B, T] if mrope_interleaved else [B, T]
            rope_pos = (
                position_ids.unsqueeze(0).expand(3, -1, -1)
                if getattr(tm.config, "model_type", "") == "qwen3_5_text"
                else position_ids
            )
            position_embeddings = tm.rotary_emb(inputs_embeds, rope_pos)
        else:
            raise RuntimeError("Base text_model lacks rotary_emb")

        # Build causal mask for full-attention layers and 2D mask for linear_attention
        from transformers.masking_utils import create_causal_mask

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
        for idx in range(0, self.slh_cfg.core_start):
            hidden_states = self._outer_layer(
                idx, hidden_states, kv, causal_mask, linear_attn_mask, position_embeddings, position_ids
            )

        # 2. Core Pass 1 (r=1): standard weights + cache GQA (K^(1), V^(1))
        reused_kv_map: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        readout=getattr(self,"block_readout",None)
        anchors=[]
        for idx in self.core_indices:
            layer = layers[idx]
            layer_type = getattr(layer, "layer_type", "full_attention")
            if layer_type == "linear_attention":
                if self.slh_cfg.num_ticks:
                    hidden_states = self._gdn_layer(idx, hidden_states, first_cache, linear_attn_mask)
                else:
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
                    past_key_values=kv,
                )
                if self.slh_cfg.reuse_loop2_kv and self.slh_cfg.num_loops >= 2:
                    reused_kv_map[idx] = kv_pair
                hidden_states = residual + attn_out
                residual = hidden_states
                hidden_states = residual + layer.mlp(layer.post_attention_layernorm(hidden_states))

            if readout is not None and (idx-self.slh_cfg.core_start+1)%4==0:
                anchors.append(hidden_states)
        if readout is not None:
            values,keys=readout.prepare(anchors)
        h_pass1 = hidden_states

        # 3. Core Pass 2 (r=2): independent GDN state + reused GQA KV + sparse FFN
        h_loop = h_pass1
        router_probs_list: list[torch.Tensor] = []
        if self.slh_cfg.num_loops >= 2:
            for idx in self.core_indices:
                if readout is not None and (idx-self.slh_cfg.core_start)%4==0:
                    h_loop=readout(h_loop,values,keys,(idx-self.slh_cfg.core_start)//4)
                run_layer = partial(
                    self._run_loop2_core_layer, idx,
                    position_embeddings=position_embeddings,
                    causal_mask=causal_mask,
                    linear_attn_mask=linear_attn_mask,
                    reused_kv_map=reused_kv_map,
                    cache=second_cache,
                    window=past_key_values.window if past_key_values is not None else None,
                    window_size=self.slh_cfg.second_pass_window or 0,
                    prefix=prefix,
                    padding_mask=attention_mask,
                )
                if self.training and getattr(layers[idx], "gradient_checkpointing", False):
                    h_loop, probs = checkpoint(run_layer, h_loop, use_reentrant=False)
                else:
                    h_loop, probs = run_layer(h_loop)
                if probs is not None:
                    router_probs_list.append(probs)

            gate_scale = torch.tanh(self.gamma).to(h_pass1.dtype)
            hidden_states = h_pass1 + gate_scale * (h_loop - h_pass1)
        else:
            hidden_states = h_pass1

        # 4. Coda (fixed 1x)
        for idx in range(self.slh_cfg.core_end, len(layers)):
            hidden_states = self._outer_layer(
                idx, hidden_states, kv, causal_mask, linear_attn_mask, position_embeddings, position_ids
            )

        out: dict[str, Any] = {}
        if past_key_values is not None:
            out["past_key_values"] = past_key_values
        if skip_head:
            out["hidden_states"] = hidden_states
            return out
        hidden_states = tm.norm(hidden_states)

        lm_loss = None
        if labels is not None:
            if self.slh_cfg.use_chunked_ce:
                lm_loss = chunked_cross_entropy_loss(
                    hidden_states, self.base_model.lm_head, labels, chunk_size=self.slh_cfg.ce_chunk_size
                )
            else:
                logits = self.base_model.lm_head(hidden_states)
                out["logits"] = logits
                lm_loss = F.cross_entropy(
                    logits[..., :-1, :].contiguous().view(-1, logits.size(-1)).float(),
                    labels[..., 1:].contiguous().view(-1),
                    ignore_index=-100,
                )
        else:
            out["logits"] = self.base_model.lm_head(hidden_states[:, -logits_to_keep:, :])

        budget_loss = hidden_states.new_zeros((), dtype=torch.float32)
        mean_ffn_active = 1.0
        layer_rates = None
        if router_probs_list and (labels is not None or return_diagnostics):
            stacked = torch.stack(router_probs_list, dim=0)  # [L_core, B, T, 1]
            soft = stacked.float()
            hard = (soft > 0.5).float()
            active = hard + (soft - soft.detach())
            if linear_attn_mask is None:
                layer_rates = active.mean(dim=(1, 2, 3))
                has_tokens = True
            else:
                valid = linear_attn_mask.bool().unsqueeze(-1)
                count = valid.sum()
                layer_rates = (active * valid).sum(dim=(1, 2, 3)) / count.clamp_min(1)
                has_tokens = count > 0
            # Track both collapse directions. One global target permits layer specialization.
            gap = layer_rates.mean() - self.slh_cfg.target_ffn_active_ratio
            budget_loss = self.slh_cfg.budget_loss_weight * gap.square() * has_tokens
            if return_diagnostics:
                mean_ffn_active = layer_rates.mean().item()

        if lm_loss is not None:
            out["lm_loss"] = lm_loss
            out["budget_loss"] = budget_loss
            out["loss"] = lm_loss + budget_loss

        if return_diagnostics:
            out["diagnostics"] = {
                "gamma": float(self.gamma.item()),
                "tanh_gamma": float(torch.tanh(self.gamma).item()),
                "mean_ffn_active_ratio": mean_ffn_active,
                "layer_ffn_active_ratio": layer_rates.detach().tolist() if layer_rates is not None else [],
                "reused_gqa_layers": sorted(reused_kv_map.keys()),
                "num_reused_kv_tensors": 2 * len(reused_kv_map),
                "second_pass_window_bytes": (
                    sum(t.numel() * t.element_size() for pair in (past_key_values.window or {}).values() for t in pair)
                    if past_key_values is not None
                    else 0
                ),
            }
            if self.tick_gates is not None:
                gates = torch.tanh(self.tick_gates.detach().float())
                out["diagnostics"].update(tick_gate_abs_mean=gates.abs().mean().item(),
                                          tick_gate_abs_max=gates.abs().max().item())
        return out

    def _tick_layers(self, cache: SLHCache) -> list[Any]:
        return [getattr(cache, "first" if turn == 1 else "second").layers[idx] for idx, turn in self.tick_slots]

    def run_ticks(self, cache: SLHCache, attention_mask: Optional[torch.Tensor] = None) -> None:
        """Pass the tick embeddings through the model with read-only keys and values.

        After each tick every Gated DeltaNet recurrent state is blended with its value before the
        tick by a tanh gate (zero at initialisation, so nothing changes at Step 0); the
        convolution states are restored so that the next real token sees real left context.
        """
        gates = torch.tanh(self.tick_gates.float())
        batch = self._tick_layers(cache)[0].conv_states.shape[0]
        # The FP32 parameter enters the BF16 backbone in its own dtype, with or without autocast.
        embeds = self.tick_embeds.to(self.text_model.embed_tokens.weight.dtype)
        for tick in range(self.slh_cfg.num_ticks):
            slots = [(layer, layer.conv_states, layer.recurrent_states) for layer in self._tick_layers(cache)]
            self(
                inputs_embeds=embeds[tick][None, None].expand(batch, -1, -1),
                past_key_values=cache,
                use_cache=True,
                kv_read_only=True,
                skip_head=True,
                attention_mask=None
                if attention_mask is None
                else torch.cat([attention_mask, attention_mask[:, -1:]], dim=-1),
            )
            for slot, (layer, conv_states, recurrent_states) in enumerate(slots):
                layer.conv_states = conv_states
                moved = layer.recurrent_states.float() - recurrent_states.float()
                layer.recurrent_states = recurrent_states + (gates[tick, slot] * moved).to(recurrent_states.dtype)

    def forward_split(
        self,
        input_ids: torch.LongTensor,
        prompt_len: int,
        labels: torch.LongTensor,
        return_diagnostics: bool = False,
    ) -> dict[str, Any]:
        """Training and cached forward of group F: prompt prefill, ticks, then the answer with its loss.

        The prompt runs once without a loss, which leaves its keys, values and recurrent states in
        a cache; the ticks read them; the answer continues from the ticked states. Loss, tokens
        and labels are exactly those of the plain full-sequence forward.
        """
        config = self.text_model.config
        cache = SLHCache(DynamicCache(config=config), DynamicCache(config=config))
        self(input_ids=input_ids[:, : prompt_len - 1], past_key_values=cache, use_cache=True, skip_head=True)
        self.run_ticks(cache)
        return self(
            input_ids=input_ids[:, prompt_len - 1:], past_key_values=cache, labels=labels,
            return_diagnostics=return_diagnostics,
        )
