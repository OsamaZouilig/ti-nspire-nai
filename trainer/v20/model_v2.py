"""
nAI v2.0 PyTorch Model Architecture (~36M parameters, NSQ4 4-bit target):
  dim=512, hidden_dim=1408, n_layers=12, n_heads=8, n_kv_heads=2 (4:1 GQA),
  vocab_size=4096, max_seq_len=256, shared_weights=True, RMSNorm (eps=1e-5),
  SwiGLU, interleaved RoPE (theta=10000.0).

Matches nspire-llm/main.c bit-for-bit across embeddings, RoPE pairs, GQA, and FFN.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

Q4_MAGIC = 0x3451534E  # "NSQ4" little-endian
Q4_VERSION = 1
Q4_GROUP_SIZE = 32
Q4_BLOCK_BYTES = 18  # 2-byte fp16 scale + 16 packed nibble bytes (32 x 4-bit)


@dataclass
class LlamaV2Config:
    """Hyperparameters defining the 35.93M nAI v2.0 transformer architecture."""

    dim: int = 512
    hidden_dim: int = 1408
    n_layers: int = 12
    n_heads: int = 8
    n_kv_heads: int = 2
    vocab_size: int = 4096
    max_seq_len: int = 256
    shared_weights: bool = True
    norm_eps: float = 1e-5
    rope_theta: float = 10000.0


def build_v2_config(max_seq_len: int = 256) -> LlamaV2Config:
    """Return the verified 35.93M-parameter v2.0 configuration (GQA 4:1, V=4096)."""
    return LlamaV2Config(
        dim=512,
        hidden_dim=1408,
        n_layers=12,
        n_heads=8,
        n_kv_heads=2,
        vocab_size=4096,
        max_seq_len=max_seq_len,
        shared_weights=True,
        norm_eps=1e-5,
        rope_theta=10000.0,
    )


def expected_q4_file_size(cfg: Mapping[str, int]) -> int:
    """Compute exact byte size of an exported NSQ4 binary checkpoint."""
    dim = int(cfg["dim"])
    hidden_dim = int(cfg["hidden_dim"])
    n_layers = int(cfg["n_layers"])
    n_heads = int(cfg["n_heads"])
    n_kv_heads = int(cfg["n_kv_heads"])
    vocab_size = int(cfg["vocab_size"])
    shared = 1 if cfg.get("shared_weights", True) else 0
    kv_dim = (dim * n_kv_heads) // n_heads

    def q4_bytes(n_elems: int) -> int:
        return (n_elems // Q4_GROUP_SIZE) * Q4_BLOCK_BYTES

    total = 44  # 11 x int32 header
    total += q4_bytes(vocab_size * dim)
    per_layer = (
        2 * dim * 4
        + q4_bytes(dim * dim)
        + q4_bytes(kv_dim * dim)
        + q4_bytes(kv_dim * dim)
        + q4_bytes(dim * dim)
        + q4_bytes(hidden_dim * dim)
        + q4_bytes(dim * hidden_dim)
        + q4_bytes(hidden_dim * dim)
    )
    total += n_layers * per_layer
    total += dim * 4
    if not shared:
        total += q4_bytes(vocab_size * dim)
    return total


def expected_runstate_ram_bytes(cfg: Mapping[str, int]) -> int:
    """Estimate RunState dynamic buffer footprint (activations + INT8 KV cache + RoPE) in bytes."""
    dim = int(cfg["dim"])
    hidden_dim = int(cfg["hidden_dim"])
    n_layers = int(cfg["n_layers"])
    n_heads = int(cfg["n_heads"])
    n_kv_heads = int(cfg["n_kv_heads"])
    vocab_size = int(cfg["vocab_size"])
    seq_len = int(cfg.get("max_seq_len", cfg.get("seq_len", 256)))
    kv_dim = (dim * n_kv_heads) // n_heads
    head_size = dim // n_heads
    max_vec = max(dim, hidden_dim)
    kv_cache_elems = n_layers * seq_len * kv_dim
    kv_scale_elems = n_layers * seq_len
    rope_elems = seq_len * (head_size // 2)

    return (
        (3 * dim + 2 * hidden_dim + dim + 2 * kv_dim) * 4
        + max_vec
        + (max_vec // Q4_GROUP_SIZE) * 8
        + n_heads * seq_len * 4
        + vocab_size * 4
        + 2 * kv_cache_elems
        + 2 * kv_scale_elems * 4
        + 2 * rope_elems * 4
    )


def expected_total_ram_bytes(cfg: Mapping[str, int], tok_bytes: int = 60_000, ui_bytes: int = 200_000) -> int:
    """Estimate total CX II heap usage (NSQ4 weights + RunState + tokenizer + RGB565 UI)."""
    return expected_q4_file_size(cfg) + expected_runstate_ram_bytes(cfg) + tok_bytes + ui_bytes


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization computed in float32 for numerical stability."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


def precompute_rope(
    head_dim: int, max_seq_len: int, theta: float = 10000.0
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute cosine and sine tables matching nspire-llm/main.c RoPE layout."""
    half = head_dim // 2
    idx = torch.arange(0, half, dtype=torch.float32)
    freqs = 1.0 / (theta ** ((2.0 * idx) / float(head_dim)))
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    angles = torch.outer(positions, freqs)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(
    xq: torch.Tensor,
    xk: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply interleaved-pair Rotary Position Embeddings to query and key tensors."""
    cos_b = cos.unsqueeze(0).unsqueeze(2).to(xq.dtype)
    sin_b = sin.unsqueeze(0).unsqueeze(2).to(xq.dtype)

    xq_pairs = xq.reshape(*xq.shape[:-1], -1, 2)
    xq0, xq1 = xq_pairs[..., 0], xq_pairs[..., 1]
    xq_rot = torch.stack((xq0 * cos_b - xq1 * sin_b, xq0 * sin_b + xq1 * cos_b), dim=-1)

    xk_pairs = xk.reshape(*xk.shape[:-1], -1, 2)
    xk0, xk1 = xk_pairs[..., 0], xk_pairs[..., 1]
    xk_rot = torch.stack((xk0 * cos_b - xk1 * sin_b, xk0 * sin_b + xk1 * cos_b), dim=-1)

    return xq_rot.flatten(-2), xk_rot.flatten(-2)


def fake_quant_q4_ste(w: torch.Tensor, group_size: int = Q4_GROUP_SIZE) -> torch.Tensor:
    """Straight-Through Estimator matching export_v20.py Q4_0 block quantization bit-for-bit."""
    with torch.no_grad():
        w_f32 = w.detach().float().reshape(-1, group_size)
        amax = w_f32.abs().amax(dim=-1, keepdim=True)
        d = (amax / 7.0).to(torch.float16).float()
        inv_d = torch.where(d > 0.0, 1.0 / d, torch.zeros_like(d))
        q = torch.clamp(torch.round(w_f32 * inv_d), -8.0, 7.0)
        w_q = (q * d).reshape(w.shape).to(w.dtype)
    return w + (w_q - w).detach()


class Attention(nn.Module):
    """Grouped-Query Self-Attention with optional Q4_0 STE quantization-aware forward."""

    def __init__(self, cfg: LlamaV2Config) -> None:
        super().__init__()
        if cfg.dim % cfg.n_heads != 0:
            raise ValueError("dim must be divisible by n_heads")
        if cfg.n_heads % cfg.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")

        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.dim // cfg.n_heads
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.kv_mul = self.n_heads // self.n_kv_heads
        self.q4_qat = False

        self.wq = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.wk = nn.Linear(cfg.dim, self.kv_dim, bias=False)
        self.wv = nn.Linear(cfg.dim, self.kv_dim, bias=False)
        self.wo = nn.Linear(cfg.dim, cfg.dim, bias=False)

    def _linear(self, x: torch.Tensor, layer: nn.Linear) -> torch.Tensor:
        w = fake_quant_q4_ste(layer.weight) if self.q4_qat else layer.weight
        return F.linear(x, w)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        q = self._linear(x, self.wq).view(bsz, seq_len, self.n_heads, self.head_dim)
        k = self._linear(x, self.wk).view(bsz, seq_len, self.n_kv_heads, self.head_dim)
        v = self._linear(x, self.wv).view(bsz, seq_len, self.n_kv_heads, self.head_dim)

        q, k = apply_rope(q, k, cos, sin)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if self.kv_mul > 1:
            k = k.repeat_interleave(self.kv_mul, dim=1)
            v = v.repeat_interleave(self.kv_mul, dim=1)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self._linear(out, self.wo)


class FeedForward(nn.Module):
    """SwiGLU MLP block with optional Q4_0 STE quantization-aware linear layers."""

    def __init__(self, cfg: LlamaV2Config) -> None:
        super().__init__()
        self.q4_qat = False
        self.w1 = nn.Linear(cfg.dim, cfg.hidden_dim, bias=False)
        self.w2 = nn.Linear(cfg.hidden_dim, cfg.dim, bias=False)
        self.w3 = nn.Linear(cfg.dim, cfg.hidden_dim, bias=False)

    def _linear(self, x: torch.Tensor, layer: nn.Linear) -> torch.Tensor:
        w = fake_quant_q4_ste(layer.weight) if self.q4_qat else layer.weight
        return F.linear(x, w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self._linear(x, self.w1)) * self._linear(x, self.w3)
        return self._linear(h, self.w2)


class TransformerBlock(nn.Module):
    """Pre-norm residual transformer decoder layer (Attention + SwiGLU FFN)."""

    def __init__(self, cfg: LlamaV2Config) -> None:
        super().__init__()
        self.rms_att = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.attn = Attention(cfg)
        self.rms_ffn = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.ffn = FeedForward(cfg)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        x = x + self.attn(self.rms_att(x), cos, sin)
        x = x + self.ffn(self.rms_ffn(x))
        return x


class LlamaModel(nn.Module):
    """Llama-2 style decoder model with tied embeddings and optional Q4_0 STE QAT."""

    def __init__(self, cfg: LlamaV2Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.q4_qat = False
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.layers = nn.ModuleList(
            [TransformerBlock(cfg) for _ in range(cfg.n_layers)]
        )
        self.rms_final = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        if cfg.shared_weights:
            self.wcls = None
        else:
            self.wcls = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)

        head_dim = cfg.dim // cfg.n_heads
        cos, sin = precompute_rope(head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        res_std = 0.02 / math.sqrt(2.0 * cfg.n_layers)
        for layer in self.layers:
            nn.init.normal_(layer.attn.wo.weight, mean=0.0, std=res_std)
            nn.init.normal_(layer.ffn.w2.weight, mean=0.0, std=res_std)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def set_q4_qat(self, enabled: bool) -> None:
        """Enable or disable Q4_0 Straight-Through Estimator simulation across all weights."""
        self.q4_qat = enabled
        for layer in self.layers:
            layer.attn.q4_qat = enabled
            layer.ffn.q4_qat = enabled

    def forward(
        self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Run forward pass and optionally compute cross-entropy loss (ignoring -100)."""
        _, seq_len = idx.shape
        if seq_len > self.cfg.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_seq_len {self.cfg.max_seq_len}"
            )

        w_emb = fake_quant_q4_ste(self.token_emb.weight) if self.q4_qat else self.token_emb.weight
        x = F.embedding(idx, w_emb)
        cos = self.rope_cos[:seq_len]
        sin = self.rope_sin[:seq_len]

        for layer in self.layers:
            x = layer(x, cos, sin)

        x = self.rms_final(x)
        if self.wcls is None:
            logits = F.linear(x, w_emb)
        else:
            w_cls = fake_quant_q4_ste(self.wcls.weight) if self.q4_qat else self.wcls.weight
            logits = F.linear(x, w_cls)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-100,
            )
        return logits, loss

    def count_parameters(self) -> int:
        """Return total trainable scalar parameter count (reflecting weight tying)."""
        return sum(p.numel() for p in self.parameters())
