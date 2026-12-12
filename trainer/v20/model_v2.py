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
    return expected_q4_file_size(cfg) + expected_runstate_ram_bytes(cfg) + tok_bytes + ui_bytes


class RMSNorm(nn.Module):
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
    cos_b = cos.unsqueeze(0).unsqueeze(2).to(xq.dtype)
    sin_b = sin.unsqueeze(0).unsqueeze(2).to(xq.dtype)

    xq_pairs = xq.reshape(*xq.shape[:-1], -1, 2)
    xq0, xq1 = xq_pairs[..., 0], xq_pairs[..., 1]
    xq_rot = torch.stack((xq0 * cos_b - xq1 * sin_b, xq0 * sin_b + xq1 * cos_b), dim=-1)

    xk_pairs = xk.reshape(*xk.shape[:-1], -1, 2)
    xk0, xk1 = xk_pairs[..., 0], xk_pairs[..., 1]
    xk_rot = torch.stack((xk0 * cos_b - xk1 * sin_b, xk0 * sin_b + xk1 * cos_b), dim=-1)

    return xq_rot.flatten(-2), xk_rot.flatten(-2)


class Attention(nn.Module):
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

        self.wq = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.wk = nn.Linear(cfg.dim, self.kv_dim, bias=False)
        self.wv = nn.Linear(cfg.dim, self.kv_dim, bias=False)
        self.wo = nn.Linear(cfg.dim, cfg.dim, bias=False)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        q = self.wq(x).view(bsz, seq_len, self.n_heads, self.head_dim)
        k = self.wk(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim)
        v = self.wv(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim)

        q, k = apply_rope(q, k, cos, sin)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if self.kv_mul > 1:
            k = k.repeat_interleave(self.kv_mul, dim=1)
            v = v.repeat_interleave(self.kv_mul, dim=1)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.wo(out)


class FeedForward(nn.Module):
    def __init__(self, cfg: LlamaV2Config) -> None:
        super().__init__()
        self.w1 = nn.Linear(cfg.dim, cfg.hidden_dim, bias=False)
        self.w2 = nn.Linear(cfg.hidden_dim, cfg.dim, bias=False)
        self.w3 = nn.Linear(cfg.dim, cfg.hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class TransformerBlock(nn.Module):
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
    def __init__(self, cfg: LlamaV2Config) -> None:
        super().__init__()
        self.cfg = cfg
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

    def forward(
        self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        _, seq_len = idx.shape
        if seq_len > self.cfg.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_seq_len {self.cfg.max_seq_len}"
            )

        x = self.token_emb(idx)
        cos = self.rope_cos[:seq_len]
        sin = self.rope_sin[:seq_len]

        for layer in self.layers:
            x = layer(x, cos, sin)

        x = self.rms_final(x)
        if self.wcls is None:
            logits = F.linear(x, self.token_emb.weight)
        else:
            logits = self.wcls(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-100,
            )
        return logits, loss

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
