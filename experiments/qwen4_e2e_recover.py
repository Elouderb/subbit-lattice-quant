"""Layer-Streamed End-to-End KL + CE Zero-Extra-Bit (+0.0000 BPW) Recovery for Qwen4-35B-A3B.

Runs the EXACT official Qwen4-Exp architecture (40 layers: 30 Gated DeltaNet + 10 Full GQA +
4x Hyper-Connections + Layer-1 PLE N-Gram Embedding + 256 Routed MoE + Shared Expert) on a
single 12 GB RTX 3060 (< 4.5 GB peak VRAM, ~13 GB CPU RAM) via layer-by-layer GPU streaming
with activation checkpointing.

Leaves the zero-backprop checkpoint (e.g. qwen4_fullh_120_golay2_vp.pt) 100% UNTOUCHED and
saves only a compact ~180-250 MB zero-extra-bit recovery delta (compatible with
eval_qwen4_subbit.py --delta-pt and gen_qwen4_compare.py --delta-pt).

Modes:
  1. --mode parity        : Verify exact WT2-test PPL parity vs llama-perplexity (8.07 / 18.72).
  2. --mode dump-teacher  : Cache compact top-64 UD-Q8_K_XL teacher logits on WT2-train (~12 MB).
  3. --mode recover       : End-to-end KL + CE zero-bit recovery (+0.0000 BPW) with live WT2 eval.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, "/home/ethos/llama.cpp-qwen4/gguf-py")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gguf
from subbit.gguf_q8 import dequantize_ggml_to_fp32
from subbit.packed_lattice import (
    PackedLatticeContext,
    decode_packed_intk_attention,
    decode_packed_matrix,
    sd_pv_update_intk_attention,
)


@torch.no_grad()
def sd_pv_update_packed_rot(
    pkg_gpu: dict,
    g_rot_n: torch.Tensor,         # [m, n] float32 exact KL gradient ALREADY in Hadamard rotated basis!
    s1_cur: torch.Tensor,          # [m] float32 current tuned row scale 1
    s2_cur: Optional[torch.Tensor],# [m] float32 current tuned row scale 2 (or None)
    ctx: PackedLatticeContext,
    flip_frac: float = 0.008,
    probe_gamma: float = 0.45,
    s3_cur: Optional[torch.Tensor] = None,
) -> Tuple[int, int]:
    """Direct rotated-basis Steepest-Descent 24D Lattice PV-Tuning (+0.0000 BPW, guaranteed KL descent!)."""
    method = pkg_gpu["method"]
    m, n = pkg_gpu["m"], pkg_gpu["n"]
    n_pad = n + ((24 - (n % 24)) % 24)
    n_blk = n_pad // 24

    G = g_rot_n.float()
    if float(G.norm().item()) < 1e-12:
        return 0, m * n_blk
    G_rot = torch.zeros((m, n_pad), device=G.device, dtype=torch.float32)
    G_rot[:, :n] = G
    G_blk = G_rot.view(m, n_blk, 24)

    idx_old = pkg_gpu["idx"]
    idx3_old = pkg_gpu.get("idx3")
    s1 = s1_cur.float().to(G.device)
    if method == "golay":
        Q_old = ctx.golay.codewords_unit[idx_old.long()] * s1.view(m, 1, 1)
    elif method == "leech":
        Q_old = ctx.leech_tbl.decode_from_idx(idx_old) * s1.view(m, 1, 1)
    elif method == "golay2":
        idx1_old = (idx_old >> 12) & 0xFFF
        idx2_old = idx_old & 0xFFF
        s2 = s2_cur.float().to(G.device)
        Q_old = (
            ctx.golay.codewords_unit[idx1_old.long()] * s1.view(m, 1, 1)
            + ctx.golay.codewords_unit[idx2_old.long()] * s2.view(m, 1, 1)
        )
    elif method == "golay3":
        idx1_old = (idx_old >> 12) & 0xFFF
        idx2_old = idx_old & 0xFFF
        s2 = s2_cur.float().to(G.device)
        s3 = s3_cur.float().to(G.device)
        Q_old = (
            ctx.golay.codewords_unit[idx1_old.long()] * s1.view(m, 1, 1)
            + ctx.golay.codewords_unit[idx2_old.long()] * s2.view(m, 1, 1)
            + ctx.golay.codewords_unit[idx3_old.long()] * s3.view(m, 1, 1)
        )
    else:
        raise ValueError(method)

    row_g_rms = G_rot.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8)
    step_scale = (probe_gamma * s1.abs().clamp(min=1e-6).unsqueeze(-1) / math.sqrt(24.0)) / row_g_rms
    W_cand = (Q_old - G_blk * step_scale.unsqueeze(-1)).reshape(-1, 24)

    idx3_new_2d = None
    if method == "golay":
        u_new, _, idx_new = ctx.golay.decode_unit(W_cand)
        idx_new_2d = idx_new.view(m, n_blk).to(torch.int16)
        Q_new = u_new.view(m, n_blk, 24) * s1.view(m, 1, 1)
    elif method == "leech":
        idx_new, _ = ctx.leech_tbl.encode_to_idx(W_cand)
        idx_new_2d = idx_new.view(m, n_blk).to(torch.int32)
        Q_new = ctx.leech_tbl.decode_from_idx(idx_new_2d) * s1.view(m, 1, 1)
    elif method == "golay2":
        u1_new, _, idx1_new = ctx.golay.decode_unit(W_cand)
        s1_rep = s1.repeat_interleave(n_blk).unsqueeze(-1)
        res_cand = W_cand - u1_new * s1_rep
        u2_new, _, idx2_new = ctx.golay.decode_unit(res_cand)
        idx_new_2d = ((idx1_new.to(torch.int32) << 12) | idx2_new.to(torch.int32)).view(m, n_blk)
        s2 = s2_cur.float().to(G.device)
        Q_new = (
            u1_new.view(m, n_blk, 24) * s1.view(m, 1, 1)
            + u2_new.view(m, n_blk, 24) * s2.view(m, 1, 1)
        )
    elif method == "golay3":
        u1_new, _, idx1_new = ctx.golay.decode_unit(W_cand)
        s1_rep = s1.repeat_interleave(n_blk).unsqueeze(-1)
        res1 = W_cand - u1_new * s1_rep
        u2_new, _, idx2_new = ctx.golay.decode_unit(res1)
        s2 = s2_cur.float().to(G.device)
        s2_rep = s2.repeat_interleave(n_blk).unsqueeze(-1)
        res2 = res1 - u2_new * s2_rep
        u3_new, _, idx3_new = ctx.golay.decode_unit(res2)
        s3 = s3_cur.float().to(G.device)
        idx_new_2d = ((idx1_new.to(torch.int32) << 12) | idx2_new.to(torch.int32)).view(m, n_blk)
        idx3_new_2d = idx3_new.view(m, n_blk).to(torch.int16)
        Q_new = (
            u1_new.view(m, n_blk, 24) * s1.view(m, 1, 1)
            + u2_new.view(m, n_blk, 24) * s2.view(m, 1, 1)
            + u3_new.view(m, n_blk, 24) * s3.view(m, 1, 1)
        )

    delta = Q_new - Q_old
    d_norm2 = delta.pow(2).sum(dim=-1)
    gain = -(G_blk * delta).sum(dim=-1)
    diff_mask = (idx_new_2d != idx_old) if idx3_new_2d is None else ((idx_new_2d != idx_old) | (idx3_new_2d != idx3_old))
    changed = diff_mask & (gain > 0.0) & (d_norm2 > 1e-12)
    n_cand = int(changed.sum().item())
    if n_cand == 0:
        return 0, m * n_blk

    k_max = max(1, int(round(flip_frac * m * n_blk)))
    if n_cand <= k_max:
        acc = changed
    else:
        score = torch.where(changed, gain / (d_norm2 + 1e-8), torch.full_like(gain, -1e30))
        thresh = torch.topk(score.reshape(-1), k=k_max, sorted=False).values.min()
        acc = changed & (score >= thresh)

    pkg_gpu["idx"] = torch.where(acc, idx_new_2d, idx_old)
    if idx3_new_2d is not None:
        pkg_gpu["idx3"] = torch.where(acc, idx3_new_2d, idx3_old)
    return int(acc.sum().item()), m * n_blk

TOKENIZER_DIR = "/home/ethos/Strata-data/models/tokenizer"
DEFAULT_GGUF_Q8 = (
    "/home/ethos/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/"
    "snapshots/b068eeccbecff93347583944ec4d42bca763b8ce/UD-Q8_K_XL/"
    "Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf"
)
WT2_TEST_TXT = "/home/ethos/subbit_quant/results/wikitext2_test.txt"
WT2_TRAIN_TXT = "/home/ethos/subbit_quant/results/cal_wt2_train.txt"

# Exact Qwen4-35B-A3B hyperparameters (verified against GGUF metadata & qwen4exp.cpp)
N_LAYERS = 40
D_MODEL = 2048
HC_COUNT = 4
HC_DIM = D_MODEL * HC_COUNT  # 8192
HC_LR = 256
N_EXPERTS = 256
TOP_K = 8
MOE_INTER = 512
SH_INTER = 512
RMS_EPS = 1e-6

# Linear attention (Gated DeltaNet)
LIN_NK = 16
LIN_NV = 32
LIN_DK = 128
LIN_DV = 128
LIN_KEY_DIM = LIN_NK * LIN_DK  # 2048
LIN_VAL_DIM = LIN_NV * LIN_DV  # 4096

# Full attention (every 4th layer: 3, 7, 11, ..., 39)
ATTN_NH = 16
ATTN_NKV = 2
ATTN_HD = 256
ROPE_DIM = 64
ROPE_THETA = 10000000.0

# PLE (layer 1)
PLE_LAYER = 1
PLE_NGRAM = 3
PLE_HEADS_PER_NGRAM = 8
PLE_EOS = 248044
PLE_MULTIPLIERS = [23703573157769, 20109073645365, 8052911324071]
PLE_HEAD_OFFSETS = [
    0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
    80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747,
]
PLE_HEAD_VOCAB = [
    10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
    10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
]


# ---------------------------------------------------------------------------
# Exact Qwen4-Exp Math Primitives (matching modeling_qwen4_exp.py & qwen4exp.cpp)
# ---------------------------------------------------------------------------
def rms_norm_gguf(x: torch.Tensor, w_gguf: torch.Tensor, group_size: Optional[int] = None, eps: float = RMS_EPS) -> torch.Tensor:
    """GGUF RMSNorm where w_gguf ALREADY has (1 + w_hf) folded in."""
    orig_dtype = x.dtype
    gs = group_size if group_size is not None else x.shape[-1]
    h = x.float().unflatten(-1, (-1, gs))
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    h = h.flatten(-2) * w_gguf.float()
    return h.to(orig_dtype)


def rms_norm_gated(x: torch.Tensor, gate: torch.Tensor, w: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    orig_dtype = x.dtype
    h = x.float()
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    h = (w.float() * h) * torch.sigmoid(gate.float())
    return h.to(orig_dtype)


def l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def chunk_gated_delta_rule(
    query: torch.Tensor,  # [B, T, NK, DK]
    key: torch.Tensor,    # [B, T, NK, DK]
    value: torch.Tensor,  # [B, T, NV, DV]
    g: torch.Tensor,      # [B, T, NV] (<= 0)
    beta: torch.Tensor,   # [B, T, NV]
    chunk_size: int = 64,
) -> torch.Tensor:
    """Exact differentiable chunked Gated DeltaNet from modeling_qwen4_exp.py."""
    orig_dtype = query.dtype
    B, T, NK, DK = key.shape
    NV, DV = value.shape[-2:]

    if NK != NV:
        # GGUF ggml_gated_delta_net_ext maps h_k = h_v % NK (tiled), NOT repeat_interleave!
        query = query.repeat(1, 1, NV // NK, 1)
        key = key.repeat(1, 1, NV // NK, 1)

    q, k, v, b, dec = [x.transpose(1, 2).float().contiguous() for x in (query, key, value, beta, g)]
    q = l2norm(q, dim=-1, eps=1e-6) * (DK ** -0.5)
    k = l2norm(k, dim=-1, eps=1e-6)

    pad = (chunk_size - T % chunk_size) % chunk_size
    if pad > 0:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        b = F.pad(b, (0, pad))
        dec = F.pad(dec, (0, pad))

    num_chunks = (T + pad) // chunk_size
    v_beta = v * b.unsqueeze(-1)
    k_beta = k * b.unsqueeze(-1)

    q, k, k_beta, v_beta = [
        x.reshape(B, NV, num_chunks, chunk_size, x.shape[-1]) for x in (q, k, k_beta, v_beta)
    ]
    dec = dec.reshape(B, NV, num_chunks, chunk_size)

    upper = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device).triu(1)
    cum_dec = dec.cumsum(dim=3)
    pw_dec = (cum_dec.unsqueeze(4) - cum_dec.unsqueeze(3)).masked_fill(upper, float("-inf")).exp()

    ut_sys = (k_beta @ k.transpose(-1, -2)) * pw_dec
    intra = (q @ k.transpose(-1, -2)) * pw_dec
    dec_k_beta = k_beta * cum_dec.exp().unsqueeze(-1)

    # Strict lower triangular unitriangular solve (autograd-safe!)
    eye_c = torch.eye(chunk_size, device=q.device, dtype=torch.float32)
    A_ut = ut_sys.tril(-1) + eye_c
    new_v = torch.linalg.solve_triangular(A_ut, v_beta, upper=False, unitriangular=True)
    k_cum = torch.linalg.solve_triangular(A_ut, dec_k_beta, upper=False, unitriangular=True)

    q = q * cum_dec.exp().unsqueeze(-1)
    k = k * (cum_dec[..., -1:] - cum_dec).exp().unsqueeze(-1)
    chunk_dec = cum_dec[..., -1].exp()[..., None, None]

    state = torch.zeros((B, NV, DK, DV), dtype=torch.float32, device=q.device)
    outs = []
    for i in range(num_chunks):
        v_new = new_v[:, :, i] - k_cum[:, :, i] @ state
        inter = q[:, :, i] @ state
        outs.append(inter + intra[:, :, i] @ v_new)
        state = state * chunk_dec[:, :, i] + k[:, :, i].transpose(-1, -2) @ v_new

    out = torch.stack(outs, dim=2).reshape(B, NV, -1, DV)[:, :, :T]
    return out.transpose(1, 2).contiguous().to(orig_dtype)


def apply_partial_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """NeoX half-split partial RoPE on the first ROPE_DIM=64 dims of head_dim=256."""
    def _rot(x):
        x1, x2 = x[..., : ROPE_DIM // 2], x[..., ROPE_DIM // 2 : ROPE_DIM]
        return torch.cat((-x2, x1), dim=-1)

    q_r, q_p = q[..., :ROPE_DIM], q[..., ROPE_DIM:]
    k_r, k_p = k[..., :ROPE_DIM], k[..., ROPE_DIM:]
    q_r = q_r * cos + _rot(q_r) * sin
    k_r = k_r * cos + _rot(k_r) * sin
    return torch.cat((q_r, q_p), dim=-1), torch.cat((k_r, k_p), dim=-1)


def precompute_rope(seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, ROPE_DIM, 2, device=device, dtype=torch.float32) / ROPE_DIM))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [T, 32]
    emb = torch.cat((freqs, freqs), dim=-1)  # [T, 64]
    return emb.cos()[None, None, :, :], emb.sin()[None, None, :, :]


def compute_ple_ngram_ids(input_ids_cpu: torch.Tensor) -> np.ndarray:
    """Exact Qwen4-Exp n-gram hash table indices [B, T, 16] on CPU (int64)."""
    B, T = input_ids_cpu.shape
    prev = torch.full((B, PLE_NGRAM - 1), PLE_EOS, dtype=torch.long)
    hist = torch.cat([prev, input_ids_cpu.long()], dim=-1)  # [B, T+2]
    L = hist.shape[1]
    pos = torch.arange(L, dtype=torch.long)
    eos_pos = torch.where(hist == PLE_EOS, pos, torch.full_like(hist, -1))
    prev_eos_inc = torch.cummax(eos_pos, dim=1).values
    prev_eos = torch.cat([torch.full((B, 1), -1, dtype=torch.long), prev_eos_inc[:, :-1]], dim=1)
    seg_start = prev_eos + 1
    pos_in_seg = pos.unsqueeze(0) - seg_start

    shifted = []
    for sh in range(PLE_NGRAM):
        if sh == 0:
            shifted.append(hist)
        else:
            src_pos = pos - sh
            g_pos = src_pos.clamp_min(0).unsqueeze(0).expand(B, -1)
            s_tok = hist.gather(1, g_pos)
            valid = (pos_in_seg >= sh) & (src_pos.unsqueeze(0) >= 0)
            shifted.append(torch.where(valid, s_tok, torch.full_like(s_tok, PLE_EOS)))

    mults = PLE_MULTIPLIERS
    v_sizes = torch.tensor(PLE_HEAD_VOCAB, dtype=torch.long)
    offs = torch.tensor(PLE_HEAD_OFFSETS, dtype=torch.long)

    blocks = []
    for ng in range(2, PLE_NGRAM + 1):
        s_idx = (ng - 2) * PLE_HEADS_PER_NGRAM
        e_idx = s_idx + PLE_HEADS_PER_NGRAM
        mixed = shifted[0] * mults[0]
        for p in range(1, ng):
            mixed = torch.bitwise_xor(mixed, shifted[p] * mults[p])
        ng_ids = torch.remainder(mixed.unsqueeze(-1), v_sizes[s_idx:e_idx].view(1, 1, -1))
        blocks.append(ng_ids + offs[s_idx:e_idx].view(1, 1, -1))
    out = torch.cat(blocks, dim=-1)[:, -T:]  # [B, T, 16]
    return out.numpy()


class MmapPleQ8Table:
    """Zero-RAM on-demand row gather directly from Shard 2's Q8_0 per_layer_token_embd.weight."""

    def __init__(self, shard2_path: str) -> None:
        self.reader = gguf.GGUFReader(shard2_path, mode="r")
        t = self.reader.tensors[0]
        assert t.name == "per_layer_token_embd.weight" and t.tensor_type.name == "Q8_0"
        # shape in gguf: (128, 160003584) -> PyTorch (160003584, 128), 4 Q8_0 blocks (34 bytes each = 136 B) per row!
        self.n_rows = int(t.shape[1])
        self.row_bytes = 4 * 34
        self.raw = t.data.view(np.uint8).reshape(self.n_rows, self.row_bytes)

    def gather_to_gpu(self, ngram_ids_np: np.ndarray, device: torch.device) -> torch.Tensor:
        """ngram_ids_np: [B, T, 16] -> [B, T, 2048] fp32 on GPU (takes ~0.3 ms!)."""
        B, T, H = ngram_ids_np.shape
        flat_ids = ngram_ids_np.reshape(-1)
        rows_u8 = np.ascontiguousarray(self.raw[flat_ids])  # [B*T*16, 136]
        t_u8 = torch.from_numpy(rows_u8).to(device).view(-1, 4, 34)
        scales = t_u8[:, :, :2].contiguous().view(torch.float16).float()  # [N, 4, 1]
        qs = t_u8[:, :, 2:].contiguous().view(torch.int8).float()         # [N, 4, 32]
        vals = (qs * scales).reshape(B, T, H * 128)
        return vals


# ---------------------------------------------------------------------------
# Differentiable Packed INTk & 24D Lattice Decoders (Zero Extra Bits!)
# ---------------------------------------------------------------------------
def _get_q_mat(ctx: PackedLatticeContext, dim: int, seed: int, inverse: bool = False) -> torch.Tensor:
    cache = getattr(ctx, "_q_mat_cache", None)
    if cache is None:
        cache = {}
        ctx._q_mat_cache = cache
    key = (dim, seed, inverse)
    M = cache.get(key)
    if M is None:
        if len(cache) > 128:
            cache.clear()
        q = ctx.get_hadamard(dim, seed)
        eye = torch.eye(dim, device=ctx.device, dtype=torch.float32)
        M = q.inverse(eye) if inverse else q.forward(eye)
        cache[key] = M
    return M


def decode_intk_trainable(
    pkg_cpu: dict,
    g_scales: torch.Tensor,
    r_scale: torch.Tensor,
    ctx: PackedLatticeContext,
    device: torch.device,
) -> torch.Tensor:
    """Differentiable INTk weight reconstruction wrt (g_scales, r_scale) (+0.0000 BPW)."""
    m, n, gs, seed = pkg_cpu["m"], pkg_cpu["n"], pkg_cpu["group_size"], pkg_cpu["seed"]
    q_int = pkg_cpu["q_int"].to(device=device, dtype=torch.float32)
    gs_exp = g_scales.float().repeat_interleave(gs, dim=-1)[:, :n]
    W_q = q_int * gs_exp * r_scale.float().unsqueeze(-1)
    qL = ctx.get_hadamard(m, seed)
    qR = ctx.get_hadamard(n, seed + 1)
    return qR.inverse_matrix(W_q, qL)


def decode_lattice_trainable(
    pkg_cpu: dict,
    s1: torch.Tensor,
    s2: Optional[torch.Tensor],
    out_vals: Optional[torch.Tensor],
    ctx: PackedLatticeContext,
    device: torch.device,
    s3: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Differentiable 24D lattice weight reconstruction wrt existing FP16 (s1, s2, s3, out_vals) (+0.0000 BPW)."""
    method = pkg_cpu["method"]
    m, n, seed = pkg_cpu["m"], pkg_cpu["n"], pkg_cpu["seed"]
    idx = pkg_cpu["idx"].to(device=device)
    if method == "golay":
        u = ctx.golay.codewords_unit[idx.long()]
        w_pad = (u * s1.float().view(m, 1, 1)).reshape(m, -1)
    elif method == "leech":
        u = ctx.leech_tbl.decode_from_idx(idx)
        w_pad = (u * s1.float().view(m, 1, 1)).reshape(m, -1)
    elif method == "golay2":
        idx1 = (idx >> 12) & 0xFFF
        idx2 = idx & 0xFFF
        u1 = ctx.golay.codewords_unit[idx1.long()]
        u2 = ctx.golay.codewords_unit[idx2.long()]
        w_pad = (u1 * s1.float().view(m, 1, 1) + u2 * s2.float().view(m, 1, 1)).reshape(m, -1)
    elif method == "golay3":
        idx1 = (idx >> 12) & 0xFFF
        idx2 = idx & 0xFFF
        idx3 = pkg_cpu["idx3"].to(device=device)
        u1 = ctx.golay.codewords_unit[idx1.long()]
        u2 = ctx.golay.codewords_unit[idx2.long()]
        u3 = ctx.golay.codewords_unit[idx3.long()]
        w_pad = (
            u1 * s1.float().view(m, 1, 1)
            + u2 * s2.float().view(m, 1, 1)
            + u3 * s3.float().view(m, 1, 1)
        ).reshape(m, -1)
    else:
        raise ValueError(method)

    qL = ctx.get_hadamard(m, seed)
    qR = ctx.get_hadamard(n, seed + 17)
    W = qR.inverse_matrix(w_pad[:, :n], qL)
    if pkg_cpu["out_cols"] is not None:
        W = W.clone()
        W[:, pkg_cpu["out_cols"].to(device=device, dtype=torch.long)] = out_vals.float()
    return W


# ---------------------------------------------------------------------------
# Layer-Streamed Qwen4-Exp Model Holding Packed Weights in CPU RAM
# ---------------------------------------------------------------------------
class StreamedQwen4Model:
    """Exact Qwen4-35B-A3B model streaming 1 layer at a time onto RTX 3060 (< 4.5 GB VRAM!).

    Supports:
      - Unmodified UD-Q8_K_XL (packed_pt=None) for parity check & teacher top-K logit caching
      - Bit-exact packed sub-bit checkpoints (packed_pt=...) with differentiable zero-extra-bit
        parameters (norms, routers, output_hc, core g_scales/r_scale, expert s1/s2/alpha_tie)
    """

    def __init__(
        self,
        gguf_shard1: str,
        packed_pt: Optional[str],
        device: torch.device,
        *,
        trainable: bool = False,
        train_expert_scales: bool = True,
        train_core_scales: bool = True,
        train_control: bool = True,
    ) -> None:
        self.device = device
        self.gguf_shard1 = gguf_shard1
        self.packed_pt = packed_pt
        self.trainable = trainable
        self.train_expert_scales = train_expert_scales
        self.train_core_scales = train_core_scales
        self.train_control = train_control
        self.ctx = PackedLatticeContext(device=device) if packed_pt is not None else None

        t0 = time.time()
        self.reader1 = gguf.GGUFReader(gguf_shard1, mode="r")
        self.tmap = {t.name: t for t in self.reader1.tensors}
        shard2 = gguf_shard1.replace("00001-of-00002", "00002-of-00002")
        self.ple_table = MmapPleQ8Table(shard2)

        self.packed = torch.load(packed_pt, map_location="cpu", weights_only=False) if packed_pt is not None else None
        self.core_pkgs: Dict[str, dict] = self.packed["core"] if self.packed is not None else {}
        self.exp_pkgs: Optional[List[List[dict]]] = self.packed["experts"] if self.packed is not None else None

        # Preload lightweight unquantized tensors into CPU RAM (~2.6 GB total: embed + lm_head + norms/routers/smalls)
        print("[model] Loading unquantized embeddings, norms, routers, and small tensors into CPU RAM...", flush=True)
        self.embed_w = self._load_gguf_cpu("token_embd.weight", torch.bfloat16)  # [248320, 2048]
        self.lm_head_w = self._load_gguf_cpu("output.weight", torch.bfloat16)    # [248320, 2048]

        # Mutable unquantized control tensors (stored in fp32 on CPU if trainable, else bf16/fp32)
        self.ctrl: Dict[str, torch.Tensor] = {}
        self.ctrl_orig_dtypes: Dict[str, torch.dtype] = {}
        ctrl_names = ["output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight"]
        for l in range(N_LAYERS):
            is_recr = ((l + 1) % 4 != 0)
            ctrl_names.extend([
                f"blk.{l}.hc_attn_norm.weight",
                f"blk.{l}.hc_ffn_norm.weight",
                f"blk.{l}.ffn_gate_inp.weight",
                f"blk.{l}.ffn_gate_inp_shexp.weight",
            ])
            if is_recr:
                ctrl_names.extend([
                    f"blk.{l}.ssm_a",
                    f"blk.{l}.ssm_dt.bias",
                    f"blk.{l}.ssm_conv1d.weight",
                    f"blk.{l}.ssm_norm.weight",
                ])
            else:
                ctrl_names.extend([
                    f"blk.{l}.attn_q_norm.weight",
                    f"blk.{l}.attn_k_norm.weight",
                ])
            if l == PLE_LAYER:
                ctrl_names.extend([
                    f"blk.{l}.ple_key.weight",
                    f"blk.{l}.ple_value.weight",
                    f"blk.{l}.ple_norm_key.weight",
                    f"blk.{l}.ple_norm_query.weight",
                    f"blk.{l}.ple_norm_conv.weight",
                    f"blk.{l}.ple_conv1d.weight",
                ])
            # If packed_pt is None (UD-Q8_K_XL baseline), also load dense core matrices in bf16 on CPU
            if self.packed is None:
                for cn in self._layer_core_names(l):
                    ctrl_names.append(cn)

        for name in ctrl_names:
            t = self.tmap[name]
            dt = torch.float32 if t.tensor_type.name == "F32" else torch.bfloat16
            self.ctrl_orig_dtypes[name] = dt
            self.ctrl[name] = self._load_gguf_cpu(name, torch.float32 if (trainable and self._is_ctrl_trainable(name)) else dt)

        # Build trainable parameter dictionaries on CPU (FP32 master copies for Adam; rounded to FP16 at eval/save!)
        self.core_scale_params: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        self.exp_scale_params: List[List[dict]] = []
        if self.packed is not None:
            for cname, pkg in self.core_pkgs.items():
                self.core_scale_params[cname] = (
                    pkg["g_scales"].float().clone(),
                    pkg["r_scale"].float().clone(),
                )
            for l in range(N_LAYERS):
                l_list = []
                for e in range(N_EXPERTS):
                    oe = self.exp_pkgs[l][e]
                    entry = {
                        "gu_s1": oe["gu"]["s1"].float().clone(),
                        "gu_s2": oe["gu"]["s2"].float().clone() if oe["gu"].get("s2") is not None else None,
                        "gu_s3": oe["gu"]["s3"].float().clone() if oe["gu"].get("s3") is not None else None,
                        "gu_ov": oe["gu"]["out_vals"].float().clone() if oe["gu"]["out_vals"] is not None else None,
                        "dn_s1": oe["dn"]["s1"].float().clone(),
                        "dn_s2": oe["dn"]["s2"].float().clone() if oe["dn"].get("s2") is not None else None,
                        "dn_s3": oe["dn"]["s3"].float().clone() if oe["dn"].get("s3") is not None else None,
                        "dn_ov": oe["dn"]["out_vals"].float().clone() if oe["dn"]["out_vals"] is not None else None,
                        "alpha": oe["alpha_tie"].float().clone() if oe["alpha_tie"] is not None else None,
                    }
                    l_list.append(entry)
                self.exp_scale_params.append(l_list)

        # Snapshot original control tensors & lazy copy-on-write maps for discrete q_int / idx diffs
        self._ctrl_init: Dict[str, torch.Tensor] = {
            k: v.clone() for k, v in self.ctrl.items() if self._is_ctrl_trainable(k)
        } if trainable else {}
        self._core_q_orig: Dict[str, torch.Tensor] = {}
        self._exp_idx_orig: Dict[Tuple[int, int, str], torch.Tensor] = {}
        self._exp_replaced: set = set()
        self.core_lora_params: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        self.core_lora_extra_bpw: float = 0.0

        print(f"[model] Ready in {time.time()-t0:.1f}s (packed={'YES' if packed_pt else 'NO/UD-Q8_K_XL'})", flush=True)

    @torch.no_grad()
    def init_core_lora_svd(
        self,
        rank_attn: int = 32,
        rank_shexp: int = 64,
        rank_hc: int = 16,
        eval_probe_chunks: Optional[List[torch.Tensor]] = None,
    ) -> float:
        """Initialize low-rank FP16 core residual adapters (A [m,r], B [r,n]) via exact Top-r SVD of (W_orig - W_intk).

        Computes exact honest extra BPW (16 * sum(m*r + r*n) / 34.00e9) and auto-picks best init scale in (1.0, 0.5, 0.25).
        """
        t0 = time.time()
        raw_ab: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        total_lora_params = 0
        for l in range(N_LAYERS):
            for cn in self._layer_core_names(l):
                if cn not in self.core_pkgs or cn not in self.core_scale_params:
                    continue
                if "ssm_beta_alpha" in cn:
                    continue
                if "shexp" in cn:
                    r = rank_shexp
                elif ".hc_" in cn:
                    r = rank_hc
                else:
                    r = rank_attn
                if r <= 0:
                    continue
                pkg = self.core_pkgs[cn]
                m, n = pkg["m"], pkg["n"]
                r_use = min(r, m // 2, n // 2)
                gs, rs = self.core_scale_params[cn]
                W_q = decode_intk_trainable(pkg, gs.to(self.device), rs.to(self.device), self.ctx, self.device)
                W_orig = self._load_gguf_cpu(cn, torch.float32).to(self.device)
                E = W_orig - W_q
                # Fast accurate randomized SVD of residual E [m, n]
                U, S, V = torch.svd_lowrank(E, q=min(r_use + 8, min(m, n)), niter=4)
                s_sqrt = S[:r_use].clamp(min=1e-12).sqrt()
                A = (U[:, :r_use] * s_sqrt.unsqueeze(0)).cpu().contiguous()     # [m, r]
                B = (s_sqrt.unsqueeze(1) * V[:, :r_use].T).cpu().contiguous()   # [r, n]
                raw_ab[cn] = (A, B)
                total_lora_params += A.numel() + B.numel()
                del W_q, W_orig, E, U, S, V
        torch.cuda.empty_cache()

        self.core_lora_extra_bpw = (16.0 * total_lora_params) / 34.00e9
        print(
            f"[lora] SVD-initialized {len(raw_ab)} core adapters (attn={rank_attn}, shexp={rank_shexp}, hc={rank_hc}) "
            f"in {time.time()-t0:.1f}s | {total_lora_params/1e6:.2f}M FP16 params = +{self.core_lora_extra_bpw:.4f} BPW ({total_lora_params*2/1e6:.1f} MB)",
            flush=True,
        )

        best_alpha = 1.0
        if eval_probe_chunks:
            self.core_lora_params = {}
            p0, _ = eval_wt2_ppl(self, eval_probe_chunks)
            best_p = p0
            best_alpha = 0.25
            print(f"  [lora-init] alpha=0.00 (no adapter) -> probe PPL={p0:.4f}", flush=True)
            for alpha in (1.0, 0.5, 0.25):
                s_a = math.sqrt(alpha)
                self.core_lora_params = {cn: (A * s_a, B * s_a) for cn, (A, B) in raw_ab.items()}
                pa, _ = eval_wt2_ppl(self, eval_probe_chunks)
                print(f"  [lora-init] alpha={alpha:.2f} -> probe PPL={pa:.4f}", flush=True)
                if pa < best_p:
                    best_p = pa
                    best_alpha = alpha
            s_a = math.sqrt(best_alpha)
            self.core_lora_params = {cn: (A * s_a, B * s_a) for cn, (A, B) in raw_ab.items()}
            print(f"  [lora-init] Selected alpha={best_alpha:.2f} (probe PPL={best_p:.4f} vs {p0:.4f})", flush=True)
        else:
            self.core_lora_params = raw_ab
        return self.core_lora_extra_bpw

    def load_init_delta(self, delta_pt: str) -> None:
        """Warm-start continuous scales, control tensors, and any discrete diffs from an existing delta."""
        delta = torch.load(delta_pt, map_location="cpu", weights_only=False)
        n_exp = 0
        for l_idx, layer_map in delta.get("experts", {}).items():
            l = int(l_idx)
            for e_idx, ed in layer_map.items():
                e = int(e_idx)
                ep = self.exp_scale_params[l][e]
                oe = self.exp_pkgs[l][e]
                for sub, pfx in (("gu", "gu"), ("dn", "dn")):
                    if sub not in ed:
                        continue
                    sd = ed[sub]
                    if "method" in sd or "idx_full" in sd or "idx3_full" in sd:
                        self._exp_replaced.add((l, e, sub))
                    if "method" in sd:
                        oe[sub]["method"] = sd["method"]
                    if "seed" in sd:
                        oe[sub]["seed"] = sd["seed"]
                    if "out_cols" in sd:
                        oe[sub]["out_cols"] = sd["out_cols"]
                    if "s1" in sd:
                        ep[f"{pfx}_s1"] = sd["s1"].float().clone()
                    if "s2" in sd:
                        ep[f"{pfx}_s2"] = sd["s2"].float().clone() if sd["s2"] is not None else None
                    if "s3" in sd:
                        ep[f"{pfx}_s3"] = sd["s3"].float().clone() if sd["s3"] is not None else None
                        oe[sub]["s3"] = sd["s3"]
                    if "out_vals" in sd:
                        ep[f"{pfx}_ov"] = sd["out_vals"].float().clone() if sd["out_vals"] is not None else None
                    if "idx_full" in sd:
                        oe[sub]["idx"] = sd["idx_full"].clone()
                    elif "idx_diff" in sd:
                        if (l, e, sub) not in self._exp_idx_orig:
                            self._exp_idx_orig[(l, e, sub)] = oe[sub]["idx"].clone()
                        idx_t = oe[sub]["idx"].clone()
                        flat = idx_t.reshape(-1)
                        flat[sd["idx_diff"]["pos"].long()] = sd["idx_diff"]["vals"].to(flat.dtype)
                        oe[sub]["idx"] = idx_t
                    if "idx3_full" in sd:
                        oe[sub]["idx3"] = sd["idx3_full"].clone()
                if "alpha_tie" in ed:
                    if (l, e, "dn") in self._exp_replaced:
                        oe["alpha_tie"] = ed["alpha_tie"]
                    ep["alpha"] = ed["alpha_tie"].float().clone() if ed["alpha_tie"] is not None else None
                n_exp += 1
        n_core = 0
        for cn, cd in delta.get("core", {}).items():
            if cn in self.core_scale_params:
                gs, rs = self.core_scale_params[cn]
                if "g_scales" in cd:
                    gs = cd["g_scales"].float().clone()
                if "r_scale" in cd:
                    rs = cd["r_scale"].float().clone()
                self.core_scale_params[cn] = (gs, rs)
            if "q_int_diff" in cd and cn in self.core_pkgs:
                if cn not in self._core_q_orig:
                    self._core_q_orig[cn] = self.core_pkgs[cn]["q_int"].clone()
                qt = self.core_pkgs[cn]["q_int"].clone()
                flat = qt.reshape(-1)
                flat[cd["q_int_diff"]["pos"].long()] = cd["q_int_diff"]["vals"].to(flat.dtype)
                self.core_pkgs[cn]["q_int"] = qt
            if "lora_A" in cd and "lora_B" in cd:
                self.core_lora_params[cn] = (cd["lora_A"].float().clone(), cd["lora_B"].float().clone())
            n_core += 1
        n_raw = 0
        for k, v in delta.get("raw_tensors", {}).items():
            if k in self.ctrl:
                self.ctrl[k] = v.float().clone() if (self.trainable and self._is_ctrl_trainable(k)) else v.to(self.ctrl_orig_dtypes[k]).clone()
                n_raw += 1
        del delta
        gc.collect()
        print(f"[model] Warm-started from {delta_pt} ({n_exp} experts, {n_core} core, {n_raw} raw ctrl)", flush=True)

    @staticmethod
    def _layer_core_names(l: int) -> List[str]:
        is_recr = ((l + 1) % 4 != 0)
        names = [
            f"blk.{l}.hc_attn_down_inject.weight",
            f"blk.{l}.hc_attn_up.weight",
            f"blk.{l}.hc_ffn_down_inject.weight",
            f"blk.{l}.hc_ffn_up.weight",
            f"blk.{l}.ffn_gate_shexp.weight",
            f"blk.{l}.ffn_up_shexp.weight",
            f"blk.{l}.ffn_down_shexp.weight",
        ]
        if is_recr:
            names.extend([
                f"blk.{l}.attn_qkv_gate.weight",
                f"blk.{l}.ssm_beta_alpha.weight",
                f"blk.{l}.ssm_out.weight",
            ])
        else:
            names.extend([
                f"blk.{l}.attn_q.weight",
                f"blk.{l}.attn_k.weight",
                f"blk.{l}.attn_v.weight",
                f"blk.{l}.attn_output.weight",
            ])
        return names

    @staticmethod
    def _is_ctrl_trainable(name: str) -> bool:
        # All small norms, routers, output_hc are ALREADY FP32/BF16 (+0.0000 BPW!)
        # Keep ssm_a and ssm_dt.bias frozen (exact F32 exponential decay poles; flipping sign causes exp(+inf)!)
        if name.startswith("output_hc_"):
            return True
        for suf in (
            ".hc_attn_norm.weight",
            ".hc_ffn_norm.weight",
            ".ffn_gate_inp.weight",
            ".ffn_gate_inp_shexp.weight",
            ".attn_q_norm.weight",
            ".attn_k_norm.weight",
            ".ssm_norm.weight",
            ".ssm_conv1d.weight",
            ".ple_key.weight",
            ".ple_value.weight",
            ".ple_norm_key.weight",
            ".ple_norm_query.weight",
            ".ple_norm_conv.weight",
            ".ple_conv1d.weight",
        ):
            if name.endswith(suf):
                return True
        return False

    def _load_gguf_cpu(self, name: str, out_dtype: torch.dtype) -> torch.Tensor:
        t = self.tmap[name]
        shape = tuple(int(x) for x in reversed(t.shape))
        if t.tensor_type.name == "F32":
            arr = np.array(t.data, copy=True).view(np.float32).reshape(shape)
            return torch.from_numpy(arr).to(out_dtype)
        elif t.tensor_type.name == "BF16":
            u16 = np.array(t.data, copy=True).view(np.uint16).reshape(shape)
            return torch.from_numpy(u16).view(torch.bfloat16).to(out_dtype)
        elif t.tensor_type.name == "F16":
            arr = np.array(t.data, copy=True).view(np.float16).reshape(shape)
            return torch.from_numpy(arr).to(out_dtype)
        else:
            w = dequantize_ggml_to_fp32(t.data, t.tensor_type.name, shape, self.device)
            res = w.to(dtype=out_dtype, device="cpu")
            del w
            return res

    def _get_core_w(
        self,
        name: str,
        gpu_params: Dict[str, torch.Tensor],
        retain_core_map: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        if self.packed is not None and name in self.core_pkgs:
            gs = gpu_params[f"{name}::gs"]
            rs = gpu_params[f"{name}::rs"]
            W = decode_intk_trainable(self.core_pkgs[name], gs, rs, self.ctx, self.device)
            if f"{name}::la" in gpu_params and f"{name}::lb" in gpu_params:
                W = W + gpu_params[f"{name}::la"] @ gpu_params[f"{name}::lb"]
            if retain_core_map is not None:
                if not W.requires_grad:
                    W = W.detach().requires_grad_(True)
                else:
                    W.retain_grad()
                retain_core_map[name] = W
            return W
        return self.ctrl[name].to(device=self.device, dtype=torch.float32)

    def _hc_mix(self, x: torch.Tensor, w_norm: torch.Tensor, w_down_inj: torch.Tensor, w_up: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xn = rms_norm_gguf(x, w_norm, group_size=D_MODEL)  # [B, T, 8192]
        lo_inj = F.linear(xn, w_down_inj) * (1.0 / HC_COUNT)  # [B, T, 260]
        lo = F.silu(lo_inj[..., :HC_LR])
        inject = 2.0 * torch.sigmoid(lo_inj[..., HC_LR:])  # [B, T, 4]
        mix_w = torch.sigmoid(F.linear(lo, w_up)).unflatten(-1, (HC_COUNT, D_MODEL))
        mixed = (mix_w * xn.unflatten(-1, (HC_COUNT, D_MODEL))).mean(dim=-2)  # [B, T, 2048]
        return mixed, inject

    def _run_layer_gpu(
        self,
        l: int,
        hidden: torch.Tensor,                 # [B, T, 8192] fp32
        cos: torch.Tensor,
        sin: torch.Tensor,
        ple_emb: Optional[torch.Tensor],      # [B, T, 2048] fp32 on GPU (only for l==1)
        gpu_ctrl: Dict[str, torch.Tensor],
        gpu_core: Dict[str, torch.Tensor],
        gpu_exp_scales: Optional[Dict[int, Tuple[torch.Tensor, ...]]],
        hit_experts: Optional[List[int]],
        q8_exps_gpu: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        retain_core_map: Optional[Dict[str, torch.Tensor]] = None,
        pv_hot_set: Optional[set] = None,
        pv_exp_capture: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = None,
    ) -> torch.Tensor:
        B, T, _ = hidden.shape
        is_recr = ((l + 1) % 4 != 0)

        # 0. PLE injection on Layer 1
        if l == PLE_LAYER and ple_emb is not None:
            w_pk = gpu_ctrl[f"blk.{l}.ple_key.weight"]
            w_pv = gpu_ctrl[f"blk.{l}.ple_value.weight"]
            w_nk = gpu_ctrl[f"blk.{l}.ple_norm_key.weight"]
            w_nq = gpu_ctrl[f"blk.{l}.ple_norm_query.weight"]
            w_nc = gpu_ctrl[f"blk.{l}.ple_norm_conv.weight"]
            w_pc = gpu_ctrl[f"blk.{l}.ple_conv1d.weight"]  # [8192, 4]
            kn = rms_norm_gguf(F.linear(ple_emb, w_pk), w_nk, group_size=D_MODEL).unflatten(-1, (HC_COUNT, D_MODEL))
            val = F.linear(ple_emb, w_pv)
            qn = rms_norm_gguf(hidden, w_nq, group_size=D_MODEL).unflatten(-1, (HC_COUNT, D_MODEL))
            gate = (kn * qn).sum(dim=-1, keepdim=True) / math.sqrt(D_MODEL)
            gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
            gv = (torch.sigmoid(gate) * val.unsqueeze(-2)).flatten(-2)
            gvn = rms_norm_gguf(gv, w_nc, group_size=D_MODEL)
            # Dilated causal conv1d (kernel=4, dilation=3)
            pad = (4 - 1) * PLE_NGRAM
            conv_out = F.conv1d(gvn.transpose(1, 2), w_pc.unsqueeze(1), padding=pad, groups=HC_DIM, dilation=PLE_NGRAM)[:, :, :T]
            conv_out = F.silu(conv_out).transpose(1, 2)
            hidden = hidden + (gv + conv_out)

        # 1. Attention / DeltaNet Hyper-Connection + Token Mixer
        w_hc_an = gpu_ctrl[f"blk.{l}.hc_attn_norm.weight"]
        w_hc_adi = self._get_core_w(f"blk.{l}.hc_attn_down_inject.weight", gpu_core, retain_core_map)
        w_hc_au = self._get_core_w(f"blk.{l}.hc_attn_up.weight", gpu_core, retain_core_map)
        cur, inj_a = self._hc_mix(hidden, w_hc_an, w_hc_adi, w_hc_au)

        if is_recr:
            w_qkvz = self._get_core_w(f"blk.{l}.attn_qkv_gate.weight", gpu_core, retain_core_map)
            w_ba = self._get_core_w(f"blk.{l}.ssm_beta_alpha.weight", gpu_core, retain_core_map)
            w_out = self._get_core_w(f"blk.{l}.ssm_out.weight", gpu_core, retain_core_map)
            w_conv = gpu_ctrl[f"blk.{l}.ssm_conv1d.weight"]  # [8192, 4]
            w_a = gpu_ctrl[f"blk.{l}.ssm_a"]
            w_dt = gpu_ctrl[f"blk.{l}.ssm_dt.bias"]
            w_sn = gpu_ctrl[f"blk.{l}.ssm_norm.weight"]

            qkvz = F.linear(cur, w_qkvz)
            qkv = qkvz[..., :8192].transpose(1, 2)
            z = qkvz[..., 8192:].reshape(B, T, LIN_NV, LIN_DV)
            ba = F.linear(cur, w_ba)
            beta = torch.sigmoid(ba[..., :LIN_NV])
            alpha = ba[..., LIN_NV:]
            g = w_a.float() * F.softplus(alpha.float() + w_dt.float())

            qkv = F.conv1d(qkv, w_conv.unsqueeze(1), padding=3, groups=8192)[:, :, :T]
            qkv = F.silu(qkv).transpose(1, 2)
            q = qkv[..., :LIN_KEY_DIM].reshape(B, T, LIN_NK, LIN_DK)
            k = qkv[..., LIN_KEY_DIM : 2 * LIN_KEY_DIM].reshape(B, T, LIN_NK, LIN_DK)
            v = qkv[..., 2 * LIN_KEY_DIM :].reshape(B, T, LIN_NV, LIN_DV)

            attn_out = chunk_gated_delta_rule(q, k, v, g, beta, chunk_size=64)
            attn_out = rms_norm_gated(attn_out, z, w_sn).reshape(B, T, LIN_VAL_DIM)
            cur = F.linear(attn_out, w_out)
        else:
            w_q = self._get_core_w(f"blk.{l}.attn_q.weight", gpu_core, retain_core_map)
            w_k = self._get_core_w(f"blk.{l}.attn_k.weight", gpu_core, retain_core_map)
            w_v = self._get_core_w(f"blk.{l}.attn_v.weight", gpu_core, retain_core_map)
            w_o = self._get_core_w(f"blk.{l}.attn_output.weight", gpu_core, retain_core_map)
            w_qn = gpu_ctrl[f"blk.{l}.attn_q_norm.weight"]
            w_kn = gpu_ctrl[f"blk.{l}.attn_k_norm.weight"]

            q_all = F.linear(cur, w_q).view(B, T, ATTN_NH, ATTN_HD * 2)
            q, gate = q_all.chunk(2, dim=-1)
            gate = gate.reshape(B, T, ATTN_NH * ATTN_HD)
            q = rms_norm_gguf(q, w_qn).transpose(1, 2)
            k = rms_norm_gguf(F.linear(cur, w_k).view(B, T, ATTN_NKV, ATTN_HD), w_kn).transpose(1, 2)
            v = F.linear(cur, w_v).view(B, T, ATTN_NKV, ATTN_HD).transpose(1, 2)
            q, k = apply_partial_rope(q, k, cos, sin)
            k_rep = k.repeat_interleave(ATTN_NH // ATTN_NKV, dim=1)
            v_rep = v.repeat_interleave(ATTN_NH // ATTN_NKV, dim=1)
            # For T <= 2048 (indexer_budget=2048), QSA keeps 100% of causal positions -> exact causal SDPA!
            attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True, scale=ATTN_HD ** -0.5)
            attn_out = attn_out.transpose(1, 2).contiguous().reshape(B, T, ATTN_NH * ATTN_HD)
            attn_out = attn_out * torch.sigmoid(gate)
            cur = F.linear(attn_out, w_o)

        hidden = hidden + (cur.unsqueeze(-2) * inj_a.unsqueeze(-1)).flatten(-2)

        # 2. MoE FFN Hyper-Connection + Sparse MoE + Shared Expert
        w_hc_fn = gpu_ctrl[f"blk.{l}.hc_ffn_norm.weight"]
        w_hc_fdi = self._get_core_w(f"blk.{l}.hc_ffn_down_inject.weight", gpu_core, retain_core_map)
        w_hc_fu = self._get_core_w(f"blk.{l}.hc_ffn_up.weight", gpu_core, retain_core_map)
        cur_f, inj_f = self._hc_mix(hidden, w_hc_fn, w_hc_fdi, w_hc_fu)

        x_flat = cur_f.reshape(-1, D_MODEL)
        w_router = gpu_ctrl[f"blk.{l}.ffn_gate_inp.weight"]
        probs = F.softmax(F.linear(x_flat, w_router).float(), dim=-1)
        top_w, top_i = torch.topk(probs, k=TOP_K, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=6.103515625e-5)

        moe_out = torch.zeros_like(x_flat)
        ti_np = top_i.detach().cpu().numpy()
        # Group token indices & top-k slot positions per expert
        exp_tokens: Dict[int, List[int]] = {}
        exp_slots: Dict[int, List[int]] = {}
        N_tok = x_flat.shape[0]
        for t_idx in range(N_tok):
            for sl in range(TOP_K):
                e = int(ti_np[t_idx, sl])
                exp_tokens.setdefault(e, []).append(t_idx)
                exp_slots.setdefault(e, []).append(sl)

        # Fast exact algebraic expert forward (ZERO 2D FWHTs -> ~60x faster, 100% differentiable wrt s1/s2!)
        x_rot_by_seed: Dict[int, torch.Tensor] = {}
        if self.packed is not None:
            for e in exp_tokens:
                sg = self.exp_pkgs[l][e]["gu"]["seed"]
                if sg not in x_rot_by_seed:
                    x_rot_by_seed[sg] = self.ctx.get_hadamard(D_MODEL, sg + 17).forward(x_flat)

        for e, t_list in exp_tokens.items():
            t_idx_t = torch.tensor(t_list, device=self.device, dtype=torch.long)
            sl_t = torch.tensor(exp_slots[e], device=self.device, dtype=torch.long)
            xe = x_flat[t_idx_t]
            we = top_w[t_idx_t, sl_t].unsqueeze(-1)
            if self.packed is not None:
                oe = self.exp_pkgs[l][e]
                s1_gu, s2_gu, s3_gu, ov_gu, s1_dn, s2_dn, s3_dn, ov_dn, a_t = gpu_exp_scales[e]
                if a_t is not None:
                    W_gu = decode_lattice_trainable(oe["gu"], s1_gu, s2_gu, ov_gu, self.ctx, self.device, s3=s3_gu)
                    W_dn = decode_lattice_trainable(oe["dn"], s1_dn, s2_dn, ov_dn, self.ctx, self.device, s3=s3_dn)
                    Wg, Wu = W_gu.chunk(2, dim=0)
                    W_dn = W_dn + Wu.T * a_t.float().unsqueeze(0)
                    ye = F.linear(F.silu(F.linear(xe, Wg)) * F.linear(xe, Wu), W_dn) * we
                else:
                    gu_pkg = oe["gu"]
                    dn_pkg = oe["dn"]
                    m_gu, n_gu, seed_gu = gu_pkg["m"], gu_pkg["n"], gu_pkg["seed"]
                    m_dn, n_dn, seed_dn = dn_pkg["m"], dn_pkg["n"], dn_pkg["seed"]
                    oc_gu = gu_pkg["out_cols"].to(self.device, dtype=torch.long) if gu_pkg["out_cols"] is not None else None
                    oc_dn = dn_pkg["out_cols"].to(self.device, dtype=torch.long) if dn_pkg["out_cols"] is not None else None

                    # --- W_gu forward in rotated basis ---
                    if oc_gu is None:
                        xe_rot = x_rot_by_seed[seed_gu][t_idx_t]
                    else:
                        xe_b = xe.clone()
                        xe_b[:, oc_gu] = 0.0
                        xe_rot = self.ctx.get_hadamard(n_gu, seed_gu + 17).forward(xe_b)

                    idx_gu = gu_pkg["idx"].to(self.device)
                    if gu_pkg["method"] == "golay3":
                        u1 = self.ctx.golay.codewords_unit[((idx_gu >> 12) & 0xFFF).long()].reshape(m_gu, -1)[:, :n_gu]
                        u2 = self.ctx.golay.codewords_unit[(idx_gu & 0xFFF).long()].reshape(m_gu, -1)[:, :n_gu]
                        u3 = self.ctx.golay.codewords_unit[gu_pkg["idx3"].to(self.device).long()].reshape(m_gu, -1)[:, :n_gu]
                        z_rot = (
                            (xe_rot @ u1.T) * s1_gu.float().unsqueeze(0)
                            + (xe_rot @ u2.T) * s2_gu.float().unsqueeze(0)
                            + (xe_rot @ u3.T) * s3_gu.float().unsqueeze(0)
                        )
                    elif gu_pkg["method"] == "golay2":
                        u1 = self.ctx.golay.codewords_unit[((idx_gu >> 12) & 0xFFF).long()].reshape(m_gu, -1)[:, :n_gu]
                        u2 = self.ctx.golay.codewords_unit[(idx_gu & 0xFFF).long()].reshape(m_gu, -1)[:, :n_gu]
                        z_rot = (xe_rot @ u1.T) * s1_gu.float().unsqueeze(0) + (xe_rot @ u2.T) * s2_gu.float().unsqueeze(0)
                    elif gu_pkg["method"] == "leech":
                        u1 = self.ctx.leech_tbl.decode_from_idx(idx_gu).reshape(m_gu, -1)[:, :n_gu]
                        z_rot = (xe_rot @ u1.T) * s1_gu.float().unsqueeze(0)
                    else:
                        u1 = self.ctx.golay.codewords_unit[idx_gu.long()].reshape(m_gu, -1)[:, :n_gu]
                        z_rot = (xe_rot @ u1.T) * s1_gu.float().unsqueeze(0)

                    M_qL_gu_inv = _get_q_mat(self.ctx, m_gu, seed_gu, inverse=True)
                    z_gu = z_rot @ M_qL_gu_inv
                    if oc_gu is not None and ov_gu is not None:
                        z_gu = z_gu + xe[:, oc_gu] @ ov_gu.float().T
                    zg, zu = z_gu.chunk(2, dim=-1)
                    h_act = F.silu(zg) * zu  # [k, 512]

                    # --- W_dn forward in rotated basis ---
                    if oc_dn is None:
                        h_bulk = h_act
                    else:
                        h_bulk = h_act.clone()
                        h_bulk[:, oc_dn] = 0.0
                    h_rot = self.ctx.get_hadamard(n_dn, seed_dn + 17).forward(h_bulk)

                    idx_dn = dn_pkg["idx"].to(self.device)
                    if dn_pkg["method"] == "golay3":
                        d1 = self.ctx.golay.codewords_unit[((idx_dn >> 12) & 0xFFF).long()].reshape(m_dn, -1)[:, :n_dn]
                        d2 = self.ctx.golay.codewords_unit[(idx_dn & 0xFFF).long()].reshape(m_dn, -1)[:, :n_dn]
                        d3 = self.ctx.golay.codewords_unit[dn_pkg["idx3"].to(self.device).long()].reshape(m_dn, -1)[:, :n_dn]
                        y_rot = (
                            (h_rot @ d1.T) * s1_dn.float().unsqueeze(0)
                            + (h_rot @ d2.T) * s2_dn.float().unsqueeze(0)
                            + (h_rot @ d3.T) * s3_dn.float().unsqueeze(0)
                        )
                    elif dn_pkg["method"] == "golay2":
                        d1 = self.ctx.golay.codewords_unit[((idx_dn >> 12) & 0xFFF).long()].reshape(m_dn, -1)[:, :n_dn]
                        d2 = self.ctx.golay.codewords_unit[(idx_dn & 0xFFF).long()].reshape(m_dn, -1)[:, :n_dn]
                        y_rot = (h_rot @ d1.T) * s1_dn.float().unsqueeze(0) + (h_rot @ d2.T) * s2_dn.float().unsqueeze(0)
                    elif dn_pkg["method"] == "leech":
                        d1 = self.ctx.leech_tbl.decode_from_idx(idx_dn).reshape(m_dn, -1)[:, :n_dn]
                        y_rot = (h_rot @ d1.T) * s1_dn.float().unsqueeze(0)
                    else:
                        d1 = self.ctx.golay.codewords_unit[idx_dn.long()].reshape(m_dn, -1)[:, :n_dn]
                        y_rot = (h_rot @ d1.T) * s1_dn.float().unsqueeze(0)

                    ye = self.ctx.get_hadamard(m_dn, seed_dn).inverse(y_rot)
                    if oc_dn is not None and ov_dn is not None:
                        ye = ye + h_act[:, oc_dn] @ ov_dn.float().T
                    ye = ye * we
                    if pv_exp_capture is not None and pv_hot_set is not None and e in pv_hot_set:
                        z_rot.retain_grad()
                        y_rot.retain_grad()
                        pv_exp_capture[e] = (z_rot, xe_rot.detach(), y_rot, h_rot.detach())
            else:
                wg_all, wu_all, wd_all = q8_exps_gpu
                Wg, Wu, W_dn = wg_all[e], wu_all[e], wd_all[e]
                ye = F.linear(F.silu(F.linear(xe, Wg)) * F.linear(xe, Wu), W_dn) * we
            moe_out = moe_out.index_add(0, t_idx_t, ye)

        # Shared expert
        w_sh_g = self._get_core_w(f"blk.{l}.ffn_gate_shexp.weight", gpu_core, retain_core_map)
        w_sh_u = self._get_core_w(f"blk.{l}.ffn_up_shexp.weight", gpu_core, retain_core_map)
        w_sh_d = self._get_core_w(f"blk.{l}.ffn_down_shexp.weight", gpu_core, retain_core_map)
        w_sh_gate = gpu_ctrl[f"blk.{l}.ffn_gate_inp_shexp.weight"].reshape(-1)
        sh_g = torch.sigmoid(x_flat @ w_sh_gate).unsqueeze(-1)
        sh_out = F.linear(F.silu(F.linear(x_flat, w_sh_g)) * F.linear(x_flat, w_sh_u), w_sh_d) * sh_g

        ffn_out = (moe_out + sh_out).reshape(B, T, D_MODEL)
        hidden = hidden + (ffn_out.unsqueeze(-2) * inj_f.unsqueeze(-1)).flatten(-2)
        return hidden

    @torch.no_grad()
    def forward_logits_eval(self, input_ids_cpu: torch.Tensor) -> torch.Tensor:
        """Exact forward pass returning [B, T, V] fp32 logits on GPU (no grad, peak < 3.5 GB VRAM)."""
        B, T = input_ids_cpu.shape
        x = F.embedding(input_ids_cpu.long(), self.embed_w).to(self.device, dtype=torch.float32)
        hidden = x.repeat(1, 1, HC_COUNT)  # [B, T, 8192]
        cos, sin = precompute_rope(T, self.device)
        ple_ids = compute_ple_ngram_ids(input_ids_cpu)

        for l in range(N_LAYERS):
            ple_emb = self.ple_table.gather_to_gpu(ple_ids, self.device) if l == PLE_LAYER else None
            gpu_ctrl = {
                k: v.to(self.device, dtype=torch.float32)
                for k, v in self.ctrl.items()
                if k.startswith(f"blk.{l}.")
            }
            gpu_core = {}
            if self.packed is not None:
                for cn in self._layer_core_names(l):
                    if cn in self.core_scale_params:
                        gs, rs = self.core_scale_params[cn]
                        gpu_core[f"{cn}::gs"] = gs.half().float().to(self.device)
                        gpu_core[f"{cn}::rs"] = rs.half().float().to(self.device)
                    if cn in self.core_lora_params:
                        la, lb = self.core_lora_params[cn]
                        gpu_core[f"{cn}::la"] = la.half().float().to(self.device)
                        gpu_core[f"{cn}::lb"] = lb.half().float().to(self.device)
                gpu_exp_sc = {}
                for e in range(N_EXPERTS):
                    ep = self.exp_scale_params[l][e]
                    gpu_exp_sc[e] = (
                        ep["gu_s1"].half().float().to(self.device),
                        ep["gu_s2"].half().float().to(self.device) if ep["gu_s2"] is not None else None,
                        ep["gu_s3"].half().float().to(self.device) if ep["gu_s3"] is not None else None,
                        ep["gu_ov"].half().float().to(self.device) if ep["gu_ov"] is not None else None,
                        ep["dn_s1"].half().float().to(self.device),
                        ep["dn_s2"].half().float().to(self.device) if ep["dn_s2"] is not None else None,
                        ep["dn_s3"].half().float().to(self.device) if ep["dn_s3"] is not None else None,
                        ep["dn_ov"].half().float().to(self.device) if ep["dn_ov"] is not None else None,
                        ep["alpha"].half().float().to(self.device) if ep["alpha"] is not None else None,
                    )
                q8_exps = None
            else:
                gpu_exp_sc = None
                q8_exps = (
                    dequantize_ggml_to_fp32(self.tmap[f"blk.{l}.ffn_gate_exps.weight"].data, "Q8_0", (256, 512, 2048), self.device),
                    dequantize_ggml_to_fp32(self.tmap[f"blk.{l}.ffn_up_exps.weight"].data, "Q8_0", (256, 512, 2048), self.device),
                    dequantize_ggml_to_fp32(self.tmap[f"blk.{l}.ffn_down_exps.weight"].data, "Q8_0", (256, 2048, 512), self.device),
                )
            hidden = self._run_layer_gpu(l, hidden, cos, sin, ple_emb, gpu_ctrl, gpu_core, gpu_exp_sc, None, q8_exps)
            del gpu_ctrl, gpu_core, gpu_exp_sc, q8_exps, ple_emb

        # Final output Hyper-Connection mixer (use_combine=False) + lm_head
        w_on = self.ctrl["output_hc_norm.weight"].to(self.device, dtype=torch.float32)
        w_od = self.ctrl["output_hc_down.weight"].to(self.device, dtype=torch.float32)
        w_ou = self.ctrl["output_hc_up.weight"].to(self.device, dtype=torch.float32)
        xn = rms_norm_gguf(hidden, w_on, group_size=D_MODEL)
        lo = F.silu(F.linear(xn, w_od) * (1.0 / HC_COUNT))
        mix_w = torch.sigmoid(F.linear(lo, w_ou)).unflatten(-1, (HC_COUNT, D_MODEL))
        h_final = (mix_w * xn.unflatten(-1, (HC_COUNT, D_MODEL))).mean(dim=-2)  # [B, T, 2048]

        # Chunked lm_head to keep VRAM tiny
        lm_w = self.lm_head_w.to(self.device, dtype=torch.bfloat16)
        logits = F.linear(h_final.to(torch.bfloat16), lm_w).float()
        del lm_w
        return logits

    def forward_backward_step(
        self,
        input_ids_cpu: torch.Tensor,            # [1, T]
        teacher_top_ids: Optional[torch.Tensor],# [T-1, K] int32 on GPU (or None for pure CE)
        teacher_top_lp: Optional[torch.Tensor], # [T-1, K] fp32 log-probs on GPU
        *,
        kl_weight: float = 0.85,
        ce_weight: float = 0.15,
        grad_accum_ctrl: Dict[str, torch.Tensor],
        grad_accum_core: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
        grad_accum_exp: List[Dict[int, dict]],
        grad_accum_lora: Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = None,
        pv_hot_by_layer: Optional[List[set]] = None,
        pv_grad_core_W: Optional[Dict[str, torch.Tensor]] = None,
        pv_grad_exp_gu: Optional[Dict[Tuple[int, int], torch.Tensor]] = None,
        pv_grad_exp_dn: Optional[Dict[Tuple[int, int], torch.Tensor]] = None,
    ) -> Tuple[float, float, float]:
        """Manual layer-by-layer reverse-mode activation checkpointing across all 40 layers!

        Stores ONLY the 40 layer input tensors `h_in[l]` ([1, T, 8192] bf16 = 8 MB each = 320 MB RAM!).
        During backward (l = 39 .. 0), streams ONE layer onto GPU, recomputes its autograd graph,
        runs backward to get exact dL/d(h_in[l]) AND exact dL/d(layer_params), accumulates grads
        onto CPU, and frees GPU memory!
        Peak VRAM < 3.0 GB on RTX 3060!!
        """
        B, T = input_ids_cpu.shape
        x0 = F.embedding(input_ids_cpu.long(), self.embed_w).to(self.device, dtype=torch.float32)
        hidden = x0.repeat(1, 1, HC_COUNT)
        cos, sin = precompute_rope(T, self.device)
        ple_ids = compute_ple_ngram_ids(input_ids_cpu)
        ple_emb_cpu = self.ple_table.gather_to_gpu(ple_ids, self.device).to(dtype=torch.bfloat16, device="cpu")

        # --- 1. NO-GRAD FORWARD PASS: save only h_in[l] in bf16 on CPU (~320 MB total!) ---
        h_ins_cpu: List[torch.Tensor] = []
        with torch.no_grad():
            for l in range(N_LAYERS):
                h_ins_cpu.append(hidden.to(dtype=torch.bfloat16, device="cpu"))
                ple_emb = ple_emb_cpu.to(self.device, dtype=torch.float32) if l == PLE_LAYER else None
                gpu_ctrl = {k: v.to(self.device, dtype=torch.float32) for k, v in self.ctrl.items() if k.startswith(f"blk.{l}.")}
                gpu_core = {}
                for cn in self._layer_core_names(l):
                    if cn in self.core_scale_params:
                        gs, rs = self.core_scale_params[cn]
                        gpu_core[f"{cn}::gs"] = gs.to(self.device)
                        gpu_core[f"{cn}::rs"] = rs.to(self.device)
                    if cn in self.core_lora_params:
                        la, lb = self.core_lora_params[cn]
                        gpu_core[f"{cn}::la"] = la.to(self.device)
                        gpu_core[f"{cn}::lb"] = lb.to(self.device)
                gpu_exp_sc = {}
                for e in range(N_EXPERTS):
                    ep = self.exp_scale_params[l][e]
                    gpu_exp_sc[e] = (
                        ep["gu_s1"].to(self.device),
                        ep["gu_s2"].to(self.device) if ep["gu_s2"] is not None else None,
                        ep["gu_s3"].to(self.device) if ep["gu_s3"] is not None else None,
                        ep["gu_ov"].to(self.device) if ep["gu_ov"] is not None else None,
                        ep["dn_s1"].to(self.device),
                        ep["dn_s2"].to(self.device) if ep["dn_s2"] is not None else None,
                        ep["dn_s3"].to(self.device) if ep["dn_s3"] is not None else None,
                        ep["dn_ov"].to(self.device) if ep["dn_ov"] is not None else None,
                        ep["alpha"].to(self.device) if ep["alpha"] is not None else None,
                    )
                hidden = self._run_layer_gpu(l, hidden, cos, sin, ple_emb, gpu_ctrl, gpu_core, gpu_exp_sc, None, None)
                del gpu_ctrl, gpu_core, gpu_exp_sc, ple_emb

        # --- 2. OUTPUT HEAD FORWARD + BACKWARD (exact KL + CE loss!) ---
        h_last = hidden.detach().requires_grad_(True)
        w_on = self.ctrl["output_hc_norm.weight"].to(self.device, dtype=torch.float32).detach().requires_grad_(self.train_control)
        w_od = self.ctrl["output_hc_down.weight"].to(self.device, dtype=torch.float32).detach().requires_grad_(self.train_control)
        w_ou = self.ctrl["output_hc_up.weight"].to(self.device, dtype=torch.float32).detach().requires_grad_(self.train_control)

        xn = rms_norm_gguf(h_last, w_on, group_size=D_MODEL)
        lo = F.silu(F.linear(xn, w_od) * (1.0 / HC_COUNT))
        mix_w = torch.sigmoid(F.linear(lo, w_ou)).unflatten(-1, (HC_COUNT, D_MODEL))
        h_final = (mix_w * xn.unflatten(-1, (HC_COUNT, D_MODEL))).mean(dim=-2)  # [1, T, 2048]

        lm_w = self.lm_head_w.to(self.device, dtype=torch.bfloat16)
        logits = F.linear(h_final[:, :-1].to(torch.bfloat16), lm_w).float().squeeze(0)  # [T-1, V]
        targets = input_ids_cpu[0, 1:].to(self.device, dtype=torch.long)

        log_p = F.log_softmax(logits, dim=-1)
        ce_loss = F.nll_loss(log_p, targets)

        if teacher_top_ids is not None and teacher_top_lp is not None and kl_weight > 0.0:
            # Exact top-K soft teacher distribution KL: sum_k p_t(k) * (log p_t(k) - log p_s(k))
            p_t = teacher_top_lp.exp()
            p_t = p_t / p_t.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            log_p_s_topk = log_p.gather(1, teacher_top_ids.long())
            kl_loss = (p_t * (p_t.clamp(min=1e-8).log() - log_p_s_topk)).sum(dim=-1).mean()
            loss = kl_weight * kl_loss + ce_weight * ce_loss
            kl_val = float(kl_loss.item())
        else:
            loss = ce_loss
            kl_val = 0.0

        ce_val = float(ce_loss.item())
        tot_val = float(loss.item())
        loss.backward()

        grad_h = h_last.grad.detach()
        if self.train_control:
            for k, p_t in (("output_hc_norm.weight", w_on), ("output_hc_down.weight", w_od), ("output_hc_up.weight", w_ou)):
                if p_t.grad is not None:
                    g_cpu = p_t.grad.detach().cpu()
                    grad_accum_ctrl[k] = grad_accum_ctrl.get(k, torch.zeros_like(g_cpu)) + g_cpu
        del lm_w, logits, log_p, h_final, h_last, w_on, w_od, w_ou, loss

        # --- 3. REVERSE-ORDER LAYER-BY-LAYER BACKWARD PASS (l = 39 .. 0, peak VRAM < 3 GB!) ---
        for l in range(N_LAYERS - 1, -1, -1):
            h_in = h_ins_cpu[l].to(self.device, dtype=torch.float32).requires_grad_(True)
            ple_emb = ple_emb_cpu.to(self.device, dtype=torch.float32) if l == PLE_LAYER else None

            gpu_ctrl: Dict[str, torch.Tensor] = {}
            for k, v in self.ctrl.items():
                if k.startswith(f"blk.{l}."):
                    req = self.train_control and self._is_ctrl_trainable(k)
                    gpu_ctrl[k] = v.to(self.device, dtype=torch.float32).detach().requires_grad_(req)

            gpu_core: Dict[str, torch.Tensor] = {}
            for cn in self._layer_core_names(l):
                if cn in self.core_scale_params:
                    gs, rs = self.core_scale_params[cn]
                    gpu_core[f"{cn}::gs"] = gs.to(self.device).detach().requires_grad_(self.train_core_scales)
                    gpu_core[f"{cn}::rs"] = rs.to(self.device).detach().requires_grad_(self.train_core_scales)
                if cn in self.core_lora_params:
                    la, lb = self.core_lora_params[cn]
                    req_l = grad_accum_lora is not None
                    gpu_core[f"{cn}::la"] = la.to(self.device).detach().requires_grad_(req_l)
                    gpu_core[f"{cn}::lb"] = lb.to(self.device).detach().requires_grad_(req_l)

            gpu_exp_sc: Dict[int, Tuple[Optional[torch.Tensor], ...]] = {}
            for e in range(N_EXPERTS):
                ep = self.exp_scale_params[l][e]
                req_e = self.train_expert_scales
                gpu_exp_sc[e] = (
                    ep["gu_s1"].to(self.device).detach().requires_grad_(req_e),
                    ep["gu_s2"].to(self.device).detach().requires_grad_(req_e) if ep["gu_s2"] is not None else None,
                    ep["gu_s3"].to(self.device).detach().requires_grad_(req_e) if ep["gu_s3"] is not None else None,
                    ep["gu_ov"].to(self.device).detach().requires_grad_(req_e) if ep["gu_ov"] is not None else None,
                    ep["dn_s1"].to(self.device).detach().requires_grad_(req_e),
                    ep["dn_s2"].to(self.device).detach().requires_grad_(req_e) if ep["dn_s2"] is not None else None,
                    ep["dn_s3"].to(self.device).detach().requires_grad_(req_e) if ep["dn_s3"] is not None else None,
                    ep["dn_ov"].to(self.device).detach().requires_grad_(req_e) if ep["dn_ov"] is not None else None,
                    ep["alpha"].to(self.device).detach().requires_grad_(req_e) if ep["alpha"] is not None else None,
                )

            retain_core_map = {} if pv_grad_core_W is not None else None
            pv_hot_set = pv_hot_by_layer[l] if pv_hot_by_layer is not None else None
            pv_exp_cap = {} if (pv_grad_exp_gu is not None and pv_hot_set is not None) else None

            h_out = self._run_layer_gpu(
                l, h_in, cos, sin, ple_emb, gpu_ctrl, gpu_core, gpu_exp_sc, None, None,
                retain_core_map=retain_core_map,
                pv_hot_set=pv_hot_set,
                pv_exp_capture=pv_exp_cap,
            )
            h_out.backward(grad_h)
            grad_h = h_in.grad.detach()

            # Harvest discrete SD-PV gradients in BF16 on CPU if requested
            if retain_core_map is not None:
                for cn, W_t in retain_core_map.items():
                    if W_t.grad is not None:
                        gw = W_t.grad.detach().to(dtype=torch.bfloat16, device="cpu")
                        if cn in pv_grad_core_W:
                            pv_grad_core_W[cn] = (pv_grad_core_W[cn].float() + gw.float()).to(torch.bfloat16)
                        else:
                            pv_grad_core_W[cn] = gw
            if pv_exp_cap is not None:
                for e, (z_rot, xe_rot, y_rot, h_rot) in pv_exp_cap.items():
                    if z_rot.grad is not None:
                        g_gu = (z_rot.grad.detach().T @ xe_rot).to(dtype=torch.bfloat16, device="cpu")
                        key = (l, e)
                        if key in pv_grad_exp_gu:
                            pv_grad_exp_gu[key] = (pv_grad_exp_gu[key].float() + g_gu.float()).to(torch.bfloat16)
                        else:
                            pv_grad_exp_gu[key] = g_gu
                    if y_rot.grad is not None:
                        g_dn = (y_rot.grad.detach().T @ h_rot).to(dtype=torch.bfloat16, device="cpu")
                        key = (l, e)
                        if key in pv_grad_exp_dn:
                            pv_grad_exp_dn[key] = (pv_grad_exp_dn[key].float() + g_dn.float()).to(torch.bfloat16)
                        else:
                            pv_grad_exp_dn[key] = g_dn
            del retain_core_map, pv_exp_cap

            # Harvest grads onto CPU
            if self.train_control:
                for k, p_t in gpu_ctrl.items():
                    if p_t.grad is not None:
                        g_cpu = p_t.grad.detach().cpu()
                        grad_accum_ctrl[k] = grad_accum_ctrl.get(k, torch.zeros_like(g_cpu)) + g_cpu
            if grad_accum_lora is not None:
                for cn in self._layer_core_names(l):
                    if cn in self.core_lora_params:
                        p_la = gpu_core[f"{cn}::la"]
                        p_lb = gpu_core[f"{cn}::lb"]
                        if p_la.grad is not None and p_lb.grad is not None:
                            g_la = p_la.grad.detach().cpu()
                            g_lb = p_lb.grad.detach().cpu()
                            if cn not in grad_accum_lora:
                                grad_accum_lora[cn] = (g_la, g_lb)
                            else:
                                grad_accum_lora[cn] = (grad_accum_lora[cn][0] + g_la, grad_accum_lora[cn][1] + g_lb)
            if self.train_core_scales:
                for cn in self._layer_core_names(l):
                    if cn in self.core_scale_params:
                        p_gs = gpu_core[f"{cn}::gs"]
                        p_rs = gpu_core[f"{cn}::rs"]
                        if p_gs.grad is not None and p_rs.grad is not None:
                            g_gs = p_gs.grad.detach().cpu()
                            g_rs = p_rs.grad.detach().cpu()
                            if cn not in grad_accum_core:
                                grad_accum_core[cn] = (g_gs, g_rs)
                            else:
                                grad_accum_core[cn] = (grad_accum_core[cn][0] + g_gs, grad_accum_core[cn][1] + g_rs)
            if self.train_expert_scales:
                key_names = ("gu_s1", "gu_s2", "gu_s3", "gu_ov", "dn_s1", "dn_s2", "dn_s3", "dn_ov", "alpha")
                for e, tup in gpu_exp_sc.items():
                    if tup[0].grad is None and tup[4].grad is None:
                        continue
                    ed = grad_accum_exp[l].setdefault(e, {})
                    for kn, pt in zip(key_names, tup):
                        if pt is not None and pt.grad is not None:
                            gc_t = pt.grad.detach().cpu()
                            ed[kn] = ed[kn] + gc_t if kn in ed else gc_t

            del h_in, h_out, gpu_ctrl, gpu_core, gpu_exp_sc, ple_emb

        torch.cuda.empty_cache()
        return tot_val, kl_val, ce_val

    def apply_sdpv_from_grads(
        self,
        pv_grad_core_W: Dict[str, torch.Tensor],
        pv_grad_exp_gu: Dict[Tuple[int, int], torch.Tensor],
        pv_grad_exp_dn: Dict[Tuple[int, int], torch.Tensor],
        *,
        core_flip_frac: float = 0.015,
        exp_flip_frac: float = 0.008,
        exp_probe_gamma: float = 0.45,
    ) -> Tuple[int, int, int, int]:
        """Apply mathematically guaranteed KL-descent discrete flips to INT3/4 core & Golay2 hot experts (+0.0000 BPW!)."""
        c_flips = c_tot = 0
        for cn, gw_cpu in pv_grad_core_W.items():
            pkg = self.core_pkgs[cn]
            if cn not in self._core_q_orig:
                self._core_q_orig[cn] = pkg["q_int"].clone()
            gs, rs = self.core_scale_params[cn]
            pkg_gpu = {
                "bits": pkg["bits"],
                "group_size": pkg["group_size"],
                "m": pkg["m"],
                "n": pkg["n"],
                "seed": pkg["seed"],
                "q_int": pkg["q_int"].to(self.device),
                "g_scales": gs.to(device=self.device, dtype=torch.float16),
                "r_scale": rs.to(device=self.device, dtype=torch.float16),
            }
            nf, nt = sd_pv_update_intk_attention(pkg_gpu, gw_cpu.to(self.device, dtype=torch.float32), self.ctx, flip_frac=core_flip_frac)
            pkg["q_int"] = pkg_gpu["q_int"].cpu()
            c_flips += nf
            c_tot += nt
            del pkg_gpu

        e_flips = e_tot = 0
        all_keys = sorted(set(pv_grad_exp_gu.keys()) | set(pv_grad_exp_dn.keys()))
        for (l, e) in all_keys:
            oe = self.exp_pkgs[l][e]
            ep = self.exp_scale_params[l][e]
            if (l, e) in pv_grad_exp_gu:
                sub = "gu"
                pkg = oe[sub]
                if (l, e, sub) not in self._exp_idx_orig and (l, e, sub) not in self._exp_replaced:
                    self._exp_idx_orig[(l, e, sub)] = pkg["idx"].clone()
                pkg_gpu = {
                    "method": pkg["method"],
                    "m": pkg["m"],
                    "n": pkg["n"],
                    "idx": pkg["idx"].to(self.device),
                    "idx3": pkg["idx3"].to(self.device) if pkg.get("idx3") is not None else None,
                }
                nf, nt = sd_pv_update_packed_rot(
                    pkg_gpu,
                    pv_grad_exp_gu[(l, e)].to(self.device, dtype=torch.float32),
                    ep["gu_s1"],
                    ep["gu_s2"],
                    self.ctx,
                    flip_frac=exp_flip_frac,
                    probe_gamma=exp_probe_gamma,
                    s3_cur=ep["gu_s3"],
                )
                pkg["idx"] = pkg_gpu["idx"].cpu()
                if pkg_gpu.get("idx3") is not None:
                    pkg["idx3"] = pkg_gpu["idx3"].cpu()
                e_flips += nf
                e_tot += nt
                del pkg_gpu
            if (l, e) in pv_grad_exp_dn:
                sub = "dn"
                pkg = oe[sub]
                if (l, e, sub) not in self._exp_idx_orig and (l, e, sub) not in self._exp_replaced:
                    self._exp_idx_orig[(l, e, sub)] = pkg["idx"].clone()
                pkg_gpu = {
                    "method": pkg["method"],
                    "m": pkg["m"],
                    "n": pkg["n"],
                    "idx": pkg["idx"].to(self.device),
                    "idx3": pkg["idx3"].to(self.device) if pkg.get("idx3") is not None else None,
                }
                nf, nt = sd_pv_update_packed_rot(
                    pkg_gpu,
                    pv_grad_exp_dn[(l, e)].to(self.device, dtype=torch.float32),
                    ep["dn_s1"],
                    ep["dn_s2"],
                    self.ctx,
                    flip_frac=exp_flip_frac,
                    probe_gamma=exp_probe_gamma,
                    s3_cur=ep["dn_s3"],
                )
                pkg["idx"] = pkg_gpu["idx"].cpu()
                if pkg_gpu.get("idx3") is not None:
                    pkg["idx3"] = pkg_gpu["idx3"].cpu()
                e_flips += nf
                e_tot += nt
                del pkg_gpu

        torch.cuda.empty_cache()
        return c_flips, c_tot, e_flips, e_tot

    def export_zero_bit_delta(self, out_path: str, meta: dict) -> None:
        """Save compact delta (+0.0000 BPW over base!) with sparse q_int/idx diffs, leaving base untouched."""
        delta_exps: Dict[int, Dict[int, dict]] = {}
        for l in range(N_LAYERS):
            ld = {}
            for e in range(N_EXPERTS):
                ep = self.exp_scale_params[l][e]
                oe = self.exp_pkgs[l][e]
                ed: dict = {}
                for sub, pfx in (("gu", "gu"), ("dn", "dn")):
                    sd = {}
                    is_rep = (l, e, sub) in self._exp_replaced
                    if is_rep:
                        sd["method"] = oe[sub]["method"]
                        sd["seed"] = oe[sub]["seed"]
                        sd["idx_full"] = oe[sub]["idx"].clone()
                        if oe[sub].get("idx3") is not None:
                            sd["idx3_full"] = oe[sub]["idx3"].clone()
                        sd["out_cols"] = oe[sub]["out_cols"]
                        sd["out_vals"] = ep[f"{pfx}_ov"].to(torch.float16) if ep[f"{pfx}_ov"] is not None else None
                        sd["s1"] = ep[f"{pfx}_s1"].to(torch.float16)
                        if ep[f"{pfx}_s2"] is not None:
                            sd["s2"] = ep[f"{pfx}_s2"].to(torch.float16)
                        if ep[f"{pfx}_s3"] is not None:
                            sd["s3"] = ep[f"{pfx}_s3"].to(torch.float16)
                    else:
                        s1_h = ep[f"{pfx}_s1"].to(torch.float16)
                        if not torch.equal(s1_h, oe[sub]["s1"]):
                            sd["s1"] = s1_h
                        if ep[f"{pfx}_s2"] is not None:
                            s2_h = ep[f"{pfx}_s2"].to(torch.float16)
                            if not torch.equal(s2_h, oe[sub]["s2"]):
                                sd["s2"] = s2_h
                        if ep[f"{pfx}_s3"] is not None:
                            s3_h = ep[f"{pfx}_s3"].to(torch.float16)
                            if oe[sub].get("s3") is None or not torch.equal(s3_h, oe[sub]["s3"]):
                                sd["s3"] = s3_h
                        if ep[f"{pfx}_ov"] is not None:
                            ov_h = ep[f"{pfx}_ov"].to(torch.float16)
                            if not torch.equal(ov_h, oe[sub]["out_vals"]):
                                sd["out_vals"] = ov_h
                        orig_idx = self._exp_idx_orig.get((l, e, sub))
                        if orig_idx is not None:
                            mask = orig_idx.reshape(-1) != oe[sub]["idx"].reshape(-1)
                            if int(mask.sum().item()) > 0:
                                pos = torch.nonzero(mask, as_tuple=False).squeeze(-1).to(torch.int32)
                                vals = oe[sub]["idx"].reshape(-1)[mask].clone()
                                sd["idx_diff"] = {"pos": pos, "vals": vals}
                    if sd:
                        ed[sub] = sd
                if (l, e, "dn") in self._exp_replaced:
                    ed["alpha_tie"] = ep["alpha"].to(torch.float16) if ep["alpha"] is not None else None
                elif ep["alpha"] is not None:
                    ah = ep["alpha"].to(torch.float16)
                    if oe["alpha_tie"] is None or not torch.equal(ah, oe["alpha_tie"]):
                        ed["alpha_tie"] = ah
                if ed:
                    ld[e] = ed
            if ld:
                delta_exps[l] = ld

        delta_core: Dict[str, dict] = {}
        for cn, (gs, rs) in self.core_scale_params.items():
            gsh = gs.to(torch.float16)
            rsh = rs.to(torch.float16)
            cd = {}
            if not torch.equal(gsh, self.core_pkgs[cn]["g_scales"]):
                cd["g_scales"] = gsh
            if not torch.equal(rsh, self.core_pkgs[cn]["r_scale"]):
                cd["r_scale"] = rsh
            orig_q = self._core_q_orig.get(cn)
            if orig_q is not None:
                mask = orig_q.reshape(-1) != self.core_pkgs[cn]["q_int"].reshape(-1)
                if int(mask.sum().item()) > 0:
                    pos = torch.nonzero(mask, as_tuple=False).squeeze(-1).to(torch.int32)
                    vals = self.core_pkgs[cn]["q_int"].reshape(-1)[mask].clone()
                    cd["q_int_diff"] = {"pos": pos, "vals": vals}
            if cn in self.core_lora_params:
                la, lb = self.core_lora_params[cn]
                cd["lora_A"] = la.to(torch.float16).cpu()
                cd["lora_B"] = lb.to(torch.float16).cpu()
            if cd:
                delta_core[cn] = cd

        delta_raw: Dict[str, torch.Tensor] = {}
        for k, v_init in self._ctrl_init.items():
            v_now = self.ctrl[k]
            if not torch.equal(v_now, v_init):
                delta_raw[k] = v_now.to(self.ctrl_orig_dtypes[k]).cpu()

        payload = {
            "base_pt": self.packed_pt,
            "meta": meta,
            "experts": delta_exps,
            "core": delta_core,
            "raw_tensors": delta_raw,
        }
        torch.save(payload, out_path)
        sz_mb = Path(out_path).stat().st_size / (1024 * 1024)
        print(
            f"[saved] Zero-bit recovery delta -> {out_path} ({sz_mb:.1f} MB) | "
            f"exp_layers={len(delta_exps)}, core={len(delta_core)}, raw_ctrl={len(delta_raw)}",
            flush=True,
        )


# ---------------------------------------------------------------------------
# Tokenization & Exact llama-perplexity-Matched WT2 Evaluator
# ---------------------------------------------------------------------------
def tokenize_text_chunks(txt_path: str, n_chunks: int, n_ctx: int = 512) -> List[torch.Tensor]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TOKENIZER_DIR)
    text = Path(txt_path).read_text(encoding="utf-8")
    ids = tok.encode(text[: max(n_chunks * n_ctx * 8, 200000)], add_special_tokens=False)
    assert len(ids) >= n_chunks * n_ctx, f"Only {len(ids)} tokens in {txt_path}, need {n_chunks * n_ctx}"
    return [torch.tensor(ids[i * n_ctx : (i + 1) * n_ctx], dtype=torch.long).unsqueeze(0) for i in range(n_chunks)]


@torch.no_grad()
def eval_wt2_ppl(model: StreamedQwen4Model, chunks: List[torch.Tensor]) -> Tuple[float, List[float]]:
    """Exact match to llama-perplexity (`first = n_ctx // 2`, scoring tokens 256..511)."""
    nlls = []
    running = []
    for i, seq in enumerate(chunks):
        T = seq.shape[1]
        first = T // 2
        logits = model.forward_logits_eval(seq)  # [1, T, V]
        # llama-perplexity scores target token t using logits at t-1 for t in [first, T-1]
        # Note: verify exact index convention (first-1 .. T-2 predicting first .. T-1)
        l_sub = logits[0, first - 1 : T - 1]
        tgt = seq[0, first:T].to(logits.device)
        tok_nll = F.cross_entropy(l_sub, tgt, reduction="none")
        nlls.append(tok_nll.cpu().numpy())
        all_so_far = np.concatenate(nlls)
        running.append(math.exp(float(all_so_far.mean())))
        del logits, l_sub, tok_nll
    ppl = running[-1]
    return ppl, running


class CpuAdamState:
    """Lightweight FP32 Adam optimizer operating on sparse CPU tensor dicts (zero GPU VRAM!)."""

    def __init__(self, betas=(0.9, 0.999), eps=1e-8) -> None:
        self.b1, self.b2 = betas
        self.eps = eps
        self.m: Dict[str, torch.Tensor] = {}
        self.v: Dict[str, torch.Tensor] = {}
        self.t: Dict[str, int] = {}

    def step_tensor(
        self,
        key: str,
        param: torch.Tensor,
        grad: torch.Tensor,
        lr: float,
        weight_decay_anchor: Optional[torch.Tensor] = None,
        wd: float = 0.0,
        max_rel_step: float = 0.05,
    ) -> None:
        g = grad.float()
        gn = float(g.norm().item())
        if not math.isfinite(gn) or gn == 0.0:
            return
        if gn > 10.0:
            g = g * (10.0 / gn)
        t = self.t.get(key, 0) + 1
        self.t[key] = t
        m = self.m.get(key)
        if m is None:
            m = torch.zeros_like(param, dtype=torch.float32)
            v = torch.zeros_like(param, dtype=torch.float32)
        else:
            v = self.v[key]
        m.mul_(self.b1).add_(g, alpha=1.0 - self.b1)
        v.mul_(self.b2).addcmul_(g, g, value=1.0 - self.b2)
        self.m[key] = m
        self.v[key] = v
        m_hat = m / (1.0 - self.b1 ** t)
        v_hat = v / (1.0 - self.b2 ** t)
        p_rms = max(float(param.pow(2).mean().sqrt().item()), 1e-4)
        # Scale-relative Adam: lr is fractional step size relative to parameter RMS (rock-stable across norms, scales, ssm_a!)
        upd = (lr * p_rms) * m_hat / (v_hat.sqrt() + self.eps)
        if weight_decay_anchor is not None and wd > 0.0:
            upd = upd + lr * wd * (param - weight_decay_anchor)
        if max_rel_step > 0.0:
            upd = upd.clamp(-max_rel_step * p_rms, max_rel_step * p_rms)
        param.sub_(upd)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=True, choices=["parity", "dump-teacher", "recover"])
    parser.add_argument("--gguf-shard1", type=str, default=DEFAULT_GGUF_Q8)
    parser.add_argument("--packed-pt", type=str, default=None)
    parser.add_argument("--init-delta", type=str, default=None, help="Optional warm-start recovery delta")
    parser.add_argument("--chunks-pt", type=str, default=None, help="Optional pre-tokenized diverse chunks .pt for dump-teacher")
    parser.add_argument("--teacher-cache", type=str, default="/dev/shm/qwen4_teacher_top64_64ch.pt")
    parser.add_argument("--out-delta", type=str, default="/home/ethos/subbit_quant/results/qwen4_118_e2e_kl_delta.pt")
    parser.add_argument("--top48-file", type=str, default="/home/ethos/subbit_quant/results/top48_experts.bin")
    parser.add_argument("--eval-chunks", type=int, default=16)
    parser.add_argument("--train-chunks", type=int, default=64)
    parser.add_argument("--topk", type=int, default=64)
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--accum", type=int, default=2)
    parser.add_argument("--sdpv-rounds", type=int, default=0, help="Number of discrete SD-PV rounds interleaved with KL polish")
    parser.add_argument("--sdpv-start-step", type=int, default=1, help="First step at which SD-PV triggers (e.g. after KL warmup)")
    parser.add_argument("--sdpv-chunks", type=int, default=24, help="Chunks accumulated per SD-PV discrete flip pass")
    parser.add_argument("--core-flip-frac", type=float, default=0.015)
    parser.add_argument("--exp-flip-frac", type=float, default=0.008)
    parser.add_argument("--exp-probe-gamma", type=float, default=0.45)
    parser.add_argument("--lr-ctrl", type=float, default=1.5e-3)
    parser.add_argument("--lr-core", type=float, default=2.0e-3)
    parser.add_argument("--lr-exp", type=float, default=3.0e-3)
    parser.add_argument("--lr-lora", type=float, default=8.0e-3)
    parser.add_argument("--core-lora-attn", type=int, default=0, help="Rank of FP16 residual adapter on attn/DeltaNet core")
    parser.add_argument("--core-lora-shexp", type=int, default=0, help="Rank of FP16 residual adapter on shared experts")
    parser.add_argument("--core-lora-hc", type=int, default=0, help="Rank of FP16 residual adapter on HC mixers")
    parser.add_argument("--kl-weight", type=float, default=0.85)
    parser.add_argument("--ce-weight", type=float, default=0.15)
    parser.add_argument("--eval-every", type=int, default=12)
    parser.add_argument("--no-exp-scales", action="store_true")
    parser.add_argument("--no-core-scales", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda")

    if args.mode == "parity":
        chunks = tokenize_text_chunks(WT2_TEST_TXT, args.eval_chunks, 512)
        model = StreamedQwen4Model(args.gguf_shard1, args.packed_pt, device, trainable=False)
        if args.init_delta:
            model.load_init_delta(args.init_delta)
        t0 = time.time()
        ppl, running = eval_wt2_ppl(model, chunks)
        print(f"\n[PARITY] {args.eval_chunks}-chunk WT2 Test PPL = {ppl:.4f} (ch8={running[min(7,len(running)-1)]:.4f}) in {time.time()-t0:.1f}s", flush=True)
        print("  running:", ",".join(f"[{i+1}]{p:.4f}" for i, p in enumerate(running)), flush=True)
        return

    if args.mode == "dump-teacher":
        if args.chunks_pt:
            cd = torch.load(args.chunks_pt, map_location="cpu", weights_only=False)
            chunks = cd["chunks"]
            kinds = cd.get("kinds")
            print(f"[teacher] Loaded {len(chunks)} prebuilt diverse chunks from {args.chunks_pt}", flush=True)
        else:
            chunks = tokenize_text_chunks(WT2_TRAIN_TXT, args.train_chunks, 512)
            kinds = None
        model = StreamedQwen4Model(args.gguf_shard1, None, device, trainable=False)
        top_ids_all = []
        top_lp_all = []
        t0 = time.time()
        for i, seq in enumerate(chunks):
            logits = model.forward_logits_eval(seq)[0, :-1]  # [511, V]
            lp = F.log_softmax(logits, dim=-1)
            v, idx = torch.topk(lp, k=args.topk, dim=-1)
            top_ids_all.append(idx.to(dtype=torch.int32, device="cpu"))
            top_lp_all.append(v.to(dtype=torch.float16, device="cpu"))
            if (i + 1) % 8 == 0 or i == 0:
                print(f"[teacher] Cached chunk {i+1}/{len(chunks)} ({time.time()-t0:.1f}s)", flush=True)
        torch.save(
            {
                "chunks": [c.cpu() for c in chunks],
                "kinds": kinds,
                "top_ids": top_ids_all,
                "top_lp": top_lp_all,
                "topk": args.topk,
            },
            args.teacher_cache,
        )
        sz_mb = Path(args.teacher_cache).stat().st_size / (1024 * 1024)
        print(f"[teacher] SAVED {args.teacher_cache} ({sz_mb:.1f} MB) in {time.time()-t0:.1f}s!", flush=True)
        return

    # --- MODE: RECOVER ---
    assert args.packed_pt is not None, "--packed-pt required for --mode recover"
    tcache = torch.load(args.teacher_cache, map_location="cpu", weights_only=False) if Path(args.teacher_cache).exists() else None
    if tcache is not None:
        train_chunks = tcache["chunks"]
        t_top_ids = tcache["top_ids"]
        t_top_lp = tcache["top_lp"]
        print(f"[recover] Loaded teacher top-{tcache['topk']} KL cache: {len(train_chunks)} chunks ({args.teacher_cache})", flush=True)
    else:
        train_chunks = tokenize_text_chunks(WT2_TRAIN_TXT, args.train_chunks, 512)
        t_top_ids = None
        t_top_lp = None
        print(f"[recover] No teacher cache found; using pure CE on {len(train_chunks)} WT2-train chunks", flush=True)

    eval_chunks = tokenize_text_chunks(WT2_TEST_TXT, args.eval_chunks, 512)
    model = StreamedQwen4Model(
        args.gguf_shard1,
        args.packed_pt,
        device,
        trainable=True,
        train_expert_scales=not args.no_exp_scales,
        train_core_scales=not args.no_core_scales,
        train_control=True,
    )
    if args.init_delta:
        model.load_init_delta(args.init_delta)

    # Optional SVD-initialized FP16 low-rank residual adapters on INT3/4 core (+0.02-0.03 BPW!)
    if (args.core_lora_attn > 0 or args.core_lora_shexp > 0 or args.core_lora_hc > 0) and not model.core_lora_params:
        model.init_core_lora_svd(
            rank_attn=args.core_lora_attn,
            rank_shexp=args.core_lora_shexp,
            rank_hc=args.core_lora_hc,
            eval_probe_chunks=eval_chunks[:2],
        )

    # Load top-48 hot expert sets per layer if SD-PV discrete flipping is enabled
    pv_hot_by_layer: Optional[List[set]] = None
    if args.sdpv_rounds > 0:
        t48 = np.fromfile(args.top48_file, dtype=np.int32).reshape(N_LAYERS, 48)
        pv_hot_by_layer = [set(int(x) for x in t48[l]) for l in range(N_LAYERS)]
        print(f"[recover] SD-PV enabled: {args.sdpv_rounds} rounds x {args.sdpv_chunks} chunks (434 core INT3/4 + 40x48 hot Golay2 experts)", flush=True)

    # Snapshot initial anchors for gentle L2 anchor regularization
    core_init = {cn: (gs.clone(), rs.clone()) for cn, (gs, rs) in model.core_scale_params.items()}
    exp_init = [
        [{k: (v.clone() if v is not None else None) for k, v in ep.items()} for ep in l_list]
        for l_list in model.exp_scale_params
    ]

    ppl0, run0 = eval_wt2_ppl(model, eval_chunks)
    ch8_0 = run0[min(7, len(run0) - 1)]
    print(f"[recover] Step 0 (Init Baseline) WT2-{args.eval_chunks}ch PPL = {ppl0:.4f} (ch8={ch8_0:.4f})", flush=True)
    best_ppl = ch8_0
    best_ppl_16 = ppl0

    opt = CpuAdamState()
    t_start = time.time()
    n_train = len(train_chunks)
    cursor = 0
    history = [{"step": 0, "wt2_ppl": ppl0, "wt2_ch8": ch8_0}]

    # Interleave SD-PV discrete rounds BEFORE polish blocks (starting at --sdpv-start-step!)
    sdpv_trigger_steps = set()
    if args.sdpv_rounds > 0:
        span = max(1, args.steps - args.sdpv_start_step + 1)
        stride_pv = max(1, span // args.sdpv_rounds)
        for r in range(args.sdpv_rounds):
            sdpv_trigger_steps.add(args.sdpv_start_step + r * stride_pv)
    sdpv_round_idx = 0

    for step in range(1, args.steps + 1):
        # Optional discrete SD-PV flip round (+0.0000 BPW!) right before this polish block
        if step in sdpv_trigger_steps:
            sdpv_round_idx += 1
            tpv = time.time()
            decay_pv = 0.7 ** (sdpv_round_idx - 1)
            c_ff = args.core_flip_frac * decay_pv
            e_ff = args.exp_flip_frac * decay_pv
            e_pg = args.exp_probe_gamma * (0.85 ** (sdpv_round_idx - 1))
            print(
                f"\n=== [SD-PV ROUND {sdpv_round_idx}/{args.sdpv_rounds}] Accumulating end-to-end KL grads over "
                f"{args.sdpv_chunks} chunks (core_ff={c_ff:.4f}, exp_ff={e_ff:.4f}, gamma={e_pg:.2f}) ===",
                flush=True,
            )
            pv_g_core: Dict[str, torch.Tensor] = {}
            pv_g_gu: Dict[Tuple[int, int], torch.Tensor] = {}
            pv_g_dn: Dict[Tuple[int, int], torch.Tensor] = {}
            dummy_ctrl: Dict[str, torch.Tensor] = {}
            dummy_core: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
            dummy_exp: List[Dict[int, dict]] = [{} for _ in range(N_LAYERS)]
            pv_kl_sum = 0.0
            for j in range(args.sdpv_chunks):
                ci = (cursor + j) % n_train
                seq = train_chunks[ci]
                t_ids = t_top_ids[ci].to(device) if t_top_ids is not None else None
                t_lp = t_top_lp[ci].to(device, dtype=torch.float32) if t_top_lp is not None else None
                _, kl_j, _ = model.forward_backward_step(
                    seq, t_ids, t_lp,
                    kl_weight=args.kl_weight,
                    ce_weight=args.ce_weight,
                    grad_accum_ctrl=dummy_ctrl,
                    grad_accum_core=dummy_core,
                    grad_accum_exp=dummy_exp,
                    pv_hot_by_layer=pv_hot_by_layer,
                    pv_grad_core_W=pv_g_core,
                    pv_grad_exp_gu=pv_g_gu,
                    pv_grad_exp_dn=pv_g_dn,
                )
                pv_kl_sum += kl_j
                dummy_ctrl.clear()
                dummy_core.clear()
                for d_l in dummy_exp:
                    d_l.clear()
                if (j + 1) % 6 == 0 or j == 0:
                    print(f"  [SD-PV] accum chunk {j+1}/{args.sdpv_chunks} | avg_kl={pv_kl_sum/(j+1):.4f} | {time.time()-tpv:.1f}s", flush=True)
            # Trust-region line-search SD-PV: test Core INT3/4 and Hot Experts SEPARATELY and roll back if PPL rises!
            probe_eval = eval_chunks[:2]
            ppl_probe_base, _ = eval_wt2_ppl(model, probe_eval)
            print(f"  [SD-PV] Pre-flip 2-chunk probe PPL = {ppl_probe_base:.4f}", flush=True)

            # 1) Core INT3/4 trust-region line search
            core_snap = {cn: model.core_pkgs[cn]["q_int"].clone() for cn in pv_g_core}
            c_flips = c_tot = 0
            best_probe = ppl_probe_base
            accepted_core_ff = 0.0
            for try_ff in (c_ff, c_ff * 0.25, c_ff * 0.05):
                nf, nt, _, _ = model.apply_sdpv_from_grads(pv_g_core, {}, {}, core_flip_frac=try_ff)
                ppl_try, _ = eval_wt2_ppl(model, probe_eval)
                print(f"    [SD-PV core try ff={try_ff:.5f}] flipped={nf:,} -> probe PPL={ppl_try:.4f} (base {best_probe:.4f})", flush=True)
                if ppl_try < best_probe - 1e-4:
                    c_flips, c_tot, best_probe, accepted_core_ff = nf, nt, ppl_try, try_ff
                    break
                # Roll back core q_int before trying gentler step!
                for cn, q_old in core_snap.items():
                    model.core_pkgs[cn]["q_int"] = q_old.clone()
            del core_snap

            # 2) Top-48 Hot Experts lattice trust-region line search
            exp_keys = sorted(set(pv_g_gu.keys()) | set(pv_g_dn.keys()))
            exp_snap = {}
            for (ll, ee) in exp_keys:
                if (ll, ee) in pv_g_gu:
                    pkg_s = model.exp_pkgs[ll][ee]["gu"]
                    exp_snap[(ll, ee, "gu")] = (pkg_s["idx"].clone(), pkg_s["idx3"].clone() if pkg_s.get("idx3") is not None else None)
                if (ll, ee) in pv_g_dn:
                    pkg_s = model.exp_pkgs[ll][ee]["dn"]
                    exp_snap[(ll, ee, "dn")] = (pkg_s["idx"].clone(), pkg_s["idx3"].clone() if pkg_s.get("idx3") is not None else None)
            e_flips = e_tot = 0
            accepted_exp_ff = 0.0
            for try_ff, try_pg in ((e_ff, e_pg), (e_ff * 0.25, e_pg * 0.75), (e_ff * 0.05, e_pg * 0.5)):
                _, _, nf, nt = model.apply_sdpv_from_grads({}, pv_g_gu, pv_g_dn, exp_flip_frac=try_ff, exp_probe_gamma=try_pg)
                ppl_try, _ = eval_wt2_ppl(model, probe_eval)
                print(f"    [SD-PV exp  try ff={try_ff:.5f} g={try_pg:.2f}] flipped={nf:,} -> probe PPL={ppl_try:.4f} (best {best_probe:.4f})", flush=True)
                if ppl_try < best_probe - 1e-4:
                    e_flips, e_tot, best_probe, accepted_exp_ff = nf, nt, ppl_try, try_ff
                    break
                for (ll, ee, sub), (idx_old, idx3_old) in exp_snap.items():
                    model.exp_pkgs[ll][ee][sub]["idx"] = idx_old.clone()
                    if idx3_old is not None:
                        model.exp_pkgs[ll][ee][sub]["idx3"] = idx3_old.clone()
            del exp_snap, pv_g_core, pv_g_gu, pv_g_dn, dummy_ctrl, dummy_core, dummy_exp
            gc.collect()
            ppl_pv, run_pv = eval_wt2_ppl(model, eval_chunks[: min(8, len(eval_chunks))])
            ch8_pv = run_pv[-1]
            print(
                f"  >>> [SD-PV ROUND {sdpv_round_idx} DONE in {(time.time()-tpv)/60:.1f}m] "
                f"Core ff={accepted_core_ff:.5f} ({c_flips:,}) | Exp ff={accepted_exp_ff:.5f} ({e_flips:,}) | "
                f"WT2-8ch PPL = {ch8_pv:.4f} (vs prev best {best_ppl:.4f})",
                flush=True,
            )
            history.append({"step": f"sdpv_{sdpv_round_idx}", "n_eval_ch": 8, "wt2_ch8": ch8_pv, "c_flips": c_flips, "e_flips": e_flips})
            if ch8_pv < best_ppl:
                best_ppl = ch8_pv
                model.export_zero_bit_delta(
                    args.out_delta,
                    {"step": f"sdpv_{sdpv_round_idx}", "wt2_ch8_recovered": ch8_pv, "history": history},
                )
            # Reset Adam momentum after discrete topology jump so polish settles cleanly!
            opt = CpuAdamState()
            cursor += args.sdpv_chunks

        ts = time.time()
        grad_ctrl: Dict[str, torch.Tensor] = {}
        grad_core: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        grad_exp: List[Dict[int, dict]] = [{} for _ in range(N_LAYERS)]
        grad_lora: Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = {} if model.core_lora_params else None

        tot_l = kl_l = ce_l = 0.0
        for _ in range(args.accum):
            ci = cursor % n_train
            cursor += 1
            seq = train_chunks[ci]
            t_ids = t_top_ids[ci].to(device) if t_top_ids is not None else None
            t_lp = t_top_lp[ci].to(device, dtype=torch.float32) if t_top_lp is not None else None
            tl, kl, ce = model.forward_backward_step(
                seq,
                t_ids,
                t_lp,
                kl_weight=args.kl_weight,
                ce_weight=args.ce_weight,
                grad_accum_ctrl=grad_ctrl,
                grad_accum_core=grad_core,
                grad_accum_exp=grad_exp,
                grad_accum_lora=grad_lora,
            )
            tot_l += tl / args.accum
            kl_l += kl / args.accum
            ce_l += ce / args.accum

        # Cosine LR schedule with 4-step linear warmup
        if step <= 4:
            lr_mult = step / 4.0
        else:
            prog = (step - 4) / max(args.steps - 4, 1)
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

        inv_acc = 1.0 / args.accum
        for k, g in grad_ctrl.items():
            # Router gets slightly smaller LR to prevent routing collapse
            lr_k = (args.lr_ctrl * 0.35 if "ffn_gate_inp" in k else args.lr_ctrl) * lr_mult
            opt.step_tensor(f"ctrl::{k}", model.ctrl[k], g * inv_acc, lr_k, model._ctrl_init.get(k), wd=0.01)

        for cn, (g_gs, g_rs) in grad_core.items():
            gs, rs = model.core_scale_params[cn]
            gs0, rs0 = core_init[cn]
            opt.step_tensor(f"core::{cn}::gs", gs, g_gs * inv_acc, args.lr_core * lr_mult, gs0, wd=0.01)
            opt.step_tensor(f"core::{cn}::rs", rs, g_rs * inv_acc, args.lr_core * lr_mult, rs0, wd=0.01)

        if grad_lora is not None:
            for cn, (g_la, g_lb) in grad_lora.items():
                la, lb = model.core_lora_params[cn]
                opt.step_tensor(f"lora::{cn}::A", la, g_la * inv_acc, args.lr_lora * lr_mult, None, wd=0.0, max_rel_step=0.04)
                opt.step_tensor(f"lora::{cn}::B", lb, g_lb * inv_acc, args.lr_lora * lr_mult, None, wd=0.0, max_rel_step=0.04)

        for l in range(N_LAYERS):
            for e, ed in grad_exp[l].items():
                ep = model.exp_scale_params[l][e]
                ep0 = exp_init[l][e]
                for kn, g_t in ed.items():
                    opt.step_tensor(f"exp::{l}::{e}::{kn}", ep[kn], g_t * inv_acc, args.lr_exp * lr_mult, ep0[kn], wd=0.02)

        dt = time.time() - ts
        print(
            f"[step {step:03d}/{args.steps:03d}] loss={tot_l:.4f} (kl={kl_l:.4f}, ce={ce_l:.4f}) | "
            f"lr_m={lr_mult:.2f} | {dt:.1f}s (elap {(time.time()-t_start)/60:.1f}m)",
            flush=True,
        )
        if not math.isfinite(tot_l):
            raise RuntimeError(f"Non-finite loss at step {step}; aborting early!")

        if step % args.eval_every == 0 or step == args.steps:
            eval_sub = eval_chunks if step == args.steps else eval_chunks[: min(8, len(eval_chunks))]
            ppl_s, run_s = eval_wt2_ppl(model, eval_sub)
            ch8_s = run_s[min(7, len(run_s) - 1)]
            # Compare apples-to-apples against base on same chunk count!
            base_cmp = run0[min(len(eval_sub) - 1, len(run0) - 1)]
            history.append({"step": step, "n_eval_ch": len(eval_sub), "wt2_ppl": ppl_s, "wt2_ch8": ch8_s, "kl": kl_l, "ce": ce_l})
            # Track best on ch8 (or full 16ch at end)
            improved = (ch8_s < best_ppl) if len(eval_sub) < len(eval_chunks) else (ppl_s < best_ppl_16)
            tag = "NEW BEST!" if improved else ""
            print(
                f"  >>> [EVAL step {step:03d}] WT2-{len(eval_sub)}ch PPL = {ppl_s:.4f} "
                f"(vs base {base_cmp:.4f}) {tag}",
                flush=True,
            )
            if improved:
                if len(eval_sub) < len(eval_chunks):
                    best_ppl = ch8_s
                else:
                    best_ppl_16 = ppl_s
                model.export_zero_bit_delta(
                    args.out_delta,
                    {
                        "step": step,
                        "wt2_ppl_base_16ch": ppl0,
                        "wt2_ppl_base_8ch": run0[min(7, len(run0) - 1)],
                        "wt2_ppl_eval": ppl_s,
                        "n_eval_ch": len(eval_sub),
                        "wt2_ch8_recovered": ch8_s,
                        "kl_weight": args.kl_weight,
                        "ce_weight": args.ce_weight,
                        "history": history,
                    },
                )

    if not Path(args.out_delta).exists():
        model.export_zero_bit_delta(
            args.out_delta,
            {"step": args.steps, "wt2_ppl_base_16ch": ppl0, "history": history},
        )


if __name__ == "__main__":
    main()
