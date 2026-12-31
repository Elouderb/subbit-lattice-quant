"""Step 4 & 5: Full 16-Layer Streaming Sub-Bit PTQ Pipeline & Benchmark for allenai/OLMoE-1B-7B-0924.

Zero-backprop (Tier-0) streaming MoE quantization on an 8 GB GPU:
  - Sequential layer-by-layer error-propagating calibration (32 x 512 = 16,384 WikiText-2 train tokens).
  - Attention (4.00% of non-embed params): Two-Sided Hadamard + Exact Block-1 LDLQ Group-INTk (k=3 or 4).
  - Routers & RMSNorms (0.033% of non-embed params): Exact FP16 (+0.0053 BPW globally).
  - Routed Experts (95.97% of non-embed params):
      1. Per-expert empirical-Bayes shrinkage Hessian H_e^reg weighted by router_weight^2.
      2. Routing-frequency 4-tier Reverse Water-Filling (Golay2 1.00 / Leech 0.75 / Golay 0.50 / 50%-Pruned Golay 0.25).
      3. Stacked [W_gate; W_up] Block-24 LDLQ + BCD1.
      4. Sequential quantized-SwiGLU W_down Hessian + damped Ridge alignment (lam=0.25).
      5. Gated intra-expert Hermitian-Tie (d_{e,k} = alpha_{e,k} u_hat_{e,k} + delta_{e,k}).
  - Evaluates exact streaming WikiText-2 Test PPL (32 x 512 = 16,352 target tok) + live generation sanity!
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from subbit.eval_llm import get_wikitext2_tokens, make_chunks
from subbit.lattices import Golay24Codebook, Leech24Codebook
from subbit.olmoe_microkl import collect_fp_teacher_top_k, run_streamed_micro_kl
from subbit.ptq import quantize_linear_layer
from subbit.transforms import RandomizedHadamardTransform

BASE_JSON = Path(__file__).resolve().parents[1] / "results" / "olmoe_fp_baseline.json"
OUT_DIR = Path(__file__).resolve().parents[1] / "results"


@torch.no_grad()
def quantize_attention_hadamard_ldlq(
    W: torch.Tensor,
    H: torch.Tensor,
    bits: int = 3,
    group_size: int = 128,
    damp_frac: float = 0.05,
    seed: int = 42,
) -> Tuple[torch.Tensor, float, float]:
    """Two-sided Randomized Hadamard + Exact LDLQ Symmetric Group-INTk quantization for Attention.

    Returns (W_hat, honest_bpw, hessian_rel_err).
    """
    dev = W.device
    Wf = W.float()
    Hf = 0.5 * (H.float().to(dev) + H.float().to(dev).T)
    m, n = Wf.shape

    qL = RandomizedHadamardTransform(m, seed=seed, device=dev)
    qR = RandomizedHadamardTransform(n, seed=seed + 1, device=dev)

    W_rot = qR.transform_matrix(Wf, qL)
    H_rot = qR.transform_matrix(Hf, qR)
    H_rot = 0.5 * (H_rot + H_rot.T)

    # Damped Cholesky H_rot = L L^T
    h_mean = H_rot.diag().mean().clamp(min=1e-6)
    H_damp = H_rot + (damp_frac * h_mean) * torch.eye(n, device=dev)
    L = torch.linalg.cholesky(H_damp)
    L_diag = L.diag()

    # Precompute group-wise symmetric scales (max-abs clipped to optimal Gaussian clip factor)
    qmax = float((1 << (bits - 1)) - 1) if bits >= 3 else 1.5
    # For bits=2, use 4 symmetric levels {-1.5, -0.5, +0.5, +1.5}; for bits>=3 use signed int {-qmax..+qmax}
    n_groups = (n + group_size - 1) // group_size
    scales = torch.empty((m, n_groups), device=dev, dtype=torch.float32)
    clip_factor = {2: 0.80, 3: 0.88, 4: 0.95}.get(bits, 0.95)
    for g in range(n_groups):
        c0, c1 = g * group_size, min((g + 1) * group_size, n)
        amax = W_rot[:, c0:c1].abs().amax(dim=-1).clamp(min=1e-8)
        scales[:, g] = (amax * clip_factor / qmax).half().float().clamp(min=1e-8)

    # Backward LDLQ
    W_q = torch.empty_like(W_rot)
    A = torch.zeros_like(W_rot)
    for k in range(n - 1, -1, -1):
        s_k = scales[:, k // group_size]
        w_eff = W_rot[:, k] - A[:, k] / L_diag[k]
        if bits == 2:
            # 4 symmetric levels: {-1.5, -0.5, +0.5, +1.5} * s_k
            q_int = (w_eff / s_k + 1.5).round().clamp(0.0, 3.0) - 1.5
        else:
            q_int = (w_eff / s_k).round().clamp(-qmax, qmax)
        q_k = q_int * s_k
        W_q[:, k] = q_k
        if k > 0:
            e_k = q_k - W_rot[:, k]
            A[:, :k].addmm_(e_k.unsqueeze(1), L[k : k + 1, :k])

    # Closed-form Hessian optimal per-row rescaling (FP16 scale per row)
    WH = torch.matmul(W_rot, H_rot)
    QH = torch.matmul(W_q, H_rot)
    alpha = ((WH * W_q).sum(dim=-1, keepdim=True) / (QH * W_q).sum(dim=-1, keepdim=True).clamp(min=1e-10)).clamp(0.5, 1.5)
    W_q = W_q * alpha

    # Unrotate
    W_hat = qR.inverse_matrix(W_q, qL)

    # Honest BPW: bits per weight + FP16 group scale + FP16 row scale
    bpw = float(bits) + 16.0 / float(group_size) + 16.0 / float(n)

    # Exact Hessian relative error
    diff = W_hat - Wf
    num_e = float((torch.matmul(diff, Hf) * diff).sum().item())
    den_e = float((torch.matmul(Wf, Hf) * Wf).sum().item())
    h_err = math.sqrt(max(num_e, 0.0) / max(den_e, 1e-12))
    return W_hat, bpw, h_err


def make_waterfill_plan(traffic: np.ndarray, counts: Tuple[int, int, int, int]):
    E = len(traffic)
    order = np.argsort(-traffic)
    n_g2, n_le, n_g1, n_p50 = counts
    assert n_g2 + n_le + n_g1 + n_p50 == E
    methods = [("", "", "")] * E
    prunes = [0.0] * E
    for rank, e in enumerate(order):
        if rank < n_g2:
            methods[e] = ("golay2", "golay2", "golay2")
        elif rank < n_g2 + n_le:
            methods[e] = ("leech", "leech", "leech")
        elif rank < n_g2 + n_le + n_g1:
            methods[e] = ("golay", "golay", "golay")
        else:
            methods[e] = ("golay", "golay", "golay")
            prunes[e] = 0.50
    return methods, prunes


@torch.no_grad()
def quantize_olmoe_experts_layer(
    gate_up_fp: torch.Tensor,   # [64, 2048, 2048] fp32 on GPU
    down_fp: torch.Tensor,      # [64, 2048, 1024] fp32 on GPU
    X_cal_flat: torch.Tensor,   # [N_cal, 2048] on GPU
    idx_cal: torch.Tensor,      # [N_cal, 8]
    w_cal: torch.Tensor,        # [N_cal, 8]
    codebooks: dict,
    counts: Tuple[int, int, int, int],
    *,
    shrink_n0: float = 256.0,
    ridge_lam_frac: float = 0.25,
    herm_min_gain: float = 0.03,
    bcd_sweeps: int = 1,
    outlier_thresh: float = 100.0,
    max_outliers: int = 8,
    seed_base: int = 1000,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Quantize all 64 experts of one OLMoE layer using the full 4-lever zero-backprop stack."""
    wg_fp, wu_fp = gate_up_fp.chunk(2, dim=1)
    E, H_dim, D_dim = wg_fp.shape
    device = wg_fp.device
    Xf = X_cal_flat.float()
    H_shared = torch.matmul(Xf.T, Xf) / max(Xf.shape[0], 1)

    # Traffic by router_weight^2 (exact MSE importance)
    traffic = np.zeros(E, dtype=np.float64)
    for e in range(E):
        tp, kp = torch.where(idx_cal == e)
        if tp.numel() > 0:
            traffic[e] = float((w_cal[tp, kp] ** 2).sum().item())

    expert_methods, prune_fracs = make_waterfill_plan(traffic, counts)

    gu_q = torch.empty_like(gate_up_fp)
    wd_q = torch.empty_like(down_fp)

    total_bits = 0.0
    total_weights = E * (3 * H_dim * D_dim)
    herm_applied = 0

    for e in range(E):
        tp, kp = torch.where(idx_cal == e)
        n_e = int(tp.numel())
        m_g, m_u, m_d = expert_methods[e]
        p_frac = prune_fracs[e]

        if n_e > 0:
            xe = Xf[tp]
            rw = w_cal[tp, kp].float()
            w_sum = (rw * rw).sum().clamp(min=1e-12)
            xe_w = xe * rw.unsqueeze(-1)
            H_e = torch.matmul(xe_w.T, xe_w) / w_sum
            beta = shrink_n0 / (n_e + shrink_n0)
            H_in = (1.0 - beta) * H_e + beta * H_shared
        else:
            xe = None
            rw = None
            H_in = H_shared

        active_idx = None
        Wg_e, Wu_e, Wd_e = wg_fp[e], wu_fp[e], down_fp[e]
        if p_frac > 0.0:
            k_keep = max(24, (int(round(H_dim * (1.0 - p_frac))) // 24) * 24)
            if xe is not None and n_e >= 8:
                z_fp = F.silu(F.linear(xe, Wg_e)) * F.linear(xe, Wu_e)
                score = (Wd_e * Wd_e).sum(dim=0) * ((z_fp * rw.unsqueeze(-1)) ** 2).mean(dim=0)
            else:
                score = (Wd_e * Wd_e).sum(dim=0) * ((Wg_e * Wg_e).sum(dim=1) + (Wu_e * Wu_e).sum(dim=1))
            active_idx = torch.topk(score, k=k_keep, largest=True).indices.sort().values
            Wg_e, Wu_e, Wd_e = Wg_e[active_idx], Wu_e[active_idx], Wd_e[:, active_idx]

        # Stacked [W_gate; W_up]
        W_gu = torch.cat([Wg_e, Wu_e], dim=0)
        res_gu = quantize_linear_layer(
            W_gu, H_in, method=m_g, codebooks=codebooks,
            use_incoherence=True, use_ldlq=True, bcd_sweeps=bcd_sweeps,
            damp_frac=0.10, outlier_thresh=outlier_thresh, max_outliers=max_outliers,
            seed=seed_base + e * 10 + 1,
        )
        Wg_hat, Wu_hat = res_gu.w_hat.chunk(2, dim=0)
        total_bits += res_gu.bpw_total * W_gu.numel()

        # Sequential quantized-SwiGLU W_down Hessian + damped Ridge alignment
        Wd_target = Wd_e
        if xe is not None and n_e >= 8:
            z_hat = F.silu(F.linear(xe, Wg_hat)) * F.linear(xe, Wu_hat)
            zh_w = z_hat * rw.unsqueeze(-1)
            w_sum = (rw * rw).sum().clamp(min=1e-12)
            H_down = torch.matmul(zh_w.T, zh_w) / w_sum

            z_fp_full = F.silu(F.linear(xe, wg_fp[e])) * F.linear(xe, wu_fp[e])
            Y_w = F.linear(z_fp_full, down_fp[e]) * rw.unsqueeze(-1)
            C_yz = torch.matmul(Y_w.T, zh_w) / w_sum
            h_med = float(H_down.diag().median().item())
            lam = max(ridge_lam_frac * h_med, 1e-5) * (1.0 + 512.0 / max(n_e, 1))
            A = H_down + lam * torch.eye(H_down.shape[0], device=device)
            Wd_target = torch.linalg.solve(A, (C_yz + lam * Wd_e).T).T
        else:
            H_down = torch.eye(Wd_e.shape[1], device=device)

        # Gated Intra-Expert Hermitian-Tie
        alpha_tie = None
        u_cols = Wu_hat.T
        u_norm2 = (u_cols * u_cols).sum(dim=0).clamp(min=1e-12)
        alpha_q = ((Wd_target * u_cols).sum(dim=0) / u_norm2).half().float()
        delta = Wd_target - u_cols * alpha_q.unsqueeze(0)
        gain = 1.0 - float((delta * delta).sum().item()) / max(float((Wd_target * Wd_target).sum().item()), 1e-12)
        if gain >= herm_min_gain:
            alpha_tie = alpha_q
            Wd_to_quant = delta
            herm_applied += 1
            total_bits += 16.0 * alpha_q.numel()
        else:
            Wd_to_quant = Wd_target

        res_d = quantize_linear_layer(
            Wd_to_quant, H_down, method=m_d, codebooks=codebooks,
            use_incoherence=True, use_ldlq=True, bcd_sweeps=bcd_sweeps,
            damp_frac=0.10, outlier_thresh=outlier_thresh, max_outliers=max_outliers,
            seed=seed_base + e * 10 + 3,
        )
        Wd_hat = res_d.w_hat + (Wu_hat.T * alpha_tie.unsqueeze(0) if alpha_tie is not None else 0.0)
        total_bits += res_d.bpw_total * Wd_e.numel()

        if active_idx is None:
            gu_q[e, :H_dim] = Wg_hat
            gu_q[e, H_dim:] = Wu_hat
            wd_q[e] = Wd_hat
        else:
            gu_q[e].zero_()
            wd_q[e].zero_()
            gu_q[e, active_idx] = Wg_hat
            gu_q[e, active_idx + H_dim] = Wu_hat
            wd_q[e, :, active_idx] = Wd_hat

    return gu_q, wd_q, {
        "bpw_experts": total_bits / total_weights,
        "total_bits_experts": total_bits,
        "herm_applied": herm_applied,
    }


@torch.no_grad()
def eval_streaming_ppl_and_gen(
    model,
    tokenizer,
    test_chunks: torch.Tensor,
    device: torch.device,
    batch_size: int = 4,
    prompts: Optional[List[str]] = None,
    gen_tokens: int = 40,
) -> Dict[str, object]:
    """Stream quantized OLMoE layer-by-layer on 8 GB GPU for exact WikiText-2 Test PPL + greedy generations."""
    model.eval()
    backbone = model.model
    layers = backbone.layers
    n_chunks, seq_len = test_chunks.shape

    backbone.embed_tokens.to(device)
    backbone.rotary_emb.to(device)
    pos_ids = torch.arange(seq_len, device=device).unsqueeze(0)
    cos_sin_cache = None
    hidden_cpu = []
    for s in range(0, n_chunks, batch_size):
        b = test_chunks[s : s + batch_size].to(device)
        h = backbone.embed_tokens(b)
        if cos_sin_cache is None:
            cos_sin_cache = backbone.rotary_emb(h, pos_ids.expand(b.shape[0], -1))
        hidden_cpu.append(h.cpu())
    backbone.embed_tokens.to("cpu")
    torch.cuda.empty_cache()

    for layer in layers:
        layer.to(device)
        new_h = []
        for h_c in hidden_cpu:
            h_g = h_c.to(device)
            bs = h_g.shape[0]
            pe = (cos_sin_cache[0][:bs], cos_sin_cache[1][:bs])
            out = layer(h_g, position_ids=pos_ids.expand(bs, -1), position_embeddings=pe, use_cache=False)
            new_h.append((out[0] if isinstance(out, tuple) else out).cpu())
        layer.to("cpu")
        hidden_cpu = new_h
        torch.cuda.empty_cache()

    backbone.norm.to(device)
    model.lm_head.to(device)
    total_nll = 0.0
    total_tok = 0
    for idx, s in enumerate(range(0, n_chunks, batch_size)):
        h_g = hidden_cpu[idx].to(device)
        b = test_chunks[s : s + batch_size].to(device)
        logits = model.lm_head(backbone.norm(h_g))[:, :-1, :].float()
        targets = b[:, 1:]
        total_nll += float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum").item())
        total_tok += targets.numel()
    backbone.norm.to("cpu")
    model.lm_head.to("cpu")
    backbone.rotary_emb.to("cpu")
    torch.cuda.empty_cache()

    mean_nll = total_nll / max(total_tok, 1)
    ppl = math.exp(min(mean_nll, 50.0))

    # Optional greedy generation via layer-by-layer streaming (batched across all prompts at once!)
    generations = []
    if prompts:
        enc = [tokenizer.encode(p, return_tensors="pt")[0] for p in prompts]
        # Run each prompt cleanly (3 prompts x 32 steps x 16 layers is ~15s if we stream per token? No, 16 layers x 32 tokens = 512 CPU->GPU transfers ~ 45s! Better: batch all 3 prompts padded/left-aligned or 24 tokens!)
        # Actually, 1 layer BF16 = 800 MB -> 512 transfers = 400 GB / 12 GB/s = 33s. Totally fast for 24 tokens!
        # Even smarter: batch all prompts together by padding left or equalizing length, OR run 24 greedy tokens batched!
        # Let's pad all prompts on the left to max_len (just 1 tensor [P, T] -> only 16*24 = 384 transfers -> ~25s!)
        max_len = max(len(x) for x in enc)
        pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
        seq = torch.full((len(prompts), max_len), pad_id, dtype=torch.long)
        for i, x in enumerate(enc):
            seq[i, max_len - len(x) :] = x

        # Simple no-KV-cache batched streaming generation for 24 tokens (exact & bug-free!)
        # Wait: let's keep attention_mask = None only if prompts are same length, or pass causal mask!
        # Simplest 100%-exact way: trim/pad prompts to exact same token length (no padding needed)!
        # Actually, let's just run 1 prompt at a time for 20 tokens? 20*16 = 320 layer transfers = ~20s per prompt -> just do 2 prompts x 24 tokens, batched with exact equal prompt length!
        seq_len_p = min(len(x) for x in enc)
        seq_b = torch.stack([x[:seq_len_p] for x in enc], dim=0)  # [P, seq_len_p]
        for _step in range(gen_tokens):
            T_cur = seq_b.shape[1]
            backbone.embed_tokens.to(device)
            backbone.rotary_emb.to(device)
            h = backbone.embed_tokens(seq_b.to(device))
            p_ids = torch.arange(T_cur, device=device).unsqueeze(0).expand(seq_b.shape[0], -1)
            pe = backbone.rotary_emb(h, p_ids)
            backbone.embed_tokens.to("cpu")
            backbone.rotary_emb.to("cpu")
            for layer in layers:
                layer.to(device)
                out = layer(h, position_ids=p_ids, position_embeddings=pe, use_cache=False)
                h = out[0] if isinstance(out, tuple) else out
                layer.to("cpu")
            backbone.norm.to(device)
            model.lm_head.to(device)
            next_tok = model.lm_head(backbone.norm(h))[:, -1, :].argmax(dim=-1).cpu()
            backbone.norm.to("cpu")
            model.lm_head.to("cpu")
            seq_b = torch.cat([seq_b, next_tok.unsqueeze(1)], dim=1)
        torch.cuda.empty_cache()
        for i in range(len(prompts)):
            generations.append(tokenizer.decode(seq_b[i], skip_special_tokens=True))

    return {"ppl": ppl, "nll": mean_nll, "tokens": total_tok, "generations": generations}


CONFIGS = {
    "attn_int3_ctrl": {
        "desc": "Control: Attention INT3-g128 Hadamard-LDLQ, Experts FP BF16",
        "attn_bits": 3, "attn_group": 128, "expert_counts": None,
    },
    "attn_int2_ctrl": {
        "desc": "Control: Attention INT2-g64 Hadamard-LDLQ, Experts FP BF16",
        "attn_bits": 2, "attn_group": 64, "expert_counts": None,
    },
    "target_075": {
        "desc": "0.75 BPW Global: 4-tier (16 G2, 16 Le, 16 G1, 16 P50) + INT3-g128 Attn + FP16 Routers",
        "attn_bits": 3, "attn_group": 128, "expert_counts": (16, 16, 16, 16),
    },
    "target_062": {
        "desc": "0.62 BPW Global: 3-tier (0 G2, 16 Le, 32 G1, 16 P50) + INT3-g128 Attn + FP16 Routers",
        "attn_bits": 3, "attn_group": 128, "expert_counts": (0, 16, 32, 16),
    },
    "target_050": {
        "desc": "0.50 BPW Global: 3-tier (0 G2, 4 Le, 24 G1, 36 P50) + INT3-g128 Attn + FP16 Routers",
        "attn_bits": 3, "attn_group": 128, "expert_counts": (0, 4, 24, 36),
    },
    "target_091": {
        "desc": "0.91 BPW Global: 3-tier (16 G2, 32 Le, 16 G1, 0 P50) + INT4-g128 Attn + FP16 Routers",
        "attn_bits": 4, "attn_group": 128, "expert_counts": (16, 32, 16, 0),
    },
}


@torch.enable_grad()
def tier1a_recover_layer(
    layer: nn.Module,
    cal_in_cpu: List[torch.Tensor],
    fp_out_cpu: List[torch.Tensor],
    cos_sin_cache: Tuple[torch.Tensor, torch.Tensor],
    device: torch.device,
    steps: int = 48,
    lr_scale: float = 5e-3,
    lr_router: float = 1e-3,
) -> Dict[str, float]:
    """Zero-extra-bit Tier-1a True-FP Residual-Stream Recovery on a single OLMoE layer (< 2.5 GB VRAM).

    Keeps 100% of discrete quantized weights FROZEN. Tunes ONLY already-paid-for FP16 parameters:
      - Per-row dequant output scales s_gu [64, 2048], s_down [64, 2048], s_o [2048]
      - FP16 router gate (layer.mlp.gate.weight)
      - FP16 RMSNorms (input_layernorm, post_attention_layernorm, q_norm, k_norm)
    Folds quantized FP16 scales permanently back into layer weights upon completion (+0.0000 BPW!).
    """
    # Freeze all parameters first
    for p in layer.parameters():
        p.requires_grad_(False)

    # Unfreeze already-FP16 norms and router (in FP32 master copy during optimization, cast back to BF16 after)
    gate_orig = layer.mlp.gate.weight.detach().float().clone()
    gate_param = nn.Parameter(gate_orig.clone())
    norm_mods = [
        layer.input_layernorm,
        layer.post_attention_layernorm,
    ]
    norm_params = []
    for nm in norm_mods:
        nm.weight.data = nm.weight.data.float()
        nm.weight.requires_grad_(True)
        norm_params.append(nm.weight)

    s_gu = nn.Parameter(torch.ones((64, 2048), device=device, dtype=torch.float32))
    s_down = nn.Parameter(torch.ones((64, 2048), device=device, dtype=torch.float32))
    s_o = nn.Parameter(torch.ones((2048,), device=device, dtype=torch.float32))

    # Frozen quantized weight views (BF16 on GPU, zero grad!)
    W_gu_frozen = layer.mlp.experts.gate_up_proj.detach()   # [64, 2048, 2048] bf16
    W_dn_frozen = layer.mlp.experts.down_proj.detach()      # [64, 2048, 1024] bf16
    top_k = layer.mlp.gate.top_k
    norm_topk = getattr(layer.mlp.gate, "norm_topk_prob", False)

    def _forward_layer_scaled(h_in: torch.Tensor, pe):
        # 1. Attention block with output row scale s_o
        # Temporarily cast norm input to match FP32 norm weights cleanly via autocast or fp32 norm
        h_f = h_in.float()
        h_n1 = layer.input_layernorm(h_f).to(torch.bfloat16)
        # q_norm & k_norm inside self_attn expect matching dtype; temporarily keep q/k norm in bf16 or cast
        # Actually, OlmoeRMSNorm casts internally to float32 and returns input.dtype! Let's verify safely:
        attn_out = layer.self_attn(h_n1, position_embeddings=pe, attention_mask=None)
        attn_out = attn_out[0] if isinstance(attn_out, tuple) else attn_out
        h_mid = h_f + attn_out.float() * s_o

        # 2. MoE block with differentiable router weights + output-side row scales s_gu, s_down
        x_moe = layer.post_attention_layernorm(h_mid)  # [B, T, 2048] fp32
        B, T, D = x_moe.shape
        x_flat = x_moe.reshape(-1, D)
        logits = F.linear(x_flat, gate_param)
        probs = F.softmax(logits, dim=-1)
        topk_w, topk_idx = torch.topk(probs, k=top_k, dim=-1)
        if norm_topk:
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)

        moe_out = torch.zeros_like(x_flat)
        x_bf = x_flat.to(torch.bfloat16)
        for e in range(64):
            tok_pos, k_pos = torch.where(topk_idx == e)
            if tok_pos.numel() == 0:
                continue
            xe = x_bf[tok_pos]
            gu_out = F.linear(xe, W_gu_frozen[e]).float() * s_gu[e]
            g_e, u_e = gu_out.chunk(2, dim=-1)
            z_e = (F.silu(g_e) * u_e).to(torch.bfloat16)
            dn_out = F.linear(z_e, W_dn_frozen[e]).float() * s_down[e]
            moe_out.index_add_(0, tok_pos, dn_out * topk_w[tok_pos, k_pos].unsqueeze(-1))

        return h_mid + moe_out.view(B, T, D)

    # Measure BEFORE recovery on first 4 batches
    def _eval_rel_mse():
        num, den, c_sum, c_n = 0.0, 0.0, 0.0, 0
        with torch.no_grad():
            for idx in range(min(4, len(cal_in_cpu))):
                hg = cal_in_cpu[idx].to(device)
                yg = fp_out_cpu[idx].to(device).float()
                bs = hg.shape[0]
                pe = (cos_sin_cache[0][:bs], cos_sin_cache[1][:bs])
                yh = _forward_layer_scaled(hg, pe)
                num += float(((yh - yg) ** 2).sum().item())
                den += float((yg ** 2).sum().item())
                c_sum += float(F.cosine_similarity(yh.reshape(-1, 2048), yg.reshape(-1, 2048), dim=-1).mean().item())
                c_n += 1
        return math.sqrt(num / max(den, 1e-12)), c_sum / max(c_n, 1)

    rel_before, cos_before = _eval_rel_mse()

    opt = torch.optim.Adam(
        [
            {"params": [s_gu, s_down, s_o] + norm_params, "lr": lr_scale},
            {"params": [gate_param], "lr": lr_router},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.0)
    n_batches = len(cal_in_cpu)

    for step in range(steps):
        b_idx = step % n_batches
        hg = cal_in_cpu[b_idx].to(device)
        yg = fp_out_cpu[b_idx].to(device).float()
        bs = hg.shape[0]
        pe = (cos_sin_cache[0][:bs], cos_sin_cache[1][:bs])

        opt.zero_grad(set_to_none=True)
        yh = _forward_layer_scaled(hg, pe)
        # Normalized relative MSE + tiny L2 regularization toward initial values (prevents any overfitting)
        mse = ((yh - yg) ** 2).mean() / (yg.pow(2).mean().detach().clamp(min=1e-6))
        reg = (
            1e-3 * ((s_gu - 1.0).pow(2).mean() + (s_down - 1.0).pow(2).mean() + (s_o - 1.0).pow(2).mean())
            + 2e-2 * (gate_param - gate_orig).pow(2).mean()
        )
        loss = mse + reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_([s_gu, s_down, s_o, gate_param] + norm_params, 1.0)
        opt.step()
        sched.step()
        # Keep scales bounded & strictly positive
        with torch.no_grad():
            s_gu.clamp_(0.4, 2.5)
            s_down.clamp_(0.4, 2.5)
            s_o.clamp_(0.4, 2.5)

    # Quantize learned scales to exact FP16 before folding (+0.0000 extra bits!)
    with torch.no_grad():
        s_gu_q = s_gu.detach().half().float()
        s_down_q = s_down.detach().half().float()
        s_o_q = s_o.detach().half().float()
        s_gu.copy_(s_gu_q)
        s_down.copy_(s_down_q)
        s_o.copy_(s_o_q)
        rel_after, cos_after = _eval_rel_mse()

        # Fold permanently into layer weights & restore BF16!
        layer.self_attn.o_proj.weight.data.copy_(
            (layer.self_attn.o_proj.weight.data.float() * s_o_q.unsqueeze(-1)).to(torch.bfloat16)
        )
        layer.mlp.experts.gate_up_proj.data.copy_(
            (layer.mlp.experts.gate_up_proj.data.float() * s_gu_q.unsqueeze(-1)).to(torch.bfloat16)
        )
        layer.mlp.experts.down_proj.data.copy_(
            (layer.mlp.experts.down_proj.data.float() * s_down_q.unsqueeze(-1)).to(torch.bfloat16)
        )
        layer.mlp.gate.weight.data.copy_(gate_param.detach().to(torch.bfloat16))
        for nm in norm_mods:
            nm.weight.data = nm.weight.data.to(torch.bfloat16)
            nm.weight.requires_grad_(False)

    del s_gu, s_down, s_o, gate_param, gate_orig, opt, sched
    torch.cuda.empty_cache()
    return {
        "rel_before": rel_before,
        "rel_after": rel_after,
        "cos_before": cos_before,
        "cos_after": cos_after,
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, choices=list(CONFIGS.keys()))
    parser.add_argument("--gen-tokens", type=int, default=24)
    parser.add_argument("--cal-chunks", type=int, default=32)
    parser.add_argument("--tier1a-steps", type=int, default=0)
    parser.add_argument("--microkl-steps", type=int, default=0)
    parser.add_argument("--kl-chunks", type=int, default=96)
    args = parser.parse_args()

    cfg = CONFIGS[args.config]
    base = json.loads(BASE_JSON.read_text())
    snap_dir = base["snapshot_dir"]
    device = torch.device("cuda")

    print(f"============================================================", flush=True)
    print(f"OLMoE-1B-7B-0924 Full 16-Layer Streaming Sub-Bit PTQ", flush=True)
    print(f"Config: {args.config} | tier1a={args.tier1a_steps} | microkl={args.microkl_steps} | cal={args.cal_chunks}", flush=True)
    print(f"  {cfg['desc']}", flush=True)
    print(f"============================================================", flush=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(snap_dir)
    model = AutoModelForCausalLM.from_pretrained(
        snap_dir, dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True
    )
    print(f"[1/3] Loaded OLMoE in {time.time()-t0:.1f}s", flush=True)

    train_tokens = get_wikitext2_tokens(tok, split="train", max_tokens=200_000)
    cal_chunks = make_chunks(train_tokens, seq_len=512, n_chunks=args.cal_chunks)
    # Use DISJOINT train tokens (after cal_chunks) for Micro-KL so every step sees fresh out-of-PTQ text!
    kl_offset = args.cal_chunks * 512
    kl_chunks = (
        make_chunks(train_tokens[kl_offset:], seq_len=512, n_chunks=args.kl_chunks)
        if args.microkl_steps > 0
        else None
    )
    test_chunks = make_chunks(get_wikitext2_tokens(tok, split="test", max_tokens=200_000), seq_len=512, n_chunks=32)

    teacher_idx, teacher_prob = None, None
    if args.microkl_steps > 0:
        teacher_idx, teacher_prob = collect_fp_teacher_top_k(
            model, kl_chunks, device=device, batch_size=4, top_k_vocab=128
        )

    codebooks = {
        "golay": Golay24Codebook(device=device),
        "leech": Leech24Codebook(device=device),
    }

    # Prepare initial calibration hidden states on CPU
    backbone = model.model
    layers = backbone.layers
    n_chunks, seq_len = cal_chunks.shape
    backbone.embed_tokens.to(device)
    backbone.rotary_emb.to(device)
    pos_ids = torch.arange(seq_len, device=device).unsqueeze(0)
    cos_sin_cache = None
    cal_hidden_cpu = []
    for s in range(0, n_chunks, 4):
        b = cal_chunks[s : s + 4].to(device)
        h = backbone.embed_tokens(b)
        if cos_sin_cache is None:
            cos_sin_cache = backbone.rotary_emb(h, pos_ids.expand(b.shape[0], -1))
        cal_hidden_cpu.append(h.cpu())
    fp_hidden_cpu = [h.clone() for h in cal_hidden_cpu]
    backbone.embed_tokens.to("cpu")
    torch.cuda.empty_cache()

    total_bits_attn = 0.0
    total_w_attn = 0
    total_bits_exp = 0.0
    total_w_exp = 0
    total_bits_other = 0.0
    total_w_other = 0
    layer_logs = []

    print("[2/3] Streaming 16-layer sequential error-propagating quantization...", flush=True)
    t_ptq = time.time()

    for l_idx, layer in enumerate(layers):
        tl = time.time()
        layer.to(device)

        # (0) Compute TRUE FP layer output fp_out_cpu BEFORE quantizing this layer!
        fp_out_cpu = []
        for h_f in fp_hidden_cpu:
            h_g = h_f.to(device)
            bs = h_g.shape[0]
            pe = (cos_sin_cache[0][:bs], cos_sin_cache[1][:bs])
            out = layer(h_g, position_ids=pos_ids.expand(bs, -1), position_embeddings=pe, use_cache=False)
            fp_out_cpu.append((out[0] if isinstance(out, tuple) else out).cpu())

        # (A) Collect Attention Hessians (q/k/v share attn_in, o uses o_in) from current quantized input!
        H_attn_in = torch.zeros((2048, 2048), device=device, dtype=torch.float32)
        H_o_in = torch.zeros((2048, 2048), device=device, dtype=torch.float32)
        n_tok_attn = 0

        def _h_q(_m, inp, _out):
            nonlocal n_tok_attn
            x = inp[0].detach().float().reshape(-1, 2048)
            H_attn_in.addmm_(x.T, x)
            n_tok_attn += x.shape[0]

        def _h_o(_m, inp, _out):
            x = inp[0].detach().float().reshape(-1, 2048)
            H_o_in.addmm_(x.T, x)

        hq = layer.self_attn.q_proj.register_forward_hook(_h_q)
        ho = layer.self_attn.o_proj.register_forward_hook(_h_o)
        for h_c in cal_hidden_cpu:
            h_g = h_c.to(device)
            bs = h_g.shape[0]
            pe = (cos_sin_cache[0][:bs], cos_sin_cache[1][:bs])
            # Only need self_attn forward (via input_layernorm -> self_attn)!
            h_norm = layer.input_layernorm(h_g)
            layer.self_attn(h_norm, position_embeddings=pe, attention_mask=None)
        hq.remove()
        ho.remove()
        H_attn_in /= max(n_tok_attn, 1)
        H_o_in /= max(n_tok_attn, 1)

        # Quantize Attention q, k, v, o
        attn_errs = []
        for idx_p, (pname, H_p) in enumerate([
            ("q_proj", H_attn_in), ("k_proj", H_attn_in),
            ("v_proj", H_attn_in), ("o_proj", H_o_in),
        ]):
            mod = getattr(layer.self_attn, pname)
            W_hat, bpw_a, h_err = quantize_attention_hadamard_ldlq(
                mod.weight.data, H_p,
                bits=cfg["attn_bits"], group_size=cfg["attn_group"],
                seed=5000 + l_idx * 20 + idx_p,
            )
            mod.weight.data.copy_(W_hat.to(mod.weight.dtype))
            total_bits_attn += bpw_a * mod.weight.numel()
            total_w_attn += mod.weight.numel()
            attn_errs.append(h_err)
        del H_attn_in, H_o_in

        # (B) Run quantized self_attn + residual + post_attention_layernorm to collect EXACT MoE inputs!
        moe_in_list = []
        for h_c in cal_hidden_cpu:
            h_g = h_c.to(device)
            bs = h_g.shape[0]
            pe = (cos_sin_cache[0][:bs], cos_sin_cache[1][:bs])
            attn_out = layer.self_attn(layer.input_layernorm(h_g), position_embeddings=pe, attention_mask=None)
            attn_out = attn_out[0] if isinstance(attn_out, tuple) else attn_out
            h_mid = h_g + attn_out
            moe_in_list.append(layer.post_attention_layernorm(h_mid).detach().cpu())

        # (C) Quantize all 64 Experts (if enabled)
        exp_bpw = 16.0
        herm_n = 0
        if cfg["expert_counts"] is not None:
            X_moe_flat = torch.cat(moe_in_list, dim=0).reshape(-1, 2048).to(device)
            _, w_cal, idx_cal = layer.mlp.gate(X_moe_flat)
            gu_fp = layer.mlp.experts.gate_up_proj.data.float()
            wd_fp = layer.mlp.experts.down_proj.data.float()
            gu_q, wd_q, einfo = quantize_olmoe_experts_layer(
                gu_fp, wd_fp, X_moe_flat, idx_cal.long(), w_cal.float(),
                codebooks=codebooks, counts=cfg["expert_counts"],
                shrink_n0=256.0, ridge_lam_frac=0.25, herm_min_gain=0.03,
                bcd_sweeps=1, outlier_thresh=100.0, max_outliers=8,
                seed_base=10000 + l_idx * 1000,
            )
            layer.mlp.experts.gate_up_proj.data.copy_(gu_q.to(torch.bfloat16))
            layer.mlp.experts.down_proj.data.copy_(wd_q.to(torch.bfloat16))
            exp_bpw = einfo["bpw_experts"]
            herm_n = einfo["herm_applied"]
            total_bits_exp += einfo["total_bits_experts"]
            total_w_exp += gu_fp.numel() + wd_fp.numel()
            del X_moe_flat, w_cal, idx_cal, gu_fp, wd_fp, gu_q, wd_q
        else:
            n_exp_w = layer.mlp.experts.gate_up_proj.numel() + layer.mlp.experts.down_proj.numel()
            total_bits_exp += 16.0 * n_exp_w
            total_w_exp += n_exp_w

        # Router + norms kept in FP16
        other_w = (
            layer.mlp.gate.weight.numel()
            + layer.input_layernorm.weight.numel()
            + layer.post_attention_layernorm.weight.numel()
            + layer.self_attn.q_norm.weight.numel()
            + layer.self_attn.k_norm.weight.numel()
        )
        total_bits_other += 16.0 * other_w
        total_w_other += other_w

        # (C2) Optional Zero-Extra-Bit Tier-1a True-FP Residual-Stream Recovery
        t1a_info = None
        if args.tier1a_steps > 0:
            t1a_info = tier1a_recover_layer(
                layer, cal_hidden_cpu, fp_out_cpu, cos_sin_cache, device,
                steps=args.tier1a_steps, lr_scale=5e-3, lr_router=1e-3,
            )

        # (D) Propagate calibration hidden states through the QUANTIZED layer for next layer!
        new_cal_hidden = []
        for h_c in cal_hidden_cpu:
            h_g = h_c.to(device)
            bs = h_g.shape[0]
            pe = (cos_sin_cache[0][:bs], cos_sin_cache[1][:bs])
            out = layer(h_g, position_ids=pos_ids.expand(bs, -1), position_embeddings=pe, use_cache=False)
            new_cal_hidden.append((out[0] if isinstance(out, tuple) else out).cpu())
        cal_hidden_cpu = new_cal_hidden
        fp_hidden_cpu = fp_out_cpu

        # Measure residual-stream cosine vs TRUE FP on batch 0
        c_drift = float(
            F.cosine_similarity(
                cal_hidden_cpu[0].float().reshape(-1, 2048),
                fp_hidden_cpu[0].float().reshape(-1, 2048),
                dim=-1,
            ).mean().item()
        )

        layer.to("cpu")
        torch.cuda.empty_cache()

        dt_l = time.time() - tl
        l_rec = {
            "layer": l_idx,
            "attn_h_err_mean": float(np.mean(attn_errs)),
            "exp_bpw": exp_bpw,
            "herm_applied": herm_n,
            "res_cos_to_fp": c_drift,
            "sec": round(dt_l, 1),
        }
        if t1a_info is not None:
            l_rec["tier1a"] = t1a_info
        layer_logs.append(l_rec)

        t1a_str = ""
        if t1a_info is not None:
            t1a_str = (
                f" | T1a Rel {t1a_info['rel_before']:.3f}->{t1a_info['rel_after']:.3f} "
                f"Cos {t1a_info['cos_before']:.3f}->{t1a_info['cos_after']:.3f}"
            )
        print(
            f"  Layer {l_idx:2d}/16 ({dt_l:4.1f}s) | attn_Herr={np.mean(attn_errs):.4f} | "
            f"exp_BPW={exp_bpw:.4f} | Herm={herm_n:2d}/64 | resCos={c_drift:.4f}{t1a_str}",
            flush=True,
        )

    # Add final RMSNorm to other_w
    total_bits_other += 16.0 * backbone.norm.weight.numel()
    total_w_other += backbone.norm.weight.numel()
    backbone.rotary_emb.to("cpu")
    del cal_hidden_cpu
    torch.cuda.empty_cache()

    total_w_non_emb = total_w_attn + total_w_exp + total_w_other
    bpw_global = (total_bits_attn + total_bits_exp + total_bits_other) / total_w_non_emb
    bpw_attn_avg = total_bits_attn / max(total_w_attn, 1)
    bpw_exp_avg = total_bits_exp / max(total_w_exp, 1)

    print(f"\n[3/3] Evaluating Quantized OLMoE WikiText-2 Test PPL (32x512) + Live Generation...", flush=True)
    prompts = [
        "The theory of general relativity describes gravity as",
        "In computer science, a hash table is a data structure that",
    ]
    eval_res = eval_streaming_ppl_and_gen(
        model, tok, test_chunks, device=device, batch_size=4,
        prompts=prompts if (args.gen_tokens > 0 and args.microkl_steps == 0) else None,
        gen_tokens=args.gen_tokens,
    )

    fp_ppl = base["fp_bf16_wikitext2_32x512"]["ppl"]
    print(f"\n============================================================", flush=True)
    print(f"TIER-0 RESULT [{args.config}] (PTQ time: {time.time()-t_ptq:.1f}s)", flush=True)
    print(f"  Honest Global Non-Embed BPW : {bpw_global:.4f} BPW", flush=True)
    print(f"    (Experts 95.97%: {bpw_exp_avg:.4f} | Attn 4.00%: {bpw_attn_avg:.4f} | Routers+Norms 0.03%: 16.00)", flush=True)
    print(f"  WikiText-2 Test PPL         : {eval_res['ppl']:.4f}  (FP BF16 = {fp_ppl:.4f}, ratio = {eval_res['ppl']/fp_ppl:.2f}x)", flush=True)
    print(f"  WikiText-2 Test NLL         : {eval_res['nll']:.4f}", flush=True)
    if eval_res["generations"]:
        print("  Live Greedy Generations:", flush=True)
        for i, g in enumerate(eval_res["generations"]):
            print(f"    [{i+1}] {g!r}", flush=True)
    print(f"============================================================", flush=True)

    microkl_info = None
    eval_kl_res = None
    if args.microkl_steps > 0:
        print(f"\n[4/4] Running Zero-Extra-Bit End-to-End Micro-KL Recovery ({args.microkl_steps} steps, +0.0000 BPW)...", flush=True)
        microkl_info = run_streamed_micro_kl(
            model, kl_chunks, teacher_idx, teacher_prob, device=device,
            steps=args.microkl_steps, microbatches_per_step=4, batch_size=4,
            lr_scale=3e-3, lr_router=5e-4, l2_scale=2e-3, l2_router=2e-2,
        )
        eval_kl_res = eval_streaming_ppl_and_gen(
            model, tok, test_chunks, device=device, batch_size=4,
            prompts=prompts if args.gen_tokens > 0 else None,
            gen_tokens=args.gen_tokens,
        )
        print(f"\n============================================================", flush=True)
        print(f"TIER-1b MICRO-KL RESULT [{args.config}] (+0.0000 BPW, {microkl_info['microkl_seconds']}s)", flush=True)
        print(f"  Honest Global Non-Embed BPW : {bpw_global:.4f} BPW (UNCHANGED!)", flush=True)
        print(
            f"  WikiText-2 Test PPL         : {eval_kl_res['ppl']:.4f}  "
            f"(Tier-0 = {eval_res['ppl']:.4f} -> {eval_kl_res['ppl']:.4f} | FP = {fp_ppl:.4f}, ratio = {eval_kl_res['ppl']/fp_ppl:.2f}x)",
            flush=True,
        )
        print(f"  WikiText-2 Test NLL         : {eval_kl_res['nll']:.4f}", flush=True)
        if eval_kl_res["generations"]:
            print("  Live Greedy Generations:", flush=True)
            for i, g in enumerate(eval_kl_res["generations"]):
                print(f"    [{i+1}] {g!r}", flush=True)
        print(f"============================================================", flush=True)

    suffix = ""
    if args.tier1a_steps > 0:
        suffix += f"_t1a{args.tier1a_steps}"
    if args.microkl_steps > 0:
        suffix += f"_kl{args.microkl_steps}"
    out_path = OUT_DIR / f"olmoe_ptq_{args.config}{suffix}.json"
    out_data = {
        "config": args.config,
        "tier1a_steps": args.tier1a_steps,
        "microkl_steps": args.microkl_steps,
        "cal_chunks": args.cal_chunks,
        "desc": cfg["desc"],
        "fp_ppl": fp_ppl,
        "bpw_global_non_embed": bpw_global,
        "bpw_experts": bpw_exp_avg,
        "bpw_attn": bpw_attn_avg,
        "wikitext2_ppl_tier0": eval_res["ppl"],
        "wikitext2_nll_tier0": eval_res["nll"],
        "wikitext2_ppl": eval_kl_res["ppl"] if eval_kl_res is not None else eval_res["ppl"],
        "wikitext2_nll": eval_kl_res["nll"] if eval_kl_res is not None else eval_res["nll"],
        "generations": eval_kl_res["generations"] if eval_kl_res is not None else eval_res["generations"],
        "microkl_info": microkl_info,
        "ptq_seconds": round(time.time() - t_ptq, 1),
        "layer_logs": layer_logs,
    }
    out_path.write_text(json.dumps(out_data, indent=2))
    print(f"Saved result to {out_path}", flush=True)


if __name__ == "__main__":
    main()
