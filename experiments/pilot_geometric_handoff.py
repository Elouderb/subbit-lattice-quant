"""Falsifiable Pilot Test of geometric_compression_handoff.md on Qwen4-35B-A3B (Layers 0, 19, 39).

Tests at EXACT matched honest BPW (0.50 and 0.75 BPW) evaluated under TRUE per-expert H_in[l,e]:
  1. Sec 6 Spectral Screen: lower-bound Frobenius error of scaled orthogonal companion + rank-r core.
  2. Sec 2 Useful Oracle (Independent Weighted SVD): Delta_r = [W L]_r L^{-1} (FP16 / INT8 / INT4).
  3. Sec 3 Shared Dictionary across 256 Experts: W_e ~ C_e V_l^T where V_l [2048, r] is shared
     across all 256 experts (costing ~0.00006 BPW/rank!), storing C_e [1024, r] in INT4 / INT2 / Leech.
  4. Sec 2 + 3 Hybrid Residual Coding: G = Shared-V_l INT4 (0.25 BPW) + Golay-24 Lattice Residual (0.50 BPW)
     vs Pure Leech-24 Lattice (0.75 BPW) vs Pure Golay-24 Lattice (0.50 BPW)!
  5. Sec 6 Givens Rotation Core (1, 2, 4, 8 disjoint stages per side around learned diagonal D)
     compared at matched byte budget vs diagonal-only control and Weighted SVD!
"""

from __future__ import annotations

import math
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/home/ethos/llama.cpp-qwen4/gguf-py")
sys.path.insert(0, "/home/ethos/subbit_quant")

import gguf
from subbit.full_hessian import SBH1Reader, SBH3Reader
from subbit.gguf_q8 import dequantize_ggml_to_fp32
from subbit.packed_lattice import PackedLatticeContext
from subbit.ptq import quantize_linear_layer


def h_rel_err(W_hat: torch.Tensor, W: torch.Tensor, H: torch.Tensor) -> float:
    diff = W_hat - W
    num = float((torch.matmul(diff, H) * diff).sum().item())
    den = float((torch.matmul(W, H) * W).sum().item())
    return math.sqrt(max(num, 0.0) / max(den, 1e-12))


def companion_spectral_screen(W: torch.Tensor, b_blocks: int = 1, r_corr: int = 0) -> tuple[float, float]:
    """Sec 6 falsifiable lower bound on ||W - (sQCQ^T + UV^T)||_F / ||W||_F for b companion blocks + rank r."""
    sv = torch.linalg.svdvals(W.float()).sort().values  # ascending
    n = sv.numel()
    win = n - 2 * b_blocks - 2 * r_corr
    if win <= 1:
        return 0.0, 0.0
    # Tightest contiguous window of length `win` minimizing sum (sv_i - mean)^2
    cs1 = torch.cat([torch.zeros(1, device=sv.device), sv.cumsum(0)])
    cs2 = torch.cat([torch.zeros(1, device=sv.device), (sv * sv).cumsum(0)])
    s1 = cs1[win:] - cs1[:-win]
    s2 = cs2[win:] - cs2[:-win]
    var_sum = (s2 - (s1 * s1) / win).clamp(min=0.0)
    min_err2 = float(var_sum.min().item())
    tot2 = float((sv * sv).sum().item())
    # Also compute condition/flatness: sv[0.9]/sv[0.1]
    flat = float((sv[int(0.9 * n)] / sv[int(0.1 * n)].clamp(min=1e-12)).item())
    return math.sqrt(min_err2 / max(tot2, 1e-12)), flat


def quant_sym_per_col(X: torch.Tensor, bits: int) -> torch.Tensor:
    """Symmetric per-column uniform INTk quantization (honest fp16 scale per col)."""
    qmax = float((1 << (bits - 1)) - 1) if bits >= 3 else (1.5 if bits == 2 else 0.5)
    amax = X.abs().amax(dim=0, keepdim=True).clamp(min=1e-8)
    if bits == 2:
        # 4-level symmetric {-1.5, -0.5, +0.5, +1.5}
        sc = (amax * 0.85 / 1.5).half().float().clamp(min=1e-8)
        q = ((X / sc - 0.5).round() + 0.5).clamp(-1.5, 1.5)
        return q * sc
    sc = (amax * 0.95 / qmax).half().float().clamp(min=1e-8)
    return (X / sc).round().clamp(-qmax, qmax) * sc


@torch.no_grad()
def weighted_svd_oracle(W: torch.Tensor, L: torch.Tensor, L_inv: torch.Tensor, rank: int, bits: int = 16) -> torch.Tensor:
    """Sec 2 exact activation-weighted rank-r SVD: Delta_r = [W L]_r L^{-1}, with optional INTk quant of U, V."""
    WL = W @ L
    U, S, Vh = torch.linalg.svd(WL, full_matrices=False)
    Ur = U[:, :rank] * S[:rank].sqrt().unsqueeze(0)
    Vr = (S[:rank].sqrt().unsqueeze(1) * Vh[:rank, :]) @ L_inv  # [rank, n]
    if bits < 16:
        Ur = quant_sym_per_col(Ur, bits)
        Vr = quant_sym_per_col(Vr.T, bits).T
    return Ur @ Vr


@torch.no_grad()
def fit_givens_core(
    W: torch.Tensor,
    H: torch.Tensor,
    stages: int,
    steps: int = 150,
    lr: float = 0.05,
) -> tuple[torch.Tensor, float]:
    """Sec 6 Givens core G = Q_out(theta_L) D Q_in(theta_R)^T with `stages` disjoint pair layers per side.

    Returns (G_hat, honest_bpw). For square/rect W [m, n], D has min(m,n) entries; each stage has
    floor(dim/2) angles (charged at 8 bits per angle + 16 bits per diagonal).
    """
    m, n = W.shape
    dev = W.device
    k = min(m, n)
    # Fixed deterministic disjoint pair schedules per stage (0 index overhead!)
    def make_pairs(dim: int, s: int):
        # Stride pairing: stride = 2^s (Butterfly / FFT-like mixing across coordinates!)
        stride = 1 << (s % int(math.log2(dim)))
        idx = torch.arange(dim, device=dev)
        mask = (idx & stride) == 0
        i0 = idx[mask]
        i1 = i0 + stride
        return i0, i1

    pairs_L = [make_pairs(m, s) for s in range(stages)]
    pairs_R = [make_pairs(n, s) for s in range(stages)]

    with torch.enable_grad():
        th_L = torch.nn.Parameter(torch.zeros((stages, m // 2), device=dev))
        th_R = torch.nn.Parameter(torch.zeros((stages, n // 2), device=dev))
        d_vec = torch.nn.Parameter(torch.zeros(k, device=dev))
        # Initialize d_vec from diagonal of W
        d_vec.data.copy_(torch.linalg.svdvals(W)[:k] * 0.5)
        opt = torch.optim.Adam([th_L, th_R, d_vec], lr=lr)

        # Sample low-variance sketch L_h for fast H-norm loss ||(G - W) L_h||_F^2
        evals, evecs = torch.linalg.eigh(0.5 * (H + H.T))
        top = evals.clamp(min=0.0).topk(min(256, n))
        L_sk = evecs[:, top.indices] * top.values.sqrt().unsqueeze(0)  # [n, 256]
        WL_ref = W @ L_sk

        def apply_givens(X: torch.Tensor, th: torch.Tensor, pairs_list, transpose: bool = False):
            # Applies Q on the LEFT of X [dim, cols]
            Y = X
            seq = range(stages - 1, -1, -1) if transpose else range(stages)
            for s in seq:
                i0, i1 = pairs_list[s]
                c = torch.cos(th[s]).unsqueeze(1)
                sn = torch.sin(th[s]).unsqueeze(1)
                if transpose:
                    sn = -sn
                y0 = Y[i0]
                y1 = Y[i1]
                Y_new = Y.clone()
                Y_new[i0] = c * y0 - sn * y1
                Y_new[i1] = sn * y0 + c * y1
                Y = Y_new
            return Y

        for _ in range(steps):
            opt.zero_grad()
            # G @ L_sk = Q_L @ D @ Q_R^T @ L_sk
            z = apply_givens(L_sk, th_R, pairs_R, transpose=True)   # [n, 256]
            z_d = z[:k] * d_vec.unsqueeze(1)                         # [k, 256]
            if m > k:
                z_d = torch.cat([z_d, torch.zeros((m - k, z.shape[1]), device=dev)], dim=0)
            GL = apply_givens(z_d, th_L, pairs_L, transpose=False)   # [m, 256]
            loss = (GL - WL_ref).pow(2).sum() / WL_ref.pow(2).sum().clamp(min=1e-12)
            loss.backward()
            opt.step()

    # Reconstruct full G [m, n] with quantized 8-bit angles and fp16 diagonal
    with torch.no_grad():
        I_n = torch.eye(n, device=dev)
        # Apply Q_R^T to I_n, then D, then Q_L
        def apply_g_ng(X, th_q, pairs_list, transpose=False):
            Y = X
            seq = range(stages - 1, -1, -1) if transpose else range(stages)
            for s in seq:
                i0, i1 = pairs_list[s]
                c = torch.cos(th_q[s]).unsqueeze(1)
                sn = torch.sin(th_q[s]).unsqueeze(1)
                if transpose:
                    sn = -sn
                y0, y1 = Y[i0], Y[i1]
                Y_new = Y.clone()
                Y_new[i0] = c * y0 - sn * y1
                Y_new[i1] = sn * y0 + c * y1
                Y = Y_new
            return Y

        # Quantize angles to 8 bits on [-pi, pi]
        th_Lq = (th_L.detach() / math.pi * 127.0).round().clamp(-127, 127) * (math.pi / 127.0)
        th_Rq = (th_R.detach() / math.pi * 127.0).round().clamp(-127, 127) * (math.pi / 127.0)
        dq = d_vec.detach().half().float()
        Z = apply_g_ng(I_n, th_Rq, pairs_R, transpose=True)
        Zd = Z[:k] * dq.unsqueeze(1)
        if m > k:
            Zd = torch.cat([Zd, torch.zeros((m - k, n), device=dev)], dim=0)
        G = apply_g_ng(Zd, th_Lq, pairs_L, transpose=False)
        bpw = (stages * (m // 2 + n // 2) * 8.0 + k * 16.0) / (m * n)
    return G, bpw


@torch.no_grad()
def main():
    dev = torch.device("cuda")
    ctx = PackedLatticeContext(dev)
    codebooks = {"golay": ctx.golay, "leech": ctx.leech}
    sbh1 = SBH1Reader("/home/ethos/subbit_quant/results/qwen4_full_hessians.bin")
    sbh3 = SBH3Reader("/home/ethos/subbit_quant/results/qwen4_v3_hessians.bin")
    g_path = (
        "/home/ethos/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/"
        "snapshots/b068eeccbecff93347583944ec4d42bca763b8ce/UD-Q8_K_XL/"
        "Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf"
    )
    rg = gguf.GGUFReader(g_path)
    tmap = {t.name: t for t in rg.tensors}

    print("=== 1. SEC 6 FALSIFIABLE SPECTRAL SCREEN (Companion Lower Bounds) ===", flush=True)
    for tname in [
        "blk.0.attn_qkv_gate.weight", "blk.0.ssm_out.weight",
        "blk.3.attn_q.weight", "blk.3.attn_output.weight",
        "blk.18.ssm_out.weight", "blk.19.attn_output.weight",
    ]:
        gt = tmap[tname]
        W = dequantize_ggml_to_fp32(gt.data, gt.tensor_type.name, tuple(int(x) for x in reversed(gt.shape)), dev)
        lb1, fl = companion_spectral_screen(W, b_blocks=1, r_corr=0)
        lb16, _ = companion_spectral_screen(W, b_blocks=16, r_corr=32)
        print(f"  {tname:30s} {str(tuple(W.shape)):14s} | sv90/sv10={fl:5.2f} | companion LB(b=1,r=0)={lb1:.4f} | LB(b=16,r=32)={lb16:.4f}", flush=True)
        del W

    print("\n=== 2. HEAD-TO-HEAD AT EXACT MATCHED 0.50 & 0.75 BPW ON QWEN4-35B EXPERTS (L0, L19, L39) ===", flush=True)
    for l_idx in (0, 19, 39):
        gt_g = tmap[f"blk.{l_idx}.ffn_gate_exps.weight"]
        gt_u = tmap[f"blk.{l_idx}.ffn_up_exps.weight"]
        wg = dequantize_ggml_to_fp32(gt_g.data, gt_g.tensor_type.name, tuple(int(x) for x in reversed(gt_g.shape)), dev)
        wu = dequantize_ggml_to_fp32(gt_u.data, gt_u.tensor_type.name, tuple(int(x) for x in reversed(gt_u.shape)), dev)
        H_layer = sbh1.get_H_in(l_idx, dev)

        # Shared orthonormal input basis V_l from H_layer eigenvectors (charged ONCE across 256 experts -> 0.00006 BPW/rank!)
        ev_l, V_l_all = torch.linalg.eigh(0.5 * (H_layer + H_layer.T))
        V_l_desc = V_l_all.flip(1)  # [2048, 2048], col 0 = largest eigenvector of H_layer!

        # Test on top-4 hottest experts in layer l (evaluated under their TRUE per-expert H_in[l,e]!)
        top_ids = [int(x) for x in sbh3.top_ids[l_idx, :4]]
        # Also screen expert 0 companion LB
        W_gu0 = torch.cat([wg[top_ids[0]], wu[top_ids[0]]], dim=0)
        lb_e, fl_e = companion_spectral_screen(W_gu0, b_blocks=1, r_corr=32)
        print(f"\n--- Layer {l_idx:2d} (W_gu [1024,2048], companion LB(b=1,r=32)={lb_e:.4f}, sv90/sv10={fl_e:.2f}) ---", flush=True)

        results = {}
        for e in top_ids:
            H_e, cnt_e = sbh3.get_H_top(l_idx, e, dev)
            H_e = 0.5 * (H_e + H_e.T)
            W = torch.cat([wg[e], wu[e]], dim=0)  # [1024, 2048]
            m, n = W.shape

            # Cholesky of H_e + 0.03*I for Weighted SVD
            H_d = H_e + 0.03 * H_e.diag().mean() * torch.eye(n, device=dev)
            L_e = torch.linalg.cholesky(H_d)
            L_inv = torch.linalg.inv(L_e)

            # (1) Pure 24D Lattices (our current champion)
            for nm, meth in [("Pure Golay (0.52)", "golay"), ("Pure Leech (0.78)", "leech")]:
                r = quantize_linear_layer(W, H_e, method=meth, codebooks=codebooks, use_incoherence=True, use_ldlq=True, bcd_sweeps=2, damp_frac=0.03, outlier_thresh=100.0, max_outliers=2, seed=42+e)
                results.setdefault(nm, []).append((r.bpw_total, h_rel_err(r.w_hat, W, H_e)))

            # (2) Sec 2 Independent Weighted SVD Oracle at ~0.50 & ~0.75 BPW (INT4 & INT8)
            for nm, rk, b in [
                ("Indep W-SVD r=64 INT8 (0.76)", 64, 8),
                ("Indep W-SVD r=128 INT4 (0.76)", 128, 4),
                ("Indep W-SVD r=84 INT4 (0.50)", 84, 4),
            ]:
                Wh = weighted_svd_oracle(W, L_e, L_inv, rank=rk, bits=b)
                bpw = (rk * (m + n) * b + rk * 2 * 16.0) / (m * n)
                results.setdefault(nm, []).append((bpw, h_rel_err(Wh, W, H_e)))

            # (3) Sec 3 Shared Layer Basis V_l (from H_layer) -> W_e ~ C_e V_l^T (C_e is [1024, r]!)
            # Exact H_e-optimal projection onto span(V_l[:, :r]): C_e = W H_e V_r (V_r^T H_e V_r)^{-1}
            for nm, rk, b in [
                ("Shared-V_l r=256 INT4 (0.52)", 256, 4),
                ("Shared-V_l r=384 INT4 (0.77)", 384, 4),
                ("Shared-V_l r=192 INT8 (0.77)", 192, 8),
            ]:
                Vr = V_l_desc[:, :rk]  # [2048, rk]
                G_vv = Vr.T @ H_e @ Vr + 0.01 * torch.eye(rk, device=dev)
                C_opt = torch.linalg.solve(G_vv, (W @ H_e @ Vr).T).T  # [1024, rk]
                C_q = quant_sym_per_col(C_opt, b)
                Wh = C_q @ Vr.T
                bpw_v_amort = (n * rk * 16.0) / (256.0 * m * n)
                bpw_c = (m * rk * b + rk * 16.0) / (m * n)
                results.setdefault(nm, []).append((bpw_v_amort + bpw_c, h_rel_err(Wh, W, H_e)))

            # (4) Sec 2+3 HYBRID: Shared-V_l INT4 (r=120 -> 0.24 BPW) + Golay-24 Residual (0.51 BPW) = 0.75 BPW!
            for nm, rk, b in [
                ("HYBRID Shared-V_l(r=120,INT4)+Golay (0.76)", 120, 4),
                ("HYBRID Shared-V_l(r=64,INT8)+Golay (0.76)", 64, 8),
                ("HYBRID Indep-WSVD(r=40,INT4)+Golay (0.75)", 40, 4),
            ]:
                if "Shared" in nm:
                    Vr = V_l_desc[:, :rk]
                    G_vv = Vr.T @ H_e @ Vr + 0.01 * torch.eye(rk, device=dev)
                    C_opt = torch.linalg.solve(G_vv, (W @ H_e @ Vr).T).T
                    G_core = quant_sym_per_col(C_opt, b) @ Vr.T
                    bpw_core = (n * rk * 16.0) / (256.0 * m * n) + (m * rk * b + rk * 16.0) / (m * n)
                else:
                    G_core = weighted_svd_oracle(W, L_e, L_inv, rank=rk, bits=b)
                    bpw_core = (rk * (m + n) * b + rk * 2 * 16.0) / (m * n)
                R = W - G_core
                r_lat = quantize_linear_layer(R, H_e, method="golay", codebooks=codebooks, use_incoherence=True, use_ldlq=True, bcd_sweeps=2, damp_frac=0.03, outlier_thresh=100.0, max_outliers=0, seed=77+e)
                Wh = G_core + r_lat.w_hat
                results.setdefault(nm, []).append((bpw_core + r_lat.bpw_total, h_rel_err(Wh, W, H_e)))

            # (5) Sec 6 Givens Core (stages=4 -> 0.03 BPW) + Weighted SVD vs Diagonal-Only + Weighted SVD (first expert only)
            if e == top_ids[0] and l_idx in (0, 19):
                G_g4, bpw_g4 = fit_givens_core(W, H_e, stages=4, steps=150)
                G_g0, bpw_g0 = fit_givens_core(W, H_e, stages=0, steps=100)
                # Compare G_core + r=120 INT4 W-SVD vs Pure r=128 INT4 W-SVD!
                R_g4 = W - G_g4
                Wh_g4 = G_g4 + weighted_svd_oracle(R_g4, L_e, L_inv, rank=120, bits=4)
                Wh_g0 = G_g0 + weighted_svd_oracle(W - G_g0, L_e, L_inv, rank=126, bits=4)
                print(
                    f"  [Sec 6 Givens Pilot e={e}] G_only(st=4, {bpw_g4:.3f}b)={h_rel_err(G_g4,W,H_e):.4f} | "
                    f"G(st=4)+WSVD120 ({bpw_g4+0.703:.3f}b)={h_rel_err(Wh_g4,W,H_e):.4f} | "
                    f"Diag+WSVD126 ({bpw_g0+0.738:.3f}b)={h_rel_err(Wh_g0,W,H_e):.4f}",
                    flush=True,
                )

        for nm, vals in results.items():
            bpw_m = np.mean([v[0] for v in vals])
            err_m = np.mean([v[1] for v in vals])
            print(f"  {nm:44s} | honest_BPW={bpw_m:.4f} | TRUE H_err={err_m:.4f} (MSE={err_m**2:.4f})", flush=True)
        del wg, wu


if __name__ == "__main__":
    main()
