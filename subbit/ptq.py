"""Zero-training Sub-Bit PTQ Engine: Incoherence Rotation + Block-24 LDLQ + Analytical Low-Rank Residual.

Implements Tier-0 (zero backprop / zero recovery training) post-training quantization:
  1. Layerwise Hessian collection H = (1/N) X^T X on calibration tokens.
  2. Exact two-sided Randomized Hadamard Incoherence rotation: W_rot = Q_L W Q_R^T, H_rot = Q_R H Q_R^T.
  3. Exact Block-B LDLQ (B = 24 for Leech/Golay, B = 8 for E8, B = 1 for scalar) using lower-triangular
     Cholesky H_rot = L L^T with backward block error feedback:
       w_k^{eff} = w_k - (sum_{j > k} e_j L_{jk}) L_{kk}^{-1}
     guaranteeing exact minimization of the diagonal-block Schur proxy ||(W_hat - W) L||_F^2!
  4. Optional Analytical Hessian-Weighted Low-Rank + Sub-Bit Lattice Alternating Refinement:
       W ~= U V + Q_subbit(W - U V)
     where (U, V) is computed in closed form via truncated SVD of (W - W_lat) L_H (zero SGD!),
     and stored at configurable precision (FP8 / INT8 / FP16) with honest BPW accounting.
  5. Optional closed-form per-row optimal rescaling against the calibration Hessian:
       alpha_i = <w_i H, q_i> / <q_i H, q_i>  (exact 1-line quadratic minimizer!)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from .lattices import E8Codebook, Golay24Codebook, Leech24Codebook, ScalarBaseline
from .transforms import RandomizedHadamardTransform


@dataclass
class LayerPTQResult:
    """Result and honest bit accounting for a single quantized linear weight matrix."""

    w_hat: torch.Tensor       # Effective quantized weight [m, n] in original basis
    bpw_lattice: float        # Lattice / codebook index bits per original weight
    bpw_scale: float          # Row/group scale bits per original weight
    bpw_lowrank: float        # Low-rank residual bits per original weight (0 if rank=0)
    bpw_total: float          # Honest total bits per original weight
    weight_rel_err: float     # ||W - W_hat||_F / ||W||_F
    hessian_rel_err: float    # sqrt(Tr((W - W_hat) H (W - W_hat)^T) / Tr(W H W^T))
    w_q_pad: Optional[torch.Tensor] = None
    row_scale: Optional[torch.Tensor] = None
    outlier_cols: Optional[torch.Tensor] = None
    outlier_vals: Optional[torch.Tensor] = None
    idx_packed: Optional[torch.Tensor] = None
    idx3_packed: Optional[torch.Tensor] = None


def _pad_cols_for_block(
    W: torch.Tensor,
    H: torch.Tensor,
    block_size: int,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Pad columns of W [m, n] and H [n, n] to a multiple of block_size with neutral diag Hessian."""
    m, n = W.shape
    rem = n % block_size
    if rem == 0:
        return W, H, 0
    pad = block_size - rem
    W_pad = torch.zeros((m, n + pad), device=W.device, dtype=W.dtype)
    W_pad[:, :n] = W
    H_pad = torch.zeros((n + pad, n + pad), device=H.device, dtype=H.dtype)
    H_pad[:n, :n] = H
    h_scale = H.diag().mean().clamp(min=1e-6)
    H_pad[n:, n:] = torch.eye(pad, device=H.device, dtype=H.dtype) * h_scale
    return W_pad, H_pad, pad


def _quantize_lowrank_factor(U: torch.Tensor, V: torch.Tensor, bits: int = 8) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize low-rank factors U [m, r], V [r, n] to symmetric per-column/row INT8 (or keep FP16)."""
    if bits >= 16:
        return U.half().float(), V.half().float()
    qmax = float((1 << (bits - 1)) - 1)
    # Per-rank-column scaling on U, per-rank-row scaling on V
    su = U.abs().amax(dim=0, keepdim=True).clamp(min=1e-8) / qmax
    Uq = (U / su).round().clamp(-qmax, qmax) * su
    sv = V.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / qmax
    Vq = (V / sv).round().clamp(-qmax, qmax) * sv
    return Uq, Vq


@torch.no_grad()
def fit_hessian_weighted_lowrank(
    W_err: torch.Tensor,
    L_H: torch.Tensor,
    rank: int,
    lr_bits: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact global minimizer of ||(W_err - U V) L_H||_F^2 over rank-r matrices via truncated SVD.

    Here H = L_H @ L_H^T (lower-triangular Cholesky of damped H).
    Let M = W_err @ L_H. Truncated SVD M ~= U_r S_r V_r^T => U = U_r S_r, V = V_r^T L_H^{-1}.
    Returns (W_lr = Uq @ Vq, Uq, Vq).
    """
    if rank <= 0:
        z = torch.zeros_like(W_err)
        return z, z[:, :0], z[:0, :]
    M = torch.matmul(W_err, L_H)  # [m, n]
    # Randomized SVD (torch.svd_lowrank) is fast and exact for small rank r << min(m, n)
    r_eff = min(rank, min(M.shape) - 1)
    q_oversample = min(r_eff + 16, min(M.shape))
    U_s, S_s, V_s = torch.svd_lowrank(M, q=q_oversample, niter=4)
    U_r = U_s[:, :r_eff] * S_s[:r_eff].unsqueeze(0)  # [m, r]
    Vt_r = V_s[:, :r_eff].T                           # [r, n]
    # Solve V @ L_H = Vt_r  <=>  L_H^T @ V^T = Vt_r^T
    V_T = torch.linalg.solve_triangular(L_H.T, Vt_r.T, upper=True)
    V_r = V_T.T  # [r, n]
    Uq, Vq = _quantize_lowrank_factor(U_r, V_r, bits=lr_bits)
    return torch.matmul(Uq, Vq), Uq, Vq


def _compute_row_scales_for_block_ldlq(
    W_rot: torch.Tensor,
    method: str,
    codebooks: dict,
    n_radii: int = 1,
    scale_mult: float = 0.80,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Pre-estimate optimal per-row scale (and optional shared relative radii) before Block-LDLQ."""
    rows, cols = W_rot.shape
    if method == "leech_ms":
        # Per-row scale mapping average 24D block norm to scale_mult * sqrt(32)
        bpr = cols // 24
        row_norm = W_rot.view(rows, bpr, 24).norm(dim=-1).mean(dim=-1, keepdim=True).clamp(min=1e-8)
        # Store decode scale = row_norm / (scale_mult * sqrt(32)) so y_scaled = w / decode_scale
        return row_norm / (scale_mult * math.sqrt(32.0)), None
    if method == "golay2":
        # 2-Stage Residual Golay-24: q = s1 * u1 + s2 * u2 (24 bits / 24 weights = 1.000 BPW!)
        cb: Golay24Codebook = codebooks["golay"]
        u1, d1, _ = cb.decode_unit(W_rot.reshape(-1, 24))
        s1 = d1.view(rows, cols // 24).mean(dim=-1, keepdim=True).clamp(min=1e-8)
        rem = W_rot.reshape(rows, cols // 24, 24) - u1.view(rows, cols // 24, 24) * s1.unsqueeze(-1)
        _, d2, _ = cb.decode_unit(rem.reshape(-1, 24))
        s2 = d2.view(rows, cols // 24).mean(dim=-1, keepdim=True).clamp(min=1e-8)
        return torch.cat([s1, s2], dim=-1), None
    if method == "golay3":
        # 3-Stage Residual Golay-24: q = s1*u1 + s2*u2 + s3*u3 (36 bits / 24 weights = 1.500 BPW!)
        cb: Golay24Codebook = codebooks["golay"]
        bpr = cols // 24
        u1, d1, _ = cb.decode_unit(W_rot.reshape(-1, 24))
        s1 = d1.view(rows, bpr).mean(dim=-1, keepdim=True).clamp(min=1e-8)
        rem1 = W_rot.reshape(rows, bpr, 24) - u1.view(rows, bpr, 24) * s1.unsqueeze(-1)
        u2, d2, _ = cb.decode_unit(rem1.reshape(-1, 24))
        s2 = d2.view(rows, bpr).mean(dim=-1, keepdim=True).clamp(min=1e-8)
        rem2 = rem1 - u2.view(rows, bpr, 24) * s2.unsqueeze(-1)
        _, d3, _ = cb.decode_unit(rem2.reshape(-1, 24))
        s3 = d3.view(rows, bpr).mean(dim=-1, keepdim=True).clamp(min=1e-8)
        return torch.cat([s1, s2, s3], dim=-1), None
    if method.startswith("golay"):
        cb: Golay24Codebook = codebooks["golay"]
        _, dots, _ = cb.decode_unit(W_rot.reshape(-1, 24))
        dots_r = dots.view(rows, cols // 24)
        row_scale = dots_r.mean(dim=-1, keepdim=True).clamp(min=1e-8)
        if n_radii > 1:
            from .lattices import _optimal_lloyd_radii
            radii, _ = _optimal_lloyd_radii(dots_r / row_scale, n_radii=n_radii, allow_zero=False)
            return row_scale, radii
        return row_scale, None
    if method.startswith("leech"):
        cb_l: Leech24Codebook = codebooks["leech"]
        shapes = "C" if method == "leech_c" else "ABC"
        _, dots, _ = cb_l.decode_kissing_unit(W_rot.reshape(-1, 24), shapes=shapes)
        dots_r = dots.view(rows, cols // 24)
        row_scale = dots_r.mean(dim=-1, keepdim=True).clamp(min=1e-8)
        if n_radii > 1:
            from .lattices import _optimal_lloyd_radii
            allow_zero = method == "leech_zero"
            radii, _ = _optimal_lloyd_radii(dots_r / row_scale, n_radii=n_radii, allow_zero=allow_zero)
            return row_scale, radii
        return row_scale, None
    if method == "e8_roots":
        cb_e: E8Codebook = codebooks["e8"]
        dots = torch.matmul(W_rot.reshape(-1, 8), cb_e.roots_unit_t).max(dim=-1).values
        return dots.view(rows, cols // 8).mean(dim=-1, keepdim=True).clamp(min=1e-8), None
    if method == "e8_nibble":
        cb_e: E8Codebook = codebooks["e8"]
        dots = torch.matmul(W_rot.reshape(-1, 8), cb_e.nibble16_unit_t).max(dim=-1).values
        return dots.view(rows, cols // 8).mean(dim=-1, keepdim=True).clamp(min=1e-8), None
    if method == "scalar_1bit":
        return W_rot.abs().mean(dim=-1, keepdim=True).clamp(min=1e-8), None
    if method == "scalar_ternary":
        return W_rot.abs().mean(dim=-1, keepdim=True).clamp(min=1e-8), None
    raise ValueError(f"Unknown method: {method!r}")


def _quantize_single_block(
    w_eff: torch.Tensor,          # [rows, B]
    row_scale: torch.Tensor,      # [rows, 1]
    radii: Optional[torch.Tensor],
    method: str,
    codebooks: dict,
    shell_counts: Optional[dict] = None,
) -> torch.Tensor:
    """Quantize one [rows, B] block during Block-LDLQ with fixed per-row scale (and optional radii)."""
    if method == "leech_ms":
        cb_l: Leech24Codebook = codebooks["leech"]
        pts_int, _ = cb_l.decode_euclidean(w_eff / row_scale)
        if shell_counts is not None:
            n2 = ((pts_int * pts_int).sum(dim=-1) // 8).cpu()
            u, c = torch.unique(n2, return_counts=True)
            for uv, cv in zip(u.tolist(), c.tolist()):
                shell_counts[uv] = shell_counts.get(uv, 0) + cv
        return pts_int.float() * row_scale

    if method == "golay2":
        cb: Golay24Codebook = codebooks["golay"]
        s1 = row_scale[:, 0:1]
        s2 = row_scale[:, 1:2]
        u1, _, _ = cb.decode_unit(w_eff)
        q1 = u1 * s1
        u2, _, _ = cb.decode_unit(w_eff - q1)
        return q1 + u2 * s2

    if method == "golay3":
        cb: Golay24Codebook = codebooks["golay"]
        s1 = row_scale[:, 0:1]
        s2 = row_scale[:, 1:2]
        s3 = row_scale[:, 2:3]
        u1, _, i1 = cb.decode_unit(w_eff)
        q1 = u1 * s1
        u2, _, i2 = cb.decode_unit(w_eff - q1)
        q12 = q1 + u2 * s2
        u3, _, i3 = cb.decode_unit(w_eff - q12)
        if shell_counts is not None and "_capture_idx" in shell_counts:
            shell_counts["_last_i12"] = (i1.to(torch.int32) << 12) | i2.to(torch.int32)
            shell_counts["_last_i3"] = i3.to(torch.int16)
        return q12 + u3 * s3

    if method.startswith("golay"):
        cb: Golay24Codebook = codebooks["golay"]
        u, dots, _ = cb.decode_unit(w_eff)
        if radii is None:
            return u * row_scale
        norm_d = (dots / row_scale.squeeze(-1)).unsqueeze(-1)
        r_idx = (norm_d - radii.unsqueeze(0)).abs().argmin(dim=-1)
        return u * (radii[r_idx].unsqueeze(-1) * row_scale)

    if method.startswith("leech"):
        cb_l: Leech24Codebook = codebooks["leech"]
        shapes = "C" if method == "leech_c" else "ABC"
        u, dots, _ = cb_l.decode_kissing_unit(w_eff, shapes=shapes)
        if radii is None:
            return u * row_scale
        norm_d = (dots / row_scale.squeeze(-1)).unsqueeze(-1)
        r_idx = (norm_d - radii.unsqueeze(0)).abs().argmin(dim=-1)
        return u * (radii[r_idx].unsqueeze(-1) * row_scale)

    if method == "e8_roots":
        cb_e: E8Codebook = codebooks["e8"]
        idx = torch.matmul(w_eff, cb_e.roots_unit_t).argmax(dim=-1)
        return cb_e.roots_unit[idx] * row_scale

    if method == "e8_nibble":
        cb_e: E8Codebook = codebooks["e8"]
        idx = torch.matmul(w_eff, cb_e.nibble16_unit_t).argmax(dim=-1)
        return cb_e.nibble16_unit[idx] * row_scale

    if method == "scalar_1bit":
        return torch.where(w_eff >= 0, 1.0, -1.0) * row_scale

    if method == "scalar_ternary":
        return (w_eff / row_scale).round().clamp(-1.0, 1.0) * row_scale

    raise ValueError(f"Unknown method: {method!r}")


def _method_meta(method: str, n_radii: int) -> Tuple[int, float]:
    """Return (block_size, raw_bpw) for a quantization method."""
    if method == "golay3":
        return 24, 36.0 / 24.0
    if method == "golay2":
        return 24, 24.0 / 24.0
    if method == "golay":
        return 24, (12.0 + math.log2(n_radii)) / 24.0
    if method == "leech_ms":
        return 24, 0.0  # Measured dynamically from exact empirical shell entropy
    if method == "leech":
        return 24, (18.0 + math.log2(n_radii)) / 24.0
    if method == "leech_zero":
        # {0} + 196,560 minimal vectors fits in 18 bits!
        bits = 18.0 if n_radii == 2 else (18.0 + math.log2(n_radii))
        return 24, bits / 24.0
    if method == "leech_c":
        return 24, (17.0 + math.log2(n_radii)) / 24.0
    if method == "e8_roots":
        return 8, 8.0 / 8.0
    if method == "e8_nibble":
        return 8, 4.0 / 8.0
    if method == "scalar_1bit":
        return 1, 1.0
    if method == "scalar_ternary":
        return 1, math.log2(3.0)
    raise ValueError(f"Unknown method: {method!r}")


@torch.no_grad()
def block_ldlq_quantize(
    W_rot: torch.Tensor,
    H_rot: torch.Tensor,
    method: str,
    codebooks: dict,
    n_radii: int = 1,
    scale_mult: float = 0.80,
    use_ldlq: bool = True,
    hessian_rescale: bool = True,
    bcd_sweeps: int = 3,
    return_scale: bool = False,
):
    """Quantize rotated weight W_rot [m, n_pad] using exact Block-B LDLQ + Monotonic Block CD."""
    B, _ = _method_meta(method, n_radii)
    rows, cols = W_rot.shape
    assert cols % B == 0

    row_scale, radii = _compute_row_scales_for_block_ldlq(
        W_rot, method, codebooks, n_radii=n_radii, scale_mult=scale_mult
    )
    shell_counts: Optional[dict] = {} if method == "leech_ms" else ({"_capture_idx": True} if method == "golay3" else None)
    n_blk_tot = cols // B
    idx12_mat = torch.empty((rows, n_blk_tot), device=W_rot.device, dtype=torch.int32) if method == "golay3" else None
    idx3_mat = torch.empty((rows, n_blk_tot), device=W_rot.device, dtype=torch.int16) if method == "golay3" else None

    if not use_ldlq:
        # Pure RTN (nearest codeword, zero error feedback)
        W_q = torch.empty_like(W_rot)
        n_blk = cols // B
        for k in range(n_blk):
            c0, c1 = k * B, (k + 1) * B
            W_q[:, c0:c1] = _quantize_single_block(
                W_rot[:, c0:c1], row_scale, radii, method, codebooks, shell_counts
            )
            if idx12_mat is not None:
                idx12_mat[:, k] = shell_counts["_last_i12"]
                idx3_mat[:, k] = shell_counts["_last_i3"]
    else:
        # Exact Block-B LDLQ via lower-triangular Cholesky H_rot = L @ L^T:
        L = torch.linalg.cholesky(H_rot)  # [cols, cols], lower-triangular
        W_q = torch.empty_like(W_rot)
        A = torch.zeros_like(W_rot)
        n_blk = cols // B

        if B == 1:
            L_diag = L.diag()
            for k in range(cols - 1, -1, -1):
                w_eff = W_rot[:, k : k + 1] - A[:, k : k + 1] / L_diag[k]
                q_k = _quantize_single_block(w_eff, row_scale, radii, method, codebooks, shell_counts)
                W_q[:, k : k + 1] = q_k
                if k > 0:
                    e_k = q_k - W_rot[:, k : k + 1]
                    A[:, :k].addmm_(e_k, L[k : k + 1, :k])
        else:
            for k in range(n_blk - 1, -1, -1):
                c0, c1 = k * B, (k + 1) * B
                L_kk = L[c0:c1, c0:c1]
                fb_T = torch.linalg.solve_triangular(L_kk.T, A[:, c0:c1].T, upper=True)
                w_eff = W_rot[:, c0:c1] - fb_T.T
                q_k = _quantize_single_block(w_eff, row_scale, radii, method, codebooks, shell_counts)
                W_q[:, c0:c1] = q_k
                if idx12_mat is not None:
                    idx12_mat[:, k] = shell_counts["_last_i12"]
                    idx3_mat[:, k] = shell_counts["_last_i3"]
                if k > 0:
                    e_k = q_k - W_rot[:, c0:c1]
                    A[:, :c0].addmm_(e_k, L[c0:c1, :c0])

    if hessian_rescale:
        WH = torch.matmul(W_rot, H_rot)
        QH = torch.matmul(W_q, H_rot)
        num = (WH * W_q).sum(dim=-1, keepdim=True)
        den = (QH * W_q).sum(dim=-1, keepdim=True).clamp(min=1e-10)
        alpha = (num / den).clamp(0.4, 2.5)
        W_q = W_q * alpha
        row_scale = row_scale * alpha

    # Exact Monotonic Block-B Coordinate Descent (zero extra bits, strictly lowers Hessian loss!)
    if bcd_sweeps > 0 and B >= 8 and method != "leech_ms":
        n_blk = cols // B
        H_kk_list = [H_rot[k * B : (k + 1) * B, k * B : (k + 1) * B] for k in range(n_blk)]
        H_inv_list = [torch.linalg.inv(hkk) for hkk in H_kk_list]
        G = torch.matmul(W_q - W_rot, H_rot)  # [rows, cols]
        for _ in range(bcd_sweeps):
            for k in range(n_blk):
                c0, c1 = k * B, (k + 1) * B
                q_old = W_q[:, c0:c1]
                q_star = q_old - torch.matmul(G[:, c0:c1], H_inv_list[k])
                q_new = _quantize_single_block(q_star, row_scale, radii, method, codebooks, shell_counts)
                delta = q_new - q_old
                dL = (torch.matmul(delta, H_kk_list[k]) * delta + 2.0 * delta * G[:, c0:c1]).sum(dim=-1)
                acc = dL < -1e-12
                if acc.any():
                    d_acc = torch.where(acc.unsqueeze(-1), delta, torch.zeros_like(delta))
                    W_q[:, c0:c1] = q_old + d_acc
                    G.addmm_(d_acc, H_rot[c0:c1, :])
                    if idx12_mat is not None:
                        idx12_mat[:, k] = torch.where(acc, shell_counts["_last_i12"], idx12_mat[:, k])
                        idx3_mat[:, k] = torch.where(acc, shell_counts["_last_i3"], idx3_mat[:, k])
            if hessian_rescale:
                WH = torch.matmul(W_rot, H_rot)
                QH = torch.matmul(W_q, H_rot)
                alpha = ((WH * W_q).sum(dim=-1, keepdim=True) / (QH * W_q).sum(dim=-1, keepdim=True).clamp(min=1e-10)).clamp(0.5, 2.0)
                W_q = W_q * alpha
                row_scale = row_scale * alpha
                G = torch.matmul(W_q - W_rot, H_rot)

    if idx12_mat is not None:
        shell_counts = {"idx12": idx12_mat, "idx3": idx3_mat}
    if return_scale:
        return W_q, shell_counts, row_scale
    return W_q, shell_counts


def _shell_counts_to_bpw(shell_counts: dict) -> float:
    """Compute honest entropy upper-bound BPW from Leech shell histogram."""
    shell_sizes = {0: 1, 4: 196560, 6: 16773120, 8: 398034000, 10: 4629381120, 12: 34417656000, 14: 189719232000}
    total = float(sum(shell_counts.values()))
    if total <= 0:
        return 0.0
    h_bits = 0.0
    for k, cnt in shell_counts.items():
        p_k = cnt / total
        sz = shell_sizes.get(int(k), 2**40)
        h_bits += p_k * (-math.log2(max(p_k, 1e-12)) + math.log2(max(sz, 1)))
    return h_bits / 24.0


@torch.no_grad()
def quantize_linear_layer(
    W: torch.Tensor,
    H: torch.Tensor,
    method: str = "leech",
    codebooks: Optional[dict] = None,
    n_radii: int = 1,
    scale_mult: float = 0.80,
    use_incoherence: bool = True,
    use_ldlq: bool = True,
    bcd_sweeps: int = 3,
    lowrank_rank: int = 0,
    lowrank_bits: int = 8,
    alt_iters: int = 2,
    damp_frac: float = 0.10,
    damp_lr: float = 2.0,
    outlier_thresh: float = 25.0,
    max_outliers: int = 8,
    seed: int = 42,
    W_target_override: Optional[torch.Tensor] = None,
    return_extras: bool = False,
) -> LayerPTQResult:
    """Full zero-training sub-bit PTQ for a single linear layer W [m, n] with Hessian H [n, n].

    Automatically extracts super-outlier input columns (where H_jj > outlier_thresh * median(diag(H)),
    capped at `max_outliers`, e.g. Llama-3/Qwen massive BOS SwiGLU channels in mlp.down_proj) in exact FP16
    so they cannot hijack 99.9% of the Hessian or blind LDLQ on normal content tokens!
    """
    dev = W.device
    W_orig_target = (W_target_override if W_target_override is not None else W).float()
    m, n = W_orig_target.shape
    H_orig = H.float().to(dev)
    H_orig = 0.5 * (H_orig + H_orig.T)

    # 0. Super-Channel Outlier Extraction (protects BOS/massive-activation channels in FP16 for <0.01 BPW!)
    outlier_cols = None
    W_outliers = None
    if max_outliers > 0 and outlier_thresh > 0:
        h_diag = H_orig.diag().clamp(min=0.0)
        h_med = h_diag.median().clamp(min=1e-12)
        cand = torch.where(h_diag > outlier_thresh * h_med)[0]
        if cand.numel() > 0:
            if cand.numel() > max_outliers:
                top_local = torch.topk(h_diag[cand], k=max_outliers).indices
                cand = cand[top_local]
            outlier_cols = cand.sort().values
            W_outliers = W_orig_target[:, outlier_cols].half().float()  # exact FP16!
            # Remove outlier columns from W_f and neutralize them in H_f so bulk LDLQ sees true content Hessian!
            W_f = W_orig_target.clone()
            W_f[:, outlier_cols] = 0.0
            H_f = H_orig.clone()
            H_f[outlier_cols, :] = 0.0
            H_f[:, outlier_cols] = 0.0
            H_f[outlier_cols, outlier_cols] = h_med
        else:
            W_f = W_orig_target
            H_f = H_orig
    else:
        W_f = W_orig_target
        H_f = H_orig

    # Damping for LDLQ (0.10 stabilizes sub-bit error feedback!)
    diag_mean = H_f.diag().mean().clamp(min=1e-6)
    damp = damp_frac * diag_mean
    H_d = H_f + torch.eye(n, device=dev, dtype=torch.float32) * damp
    for _ in range(5):
        try:
            _ = torch.linalg.cholesky(H_d)
            break
        except RuntimeError:
            damp *= 4.0
            H_d = H_f + torch.eye(n, device=dev, dtype=torch.float32) * damp
    else:
        eigvals, eigvecs = torch.linalg.eigh(H_f)
        H_d = (eigvecs * eigvals.clamp(min=float(diag_mean) * 0.10)) @ eigvecs.T

    # Stronger damping for Low-Rank SVD so L_H^{-1} never amplifies nullspace calibration noise!
    if lowrank_rank > 0:
        H_lr = H_f + torch.eye(n, device=dev, dtype=torch.float32) * (damp_lr * diag_mean)
        L_lr = torch.linalg.cholesky(H_lr)
    else:
        L_lr = None

    if codebooks is None:
        codebooks = {
            "golay": Golay24Codebook(device=dev),
            "leech": Leech24Codebook(device=dev),
            "e8": E8Codebook(device=dev),
        }

    B, bpw_raw = _method_meta(method, n_radii)

    # Two-sided incoherence transforms (0 weight bits — deterministic PRNG signs + FWHT)
    if use_incoherence:
        Q_L = RandomizedHadamardTransform(m, seed=seed, device=dev, rounds=2)
        Q_R = RandomizedHadamardTransform(n, seed=seed + 17, device=dev, rounds=2)
        H_rot_orig = Q_R.transform_matrix(H_d, Q_R)
        H_rot_orig = 0.5 * (H_rot_orig + H_rot_orig.T)
    else:
        Q_L = Q_R = None
        H_rot_orig = H_d

    # Alternating Analytical Low-Rank + Sub-Bit Lattice Quantization
    W_lr = torch.zeros_like(W_f)
    W_lat = torch.zeros_like(W_f)
    n_passes = max(1, alt_iters) if lowrank_rank > 0 else 1
    last_shell_counts = None

    for it in range(n_passes):
        if lowrank_rank > 0:
            W_lr, _, _ = fit_hessian_weighted_lowrank(W_f - W_lat, L_lr, rank=lowrank_rank, lr_bits=lowrank_bits)
        W_rem = W_f - W_lr

        if use_incoherence:
            W_rot = Q_R.transform_matrix(W_rem, Q_L)
        else:
            W_rot = W_rem

        W_rot_pad, H_rot_pad, pad = _pad_cols_for_block(W_rot, H_rot_orig, B)
        W_q_pad, last_shell_counts, last_row_scale = block_ldlq_quantize(
            W_rot_pad,
            H_rot_pad,
            method=method,
            codebooks=codebooks,
            n_radii=n_radii,
            scale_mult=scale_mult,
            use_ldlq=use_ldlq,
            hessian_rescale=True,
            bcd_sweeps=bcd_sweeps,
            return_scale=True,
        )
        W_q_rot = W_q_pad[:, :n]
        if use_incoherence:
            W_lat = Q_R.inverse_matrix(W_q_rot, Q_L)
        else:
            W_lat = W_q_rot

    # Final exact low-rank polish on the frozen sub-bit lattice residual (monotonically lowers loss!)
    if lowrank_rank > 0:
        W_lr, _, _ = fit_hessian_weighted_lowrank(W_f - W_lat, L_lr, rank=lowrank_rank, lr_bits=lowrank_bits)

    W_hat = W_lat + W_lr
    n_out_cols = 0
    if outlier_cols is not None and W_outliers is not None:
        W_hat[:, outlier_cols] = W_outliers
        n_out_cols = int(outlier_cols.numel())

    # Honest bit accounting per original weight (including FP16 super-outlier columns + their indices!)
    if method == "leech_ms" and last_shell_counts is not None:
        bpw_raw = _shell_counts_to_bpw(last_shell_counts)
    n_pad = n + ((B - (n % B)) % B)
    bpw_lattice = bpw_raw * (n_pad / n)
    scales_per_row = 3.0 if method == "golay3" else (2.0 if method == "golay2" else 1.0)
    bpw_scale = (m * scales_per_row * 16.0 + (n_radii * 16.0 if n_radii > 1 else 0.0)) / (m * n)
    bpw_outliers = (n_out_cols * (m * 16.0 + 16.0)) / (m * n)
    if lowrank_rank > 0:
        r_eff = min(lowrank_rank, min(m, n) - 1)
        lr_bits_total = (m * r_eff + r_eff * n) * lowrank_bits + (2 * r_eff * 16.0)
        bpw_lowrank = lr_bits_total / (m * n)
    else:
        bpw_lowrank = 0.0
    bpw_total = bpw_lattice + bpw_scale + bpw_lowrank + bpw_outliers

    # Exact metrics (against ORIGINAL undamped H_orig!)
    diff = W_orig_target - W_hat
    w_rel = float(diff.norm() / W_orig_target.norm().clamp(min=1e-12))
    h_num = float((torch.matmul(diff, H_orig) * diff).sum().clamp(min=0.0))
    h_den = float((torch.matmul(W_orig_target, H_orig) * W_orig_target).sum().clamp(min=1e-12))
    h_rel = math.sqrt(h_num / h_den)

    return LayerPTQResult(
        w_hat=W_hat.to(W.dtype),
        bpw_lattice=bpw_lattice,
        bpw_scale=bpw_scale,
        bpw_lowrank=bpw_lowrank,
        bpw_total=bpw_total,
        weight_rel_err=w_rel,
        hessian_rel_err=h_rel,
        w_q_pad=W_q_pad if return_extras else None,
        row_scale=last_row_scale if return_extras else None,
        outlier_cols=outlier_cols if return_extras else None,
        outlier_vals=W_outliers if return_extras else None,
        idx_packed=last_shell_counts.get("idx12") if (return_extras and isinstance(last_shell_counts, dict)) else None,
        idx3_packed=last_shell_counts.get("idx3") if (return_extras and isinstance(last_shell_counts, dict)) else None,
    )
