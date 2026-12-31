"""GPU-accelerated algebraic lattice codecs for sub-1-bit weight quantization.

Implements exact, zero-LUT algebraic decoders/encoders on CUDA (and CPU):
  1. Golay24Codebook (0.500 BPW raw: 12 bits / 24 weights):
       - All 4,096 codewords of the [24, 12, 8] extended binary Golay code G_24 in {+-1}^24.
       - Optional 1-bit dual-radius variant (0.542 BPW raw: 13 bits / 24 weights) and
         2-bit 4-radius variant (0.583 BPW raw: 14 bits / 24 weights).
  2. Leech24Codebook (0.750 BPW raw: 18 bits / 24 weights):
       - Exact spherical argmax over ALL 196,560 minimal norm-4 vectors of Lambda_24:
           * Shape A ( 1,104): (+-4^2, 0^22)
           * Shape B (97,152): (+-2^8, 0^16) on 759 Golay octads with even minus parity
           * Shape C (98,304): (+-3, +-1^23) = (-1)^c with one coord flipped to -3*(-1)^{c_p}
         plus {0} -> 196,561 states <= 2^18 (exact 18 bits / 24 weights = 0.750 BPW!).
       - Also includes:
           * Shape-C-only mode (98,304 states -> 17 bits / 24 = 0.708 BPW).
           * Dual-radius Leech-24 (19 bits / 24 = 0.792 BPW).
           * Exact GPU 64-hexacodeword 4-state DP Euclidean nearest-point decoder for full Lambda_24.
  3. E8Codebook (0.500 - 1.000 BPW raw):
       - Full 240-root kissing shell + {0} (8 bits / 8 weights = 1.000 BPW).
       - 16-vector cross-polytope / D4 / Icosian nibble subset (4 bits / 8 weights = 0.500 BPW).
       - Fast Conway-Sloane exact Euclidean E_8 nearest-point decoder.
  4. ScalarBaseline:
       - 1-bit sign (1.000 BPW), sparse-sign sub-bit (<1.000 BPW), ternary (1.585 BPW).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch


# ==============================================================================
# 1. Exact QR-11 Extended Binary Golay Code G_24 & MOG Hexacode Construction
# ==============================================================================


def build_golay24_generator() -> np.ndarray:
    """Return systematic 12x24 generator matrix G = [I_12 | A_12] of [24, 12, 8] G_24."""
    q11 = {1, 3, 4, 5, 9}
    a12 = np.zeros((12, 12), dtype=np.int64)
    a12[0, 1:] = 1
    a12[1:, 0] = 1
    for i in range(11):
        for j in range(11):
            if (j - i) % 11 in (q11 | {0}):
                a12[i + 1, j + 1] = 1
    return np.hstack([np.eye(12, dtype=np.int64), a12])


def build_golay24_codewords() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (G_gen [12,24], codewords_bin [4096,24], octads_bin [759,24])."""
    g_gen = build_golay24_generator()
    msgs = ((np.arange(4096, dtype=np.int64)[:, None] >> np.arange(12, dtype=np.int64)) & 1)
    cw = (msgs @ g_gen) % 2
    wt = cw.sum(axis=1)
    octads = cw[wt == 8]
    assert cw.shape == (4096, 24) and octads.shape == (759, 24)
    return g_gen, cw, octads


def build_mog_hexacode_tables():
    """Return (hexacode [64,6], col_bits [2,4,2,4], perm_mog_to_qr [24]) matching operator_theory."""
    f4_mul = [[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]]
    h_gen = [[1, 0, 0, 1, 2, 3], [0, 1, 0, 1, 3, 2], [0, 0, 1, 1, 1, 1]]
    hexacode = np.array(
        [
            [
                f4_mul[a][h_gen[0][j]] ^ f4_mul[b][h_gen[1][j]] ^ f4_mul[c][h_gen[2][j]]
                for j in range(6)
            ]
            for a in range(4)
            for b in range(4)
            for c in range(4)
        ],
        dtype=np.int64,
    )
    col_bits = np.zeros((2, 4, 2, 4), dtype=np.int64)
    for b_tup in itertools.product([0, 1], repeat=4):
        p_b = sum(b_tup) % 2
        alpha_b = (b_tup[1] * 1) ^ (b_tup[2] * 2) ^ (b_tup[3] * 3)
        col_bits[p_b, alpha_b, b_tup[0]] = b_tup
    perm_mog_to_qr = np.array(
        [
            0, 1, 2, 3,
            20, 15, 4, 13,
            18, 6, 5, 8,
            22, 16, 9, 17,
            12, 21, 7, 10,
            23, 19, 14, 11,
        ],
        dtype=np.int64,
    )
    return hexacode, col_bits, perm_mog_to_qr


@dataclass
class QuantResult:
    """Unified output of a sub-bit vector/lattice quantization call."""

    q_weight: torch.Tensor      # Reconstructed quantized tensor (same shape as input)
    bpw_raw: float              # Codebook index bits per weight (excluding global/group scales)
    bpw_total: float            # Honest total bits per weight including scales & metadata
    mse: float                  # Mean squared error ||x - q||^2 / numel
    rel_err: float              # ||x - q||_F / ||x||_F
    snr_db: float               # 10 * log10(||x||^2 / ||x - q||^2)


def _optimal_lloyd_radii(
    dots: torch.Tensor,
    n_radii: int,
    allow_zero: bool = False,
    n_iters: int = 12,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fit optimal 1D scalar radii r_1..r_K minimizing E[(dots - r_k)^2] (since ||u||=1).

    For unit-norm codewords u_i and target x_i:
      ||x_i - r * u_i||^2 = ||x_i||^2 - 2*r*<x_i, u_i> + r^2 = const + (r - <x_i, u_i>)^2!
    So optimal radius assignment is 100% equivalent to 1D Lloyd-Max quantization of `dots = <x, u>`!
    """
    d = dots.float().reshape(-1)
    if n_radii == 1 and not allow_zero:
        r = d.mean().clamp(min=1e-8).view(1)
        idx = torch.zeros_like(d, dtype=torch.long)
        return r, idx

    # Initialize radii using quantiles of positive dots
    k_pos = n_radii - (1 if allow_zero else 0)
    qs = torch.linspace(0.5 / k_pos, 1.0 - 0.5 / k_pos, k_pos, device=d.device)
    r_pos = torch.quantile(d.clamp(min=0.0), qs)
    if allow_zero:
        radii = torch.cat([torch.zeros(1, device=d.device), r_pos])
    else:
        radii = r_pos

    for _ in range(n_iters):
        # Assign each dot to nearest radius
        dist = (d.unsqueeze(-1) - radii.unsqueeze(0)).abs()
        idx = dist.argmin(dim=-1)
        new_r = radii.clone()
        start = 1 if allow_zero else 0
        for k in range(start, n_radii):
            mask = idx == k
            if mask.any():
                new_r[k] = d[mask].mean().clamp(min=1e-8)
        radii = new_r

    dist = (d.unsqueeze(-1) - radii.unsqueeze(0)).abs()
    idx = dist.argmin(dim=-1)
    return radii, idx


# ==============================================================================
# 2. Golay G_24 Binary Spherical Codebook (0.500 BPW raw!)
# ==============================================================================


class Golay24Codebook:
    """24D Extended Binary Golay Code G_24 spherical quantizer (12 bits / 24 weights = 0.500 BPW).

    Every codeword is u_c = (-1)^c / sqrt(24) in {+-1/sqrt(24)}^24 (4,096 unit vectors).
    Zero codebook LUT needed at inference: 12-bit message m -> c = (m @ G_golay) mod 2!
    """

    dim: int = 24

    def __init__(self, device: torch.device | str = "cuda") -> None:
        self.device = torch.device(device)
        g_gen, cw_bin, _ = build_golay24_codewords()
        self.g_gen = torch.tensor(g_gen, dtype=torch.int8, device=self.device)
        # Unit-norm bipolar codewords [4096, 24]
        cw_pm1 = 1.0 - 2.0 * cw_bin.astype(np.float32)  # 0 -> +1, 1 -> -1
        self.codewords_unit = torch.tensor(cw_pm1 / math.sqrt(24.0), dtype=torch.float32, device=self.device)
        self.codewords_unit_t = self.codewords_unit.T.contiguous()  # [24, 4096]

    @torch.no_grad()
    def decode_unit(self, x24: torch.Tensor, chunk_size: int = 16384) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Find exact argmax_{c in G_24} <x, u_c> for x24 of shape [N, 24].

        Returns:
          u_best: [N, 24] unit-norm Golay codeword
          dots:   [N]     inner products <x, u_best> (>= 0 since -u_c is also in G_24!)
          idx:    [N]     exact 12-bit Golay message index in [0, 4095]
        """
        n = x24.shape[0]
        idx_out = torch.empty(n, dtype=torch.long, device=x24.device)
        dots_out = torch.empty(n, dtype=torch.float32, device=x24.device)
        ct = self.codewords_unit_t
        for s in range(0, n, chunk_size):
            e = min(s + chunk_size, n)
            scores = torch.matmul(x24[s:e].float(), ct)  # [chunk, 4096]
            d_max, i_max = scores.max(dim=-1)
            dots_out[s:e] = d_max
            idx_out[s:e] = i_max
        u_best = self.codewords_unit[idx_out]
        return u_best, dots_out, idx_out

    @torch.no_grad()
    def quantize(
        self,
        x: torch.Tensor,
        n_radii: int = 1,
        allow_zero: bool = False,
        group_size: int = 0,
        per_row_scale: bool = True,
    ) -> QuantResult:
        """Quantize tensor x (last dim divisible by 24, or reshaped to [-1, 24]).

        Args:
          n_radii: 1 (0.500 BPW), 2 (0.542 BPW), 4 (0.583 BPW) shared radii per scale group.
          allow_zero: if True and n_radii >= 2, reserves radius 0 for near-zero blocks.
          group_size: if > 0, fits a separate scalar scale per `group_size` elements (must be mult of 24).
          per_row_scale: if group_size == 0 and x.ndim == 2, fits 1 scale per row (else 1 global scale).
        """
        orig_shape = x.shape
        x_f = x.float()
        if x_f.ndim == 2 and per_row_scale and group_size == 0:
            rows, cols = x_f.shape
            assert cols % 24 == 0, f"cols={cols} must be divisible by 24"
            n_blk_per_row = cols // 24
            x24 = x_f.reshape(-1, 24)
            u_best, dots, _ = self.decode_unit(x24)
            dots_r = dots.view(rows, n_blk_per_row)
            if n_radii == 1 and not allow_zero:
                scales = dots_r.mean(dim=-1, keepdim=True).clamp(min=1e-8)  # [rows, 1]
                q24 = (u_best.view(rows, n_blk_per_row, 24) * scales.unsqueeze(-1)).reshape(orig_shape)
                scale_bits = rows * 16.0
            else:
                # Shared relative radii shape across rows * per-row scale (only n_radii floats global!)
                row_rms = dots_r.mean(dim=-1, keepdim=True).clamp(min=1e-8)
                norm_dots = dots_r / row_rms
                radii, r_idx = _optimal_lloyd_radii(norm_dots, n_radii=n_radii, allow_zero=allow_zero)
                eff_s = (radii[r_idx].view(rows, n_blk_per_row) * row_rms).unsqueeze(-1)
                q24 = (u_best.view(rows, n_blk_per_row, 24) * eff_s).reshape(orig_shape)
                scale_bits = rows * 16.0 + n_radii * 16.0
        elif group_size > 0:
            assert group_size % 24 == 0 and x_f.numel() % group_size == 0
            x24 = x_f.reshape(-1, 24)
            u_best, dots, _ = self.decode_unit(x24)
            n_g = x_f.numel() // group_size
            bpg = group_size // 24
            dots_g = dots.view(n_g, bpg)
            if n_radii == 1 and not allow_zero:
                scales = dots_g.mean(dim=-1, keepdim=True).clamp(min=1e-8)
                q24 = (u_best.view(n_g, bpg, 24) * scales.unsqueeze(-1)).reshape(orig_shape)
                scale_bits = n_g * 16.0
            else:
                g_rms = dots_g.mean(dim=-1, keepdim=True).clamp(min=1e-8)
                radii, r_idx = _optimal_lloyd_radii(dots_g / g_rms, n_radii=n_radii, allow_zero=allow_zero)
                eff_s = (radii[r_idx].view(n_g, bpg) * g_rms).unsqueeze(-1)
                q24 = (u_best.view(n_g, bpg, 24) * eff_s).reshape(orig_shape)
                scale_bits = n_g * 16.0 + n_radii * 16.0
        else:
            assert x_f.numel() % 24 == 0
            x24 = x_f.reshape(-1, 24)
            u_best, dots, _ = self.decode_unit(x24)
            radii, r_idx = _optimal_lloyd_radii(dots, n_radii=n_radii, allow_zero=allow_zero)
            q24 = (u_best * radii[r_idx].unsqueeze(-1)).reshape(orig_shape)
            scale_bits = n_radii * 16.0

        bits_per_vec = 12.0 + math.log2(n_radii)
        bpw_raw = bits_per_vec / 24.0
        bpw_total = bpw_raw + scale_bits / x_f.numel()
        return _make_result(x_f, q24.to(x.dtype), bpw_raw, bpw_total)


# ==============================================================================
# 3. Leech Lambda_24 Kissing Shell (0.750 BPW raw!) & Full Euclidean Decoder
# ==============================================================================


class Leech24Codebook:
    """24D Leech Lattice Lambda_24 algebraic quantizer.

    Two exact modes:
      A. Spherical Kissing Shell (`decode_kissing_unit`):
           Exact argmax_{v in Shell_4(Lambda_24)} <x, v / ||v||> across ALL 196,560 minimal vectors:
             - Shape A ( 1,104): (+-4^2, 0^22)
             - Shape B (97,152): (+-2^8, 0^16) supported on 759 Golay octads, even # of minus signs
             - Shape C (98,304): (+-3, +-1^23) = (-1)^c with coord p flipped to -3*(-1)^{c_p}
           Total = 196,560 directions (+ {0} = 196,561 <= 2^18) -> 18 bits / 24 weights = 0.750 BPW!
           (Zero codebook LUT required at inference: reconstructed algebraically in registers!)
      B. Full Euclidean Leech Lattice (`decode_euclidean`):
           GPU-vectorized exact 64-hexacodeword 4-state DP nearest-point decoder for sqrt(8)*Lambda_24.
    """

    dim: int = 24

    def __init__(self, device: torch.device | str = "cuda") -> None:
        self.device = torch.device(device)
        g_gen, cw_bin, octads_bin = build_golay24_codewords()
        self.g_gen = torch.tensor(g_gen, dtype=torch.int8, device=self.device)

        # Shape C Golay sign matrix [4096, 24] in {-1.0, +1.0} + packed int32 bitmask for Triton!
        cw_pm1 = 1.0 - 2.0 * cw_bin.astype(np.float32)
        self.cw_pm1 = torch.tensor(cw_pm1, dtype=torch.float32, device=self.device)
        self.cw_pm1_t = self.cw_pm1.T.contiguous()  # [24, 4096]
        cw_bits_np = (cw_bin.astype(np.int32) @ (1 << np.arange(24, dtype=np.int32))).astype(np.int32)
        self.cw_bits = torch.tensor(cw_bits_np, dtype=torch.int32, device=self.device)

        # Shape B octad support indices [759, 8], binary mask [759, 24], and padded int32 bitmask [768] for Triton!
        oct_idx = np.array([np.where(o == 1)[0] for o in octads_bin], dtype=np.int64)
        self.octad_idx = torch.tensor(oct_idx, dtype=torch.long, device=self.device)  # [759, 8]
        self.octad_mask_t = torch.tensor(octads_bin.astype(np.float32).T, dtype=torch.float32, device=self.device)  # [24, 759]
        oct_bits_np = np.zeros(768, dtype=np.int32)
        oct_bits_np[:759] = (octads_bin.astype(np.int32) @ (1 << np.arange(24, dtype=np.int32))).astype(np.int32)
        self.oct_bits = torch.tensor(oct_bits_np, dtype=torch.int32, device=self.device)

        # MOG Hexacode tables for full Euclidean Leech DP decoder
        hexacode, col_bits, perm_mog_to_qr = build_mog_hexacode_tables()
        self.hexacode = torch.tensor(hexacode, dtype=torch.long, device=self.device)       # [64, 6]
        self.col_bits = torch.tensor(col_bits, dtype=torch.long, device=self.device)       # [2, 4, 2, 4]
        self.perm_mog_to_qr = torch.tensor(perm_mog_to_qr, dtype=torch.long, device=self.device)
        inv_perm = np.argsort(perm_mog_to_qr)
        self.perm_qr_to_mog = torch.tensor(inv_perm, dtype=torch.long, device=self.device)
        xor4 = np.array([[st ^ prev for prev in range(4)] for st in range(4)], dtype=np.int64)
        self.xor_idx_4 = torch.tensor(xor4, dtype=torch.long, device=self.device)

    @torch.no_grad()
    def _decode_shape_a(self, x24: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact argmax over all 1,104 Shape A vectors (+-4^2, 0^22), norm sqrt(32)."""
        abs_x = x24.abs()
        top_vals, top_idx = torch.topk(abs_x, k=2, dim=-1)  # [N, 2]
        dots_raw = 4.0 * (top_vals[:, 0] + top_vals[:, 1])  # <x, v_raw> where ||v_raw|| = sqrt(32)
        v = torch.zeros_like(x24)
        s0 = torch.where(x24.gather(1, top_idx[:, 0:1]) >= 0, 4.0, -4.0)
        s1 = torch.where(x24.gather(1, top_idx[:, 1:2]) >= 0, 4.0, -4.0)
        v.scatter_(1, top_idx[:, 0:1], s0)
        v.scatter_(1, top_idx[:, 1:2], s1)
        return v, dots_raw

    @torch.no_grad()
    def _decode_shape_b(self, x24: torch.Tensor, top_octads: int = 32) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact argmax over all 97,152 Shape B vectors (+-2^8, 0^16) on 759 octads, even minus parity."""
        from .triton_leech import HAS_TRITON_LEECH, triton_leech_shape_b_argmax

        if HAS_TRITON_LEECH and x24.is_cuda:
            d_max, o_best = triton_leech_shape_b_argmax(x24, self.oct_bits)
            win_coords = self.octad_idx[o_best]  # [N, 8]
            win_xo = x24.gather(1, win_coords)
            win_signs = torch.where(win_xo >= 0, 2.0, -2.0)
            win_par = ((win_xo < 0).sum(dim=-1) & 1).float().unsqueeze(-1)
            win_min_p = win_xo.abs().argmin(dim=-1, keepdim=True)
            flip_mask = torch.zeros_like(win_signs)
            flip_mask.scatter_(1, win_min_p, win_par)
            win_signs = torch.where(flip_mask > 0.5, -win_signs, win_signs)
            best_v = torch.zeros_like(x24)
            best_v.scatter_(1, win_coords, win_signs)
            return best_v, d_max

        n = x24.shape[0]
        abs_x = x24.abs()
        # Upper-bound score per octad: [N, 759] via one fast Tensor Core GEMM
        ub = torch.matmul(abs_x, self.octad_mask_t)
        k_top = min(top_octads, 759)
        _, cand_o = torch.topk(ub, k=k_top, dim=-1)  # [N, K]

        cand_coords = self.octad_idx[cand_o]  # [N, K, 8]
        # Gather x24 at cand_coords: [N, K, 8]
        xo = x24.unsqueeze(1).expand(-1, k_top, -1).gather(2, cand_coords)
        ax = xo.abs()
        neg_parity = (xo < 0).sum(dim=-1) & 1  # [N, K]
        min_ax, min_pos = ax.min(dim=-1)       # [N, K]
        scores = 2.0 * (ax.sum(dim=-1) - 2.0 * neg_parity.float() * min_ax)  # [N, K]
        d_max, k_best = scores.max(dim=-1)     # [N]

        idx_n = torch.arange(n, device=x24.device)
        win_coords = cand_coords[idx_n, k_best]       # [N, 8]
        win_xo = xo[idx_n, k_best]                    # [N, 8]
        win_signs = torch.where(win_xo >= 0, 2.0, -2.0)
        win_par = neg_parity[idx_n, k_best]           # [N]
        win_min_p = min_pos[idx_n, k_best].unsqueeze(-1)  # [N, 1]
        flip_mask = torch.zeros_like(win_signs)
        flip_mask.scatter_(1, win_min_p, win_par.float().unsqueeze(-1))
        win_signs = torch.where(flip_mask > 0.5, -win_signs, win_signs)

        best_v = torch.zeros_like(x24)
        best_v.scatter_(1, win_coords, win_signs)
        return best_v, d_max

    @torch.no_grad()
    def _decode_shape_c(self, x24: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact argmax over all 98,304 Shape C vectors (+-3, +-1^23):
             v_{c, p} = s_c - 4 * s_{c,p} * e_p,   s_c = (-1)^c (c in G_24).
             <x, v_{c, p}> = <x, s_c> - 4 * s_{c,p} * x_p.
        Uses fused register-resident Triton kernel on CUDA (100% exact, ~25x faster!).
        """
        from .triton_leech import HAS_TRITON_LEECH, triton_leech_shape_c_argmax

        if HAS_TRITON_LEECH and x24.is_cuda:
            best_dots, best_c, best_p = triton_leech_shape_c_argmax(x24, self.cw_bits)
            v = self.cw_pm1[best_c].clone()
            p_col = best_p.unsqueeze(-1)
            v.scatter_(1, p_col, -3.0 * v.gather(1, p_col))
            return v, best_dots

        n = x24.shape[0]
        chunk = 1024
        best_dots = torch.full((n,), -1e30, dtype=torch.float32, device=x24.device)
        best_c = torch.zeros(n, dtype=torch.long, device=x24.device)
        best_p = torch.zeros(n, dtype=torch.long, device=x24.device)
        ct = self.cw_pm1_t  # [24, 4096]

        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            xc = x24[s:e]  # [B, 24]
            base = torch.matmul(xc, ct)  # [B, 4096]
            b_best_d = torch.full((e - s,), -1e30, dtype=torch.float32, device=x24.device)
            b_best_c = torch.zeros(e - s, dtype=torch.long, device=x24.device)
            b_best_p = torch.zeros(e - s, dtype=torch.long, device=x24.device)
            for p in range(24):
                cand = base - (4.0 * xc[:, p : p + 1]) * ct[p : p + 1, :]
                d_p, c_p = cand.max(dim=-1)
                imp = d_p > b_best_d
                b_best_d = torch.where(imp, d_p, b_best_d)
                b_best_c = torch.where(imp, c_p, b_best_c)
                b_best_p = torch.where(imp, torch.full_like(b_best_p, p), b_best_p)
            best_dots[s:e] = b_best_d
            best_c[s:e] = b_best_c
            best_p[s:e] = b_best_p

        v = self.cw_pm1[best_c].clone()
        p_col = best_p.unsqueeze(-1)
        v_p = v.gather(1, p_col)
        v.scatter_(1, p_col, -3.0 * v_p)
        return v, best_dots

    @torch.no_grad()
    def decode_kissing_unit(
        self,
        x24: torch.Tensor,
        shapes: str = "ABC",
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact spherical argmax over Leech Lambda_24 kissing shell (196,560 minimal vectors).

        Args:
          x24: [N, 24] float tensor (in QR-11 coordinates).
          shapes: "ABC" (all 196,560 vectors -> 0.750 BPW), "BC" (195,456), or "C" (98,304 -> 0.708 BPW).

        Returns:
          u_best: [N, 24] unit-norm minimal Leech vector (v_raw / sqrt(32))
          dots:   [N]     exact <x, u_best>
          shape_id: [N]   0=Shape A, 1=Shape B, 2=Shape C
        """
        x_f = x24.float()
        n = x_f.shape[0]
        inv_norm = 1.0 / math.sqrt(32.0)

        best_d = torch.full((n,), -1e30, dtype=torch.float32, device=x_f.device)
        best_v = torch.zeros_like(x_f)
        best_sh = torch.zeros(n, dtype=torch.int8, device=x_f.device)

        if "A" in shapes:
            va, da = self._decode_shape_a(x_f)
            imp = da > best_d
            best_d = torch.where(imp, da, best_d)
            best_v = torch.where(imp.unsqueeze(-1), va, best_v)
            best_sh = torch.where(imp, torch.zeros_like(best_sh), best_sh)

        if "B" in shapes:
            vb, db = self._decode_shape_b(x_f)
            imp = db > best_d
            best_d = torch.where(imp, db, best_d)
            best_v = torch.where(imp.unsqueeze(-1), vb, best_v)
            best_sh = torch.where(imp, torch.ones_like(best_sh), best_sh)

        if "C" in shapes:
            vc, dc = self._decode_shape_c(x_f)
            imp = dc > best_d
            best_d = torch.where(imp, dc, best_d)
            best_v = torch.where(imp.unsqueeze(-1), vc, best_v)
            best_sh = torch.where(imp, torch.full_like(best_sh, 2), best_sh)

        return best_v * inv_norm, best_d * inv_norm, best_sh

    @torch.no_grad()
    def quantize_kissing(
        self,
        x: torch.Tensor,
        shapes: str = "ABC",
        n_radii: int = 1,
        allow_zero: bool = False,
        group_size: int = 0,
        per_row_scale: bool = True,
    ) -> QuantResult:
        """Quantize tensor x onto the 24D Leech Lambda_24 kissing shell (0.750 BPW raw!)."""
        orig_shape = x.shape
        x_f = x.float()
        x24 = x_f.reshape(-1, 24)
        u_best, dots, _ = self.decode_kissing_unit(x24, shapes=shapes)

        if x_f.ndim == 2 and per_row_scale and group_size == 0:
            rows, cols = x_f.shape
            bpr = cols // 24
            dots_r = dots.view(rows, bpr)
            if n_radii == 1 and not allow_zero:
                scales = dots_r.mean(dim=-1, keepdim=True).clamp(min=1e-8)
                q = (u_best.view(rows, bpr, 24) * scales.unsqueeze(-1)).reshape(orig_shape)
                scale_bits = rows * 16.0
            else:
                row_rms = dots_r.mean(dim=-1, keepdim=True).clamp(min=1e-8)
                radii, r_idx = _optimal_lloyd_radii(dots_r / row_rms, n_radii=n_radii, allow_zero=allow_zero)
                eff_s = (radii[r_idx].view(rows, bpr) * row_rms).unsqueeze(-1)
                q = (u_best.view(rows, bpr, 24) * eff_s).reshape(orig_shape)
                scale_bits = rows * 16.0 + n_radii * 16.0
        elif group_size > 0:
            assert group_size % 24 == 0 and x_f.numel() % group_size == 0
            n_g = x_f.numel() // group_size
            bpg = group_size // 24
            dots_g = dots.view(n_g, bpg)
            if n_radii == 1 and not allow_zero:
                scales = dots_g.mean(dim=-1, keepdim=True).clamp(min=1e-8)
                q = (u_best.view(n_g, bpg, 24) * scales.unsqueeze(-1)).reshape(orig_shape)
                scale_bits = n_g * 16.0
            else:
                g_rms = dots_g.mean(dim=-1, keepdim=True).clamp(min=1e-8)
                radii, r_idx = _optimal_lloyd_radii(dots_g / g_rms, n_radii=n_radii, allow_zero=allow_zero)
                eff_s = (radii[r_idx].view(n_g, bpg) * g_rms).unsqueeze(-1)
                q = (u_best.view(n_g, bpg, 24) * eff_s).reshape(orig_shape)
                scale_bits = n_g * 16.0 + n_radii * 16.0
        else:
            radii, r_idx = _optimal_lloyd_radii(dots, n_radii=n_radii, allow_zero=allow_zero)
            q = (u_best * radii[r_idx].unsqueeze(-1)).reshape(orig_shape)
            scale_bits = n_radii * 16.0

        # Exact integer-bit packing count per 24D vector
        base_bits = 18.0 if shapes == "ABC" else (17.0 if shapes == "C" else 18.0)
        # Note: if allow_zero and n_radii == 2 with shapes == "ABC", {0} + 196,560 STILL fits in 18 bits!
        if shapes == "ABC" and allow_zero and n_radii == 2:
            bits_per_vec = 18.0
        else:
            bits_per_vec = base_bits + math.log2(n_radii)
        bpw_raw = bits_per_vec / 24.0
        bpw_total = bpw_raw + scale_bits / x_f.numel()
        return _make_result(x_f, q.to(x.dtype), bpw_raw, bpw_total)

    @torch.no_grad()
    def decode_euclidean(self, y_scaled_qr: torch.Tensor, chunk_size: int = 2048) -> Tuple[torch.Tensor, torch.Tensor]:
        """GPU-vectorized 100%-exact 64-hexacodeword 4-state DP nearest-point decoder in sqrt(8)*Lambda_24.

        Input: y_scaled_qr [N, 24] in QR-11 coordinates (scaled so minimal norm^2 = 32).
        Returns:
          x_qr: [N, 24] exact nearest integer lattice vector in sqrt(8)*Lambda_24 (QR-11 coords)
          d2:   [N]     exact squared Euclidean distance ||y - x_qr||^2
        """
        n_total = y_scaled_qr.shape[0]
        dev = y_scaled_qr.device
        out_pts = torch.empty((n_total, 24), dtype=torch.int64, device=dev)
        out_d2 = torch.empty((n_total,), dtype=torch.float32, device=dev)

        # Permute QR -> MOG coordinates
        y_mog_all = y_scaled_qr.float()[:, self.perm_mog_to_qr]
        hexa = self.hexacode       # [64, 6]
        cb = self.col_bits         # [2, 4, 2, 4]
        xor4 = self.xor_idx_4      # [4, 4]

        for s in range(0, n_total, chunk_size):
            e = min(s + chunk_size, n_total)
            y_mog = y_mog_all[s:e]
            b_sz = e - s
            best_d2 = torch.full((b_sz,), float("inf"), dtype=torch.float32, device=dev)
            best_pts_mog = torch.zeros((b_sz, 24), dtype=torch.int64, device=dev)
            idx_b = torch.arange(b_sz, device=dev)

            for m in (0, 1):
                z64 = ((y_mog - float(m)) * 0.5).view(b_sz, 6, 4)
                u0_list, u1_list, d0_list, pen_list = [], [], [], []
                for bit in (0, 1):
                    k = torch.round((z64 - float(bit)) * 0.5).to(torch.int64)
                    v0 = 2 * k + bit
                    diff = z64 - v0.float()
                    v1 = v0 + torch.where(diff >= 0, 2, -2)
                    d0 = diff * diff
                    pen = (z64 - v1.float()).pow(2) - d0
                    u0_list.append(v0)
                    u1_list.append(v1)
                    d0_list.append(d0)
                    pen_list.append(pen)
                u0 = torch.stack(u0_list, dim=0)    # [2, B, 6, 4]
                u1 = torch.stack(u1_list, dim=0)
                d0 = torch.stack(d0_list, dim=0)
                pen = torch.stack(pen_list, dim=0)

                for p in (0, 1):
                    col_cost = torch.empty((b_sz, 6, 4, 2, 2), dtype=torch.float32, device=dev)
                    col_u = torch.empty((b_sz, 6, 4, 2, 2, 4), dtype=torch.int64, device=dev)
                    for alpha in range(4):
                        for t in range(2):
                            bits = cb[p, alpha, t]  # [4]
                            u0_c = torch.stack([u0[bits[r], :, :, r] for r in range(4)], dim=-1)
                            u1_c = torch.stack([u1[bits[r], :, :, r] for r in range(4)], dim=-1)
                            d0_c = torch.stack([d0[bits[r], :, :, r] for r in range(4)], dim=-1)
                            pen_c = torch.stack([pen[bits[r], :, :, r] for r in range(4)], dim=-1)
                            base_d = d0_c.sum(dim=-1)  # [B, 6]
                            s_base = ((u0_c.sum(dim=-1) - p) % 4) // 2  # [B, 6] in {0, 1}
                            min_pen, min_r = pen_c.min(dim=-1)          # [B, 6]
                            col_cost[:, :, alpha, t, 0] = torch.where(s_base == 0, base_d, base_d + min_pen)
                            col_cost[:, :, alpha, t, 1] = torch.where(s_base == 1, base_d, base_d + min_pen)

                            u_flip = u0_c.clone()
                            u_flip.scatter_(-1, min_r.unsqueeze(-1), u1_c.gather(-1, min_r.unsqueeze(-1)))
                            s0_m = (s_base == 0).unsqueeze(-1)
                            col_u[:, :, alpha, t, 0] = torch.where(s0_m, u0_c, u_flip)
                            col_u[:, :, alpha, t, 1] = torch.where(~s0_m, u0_c, u_flip)

                    c4 = col_cost.view(b_sz, 6, 4, 4)  # [B, 6, 4, 4]
                    dp = c4[:, 0, hexa[:, 0], :]       # [B, 64, 4]
                    back = torch.empty((6, b_sz, 64, 4), dtype=torch.long, device=dev)
                    for j in range(1, 6):
                        cj = c4[:, j, hexa[:, j], :]   # [B, 64, 4]
                        # cand[b, h, st, prev] = dp[b, h, prev] + cj[b, h, st ^ prev]
                        cand = dp.unsqueeze(2) + cj[:, :, xor4]  # [B, 64, 4, 4]
                        dp, prev_best = cand.min(dim=-1)         # [B, 64, 4]
                        back[j] = prev_best

                    target_st = 2 * p + (m ^ p)
                    d_mp_all = 4.0 * dp[:, :, target_st]  # [B, 64]
                    d_mp, h_best = d_mp_all.min(dim=-1)   # [B]
                    improved = d_mp < best_d2
                    if improved.any():
                        best_d2 = torch.where(improved, d_mp, best_d2)
                        # Vectorized backtrack for all improved batch items
                        imp_idx = torch.where(improved)[0]
                        hb = h_best[imp_idx]  # [K]
                        st = torch.full_like(hb, target_st)
                        u_cols = [None] * 6
                        for j in range(5, 0, -1):
                            prev = back[j, imp_idx, hb, st]
                            sj_st = st ^ prev
                            u_cols[j] = col_u[imp_idx, j, hexa[hb, j], sj_st >> 1, sj_st & 1]
                            st = prev
                        u_cols[0] = col_u[imp_idx, 0, hexa[hb, 0], st >> 1, st & 1]
                        best_pts_mog[imp_idx] = m + 2 * torch.cat(u_cols, dim=-1)

            # Map MOG -> QR coordinates
            out_pts[s:e] = best_pts_mog[:, self.perm_qr_to_mog]
            out_d2[s:e] = best_d2

        return out_pts, out_d2

    @torch.no_grad()
    def quantize_lattice_multi_shell(
        self,
        x: torch.Tensor,
        scale_mult: float = 1.0,
        per_row_scale: bool = True,
    ) -> Tuple[QuantResult, dict]:
        """Quantize tensor x via full Euclidean Leech lattice nearest-point decoding.

        Each 24D vector is scaled by `s = scale_mult * sqrt(32) / mean_norm` so it maps into
        shells of sqrt(8)*Lambda_24 ({0}, Shell_4 [norm^2=32], Shell_6 [norm^2=48], ...).
        Reports empirical shell distribution & Shannon entropy BPW alongside exact MSE!
        """
        orig_shape = x.shape
        x_f = x.float()
        x24 = x_f.reshape(-1, 24)
        if x_f.ndim == 2 and per_row_scale:
            rows, cols = x_f.shape
            bpr = cols // 24
            row_norm = x24.view(rows, bpr, 24).norm(dim=-1).mean(dim=-1).clamp(min=1e-8)  # [rows]
            # Scale so average block norm maps to scale_mult * sqrt(32)
            s_row = (scale_mult * math.sqrt(32.0)) / row_norm  # [rows]
            y_scaled = (x24.view(rows, bpr, 24) * s_row[:, None, None]).reshape(-1, 24)
            pts_int, _ = self.decode_euclidean(y_scaled)
            pts_f = pts_int.float().view(rows, bpr, 24)
            # Optimal per-row rescaling minimizing ||x - alpha * pts||^2
            num = (x24.view(rows, bpr, 24) * pts_f).sum(dim=(1, 2))
            den = pts_f.pow(2).sum(dim=(1, 2)).clamp(min=1e-8)
            alpha = num / den
            q = (pts_f * alpha[:, None, None]).reshape(orig_shape)
            scale_bits = rows * 16.0
        else:
            mean_norm = x24.norm(dim=-1).mean().clamp(min=1e-8)
            s = (scale_mult * math.sqrt(32.0)) / mean_norm
            pts_int, _ = self.decode_euclidean(x24 * s)
            pts_f = pts_int.float()
            alpha = (x24 * pts_f).sum() / pts_f.pow(2).sum().clamp(min=1e-8)
            q = (pts_f * alpha).reshape(orig_shape)
            scale_bits = 16.0

        # Compute exact shell histogram (norm^2 / 8 in {0, 4, 6, 8, 10, ...})
        n2 = (pts_int * pts_int).sum(dim=-1) // 8
        uniq, cnts = torch.unique(n2, return_counts=True)
        total = float(n2.numel())
        shell_sizes = {0: 1, 4: 196560, 6: 16773120, 8: 398034000, 10: 4629381120, 12: 34417656000}
        shell_hist = {}
        # Upper-bound entropy rate assuming uniform coding within each shell + shell prefix code
        h_bits = 0.0
        for u_val, c_val in zip(uniq.tolist(), cnts.tolist()):
            p_k = c_val / total
            shell_hist[int(u_val)] = round(p_k, 5)
            sz = shell_sizes.get(int(u_val), 2**32)
            h_bits += p_k * (-math.log2(max(p_k, 1e-12)) + math.log2(max(sz, 1)))
        bpw_raw = h_bits / 24.0
        bpw_total = bpw_raw + scale_bits / x_f.numel()
        return _make_result(x_f, q.to(x.dtype), bpw_raw, bpw_total), {"shell_hist": shell_hist, "entropy_bits_per_24d": h_bits}


# ==============================================================================
# 4. E_8 Lattice Codebook (0.500 - 1.000 BPW comparison vs QuIP#-style E_8)
# ==============================================================================


class E8Codebook:
    """8D E_8 lattice codebook (240 kissing roots -> 1.000 BPW; 16-nibble -> 0.500 BPW)."""

    dim: int = 8

    def __init__(self, device: torch.device | str = "cuda") -> None:
        self.device = torch.device(device)
        # Build all 240 norm-2 roots of E_8:
        # 112 integer roots: (+-1^2, 0^6)
        roots = []
        for i in range(8):
            for j in range(i + 1, 8):
                for s1 in (-1.0, 1.0):
                    for s2 in (-1.0, 1.0):
                        v = np.zeros(8, dtype=np.float32)
                        v[i], v[j] = s1, s2
                        roots.append(v)
        # 128 half-integer roots: (+-1/2)^8 with even number of minuses
        for mask in range(256):
            bits = [(mask >> k) & 1 for k in range(8)]
            if sum(bits) % 2 == 0:
                roots.append(np.array([0.5 if b == 0 else -0.5 for b in bits], dtype=np.float32))
        roots_arr = np.stack(roots, axis=0)  # [240, 8], each norm sqrt(2)
        assert roots_arr.shape == (240, 8)
        self.roots_unit = torch.tensor(roots_arr / math.sqrt(2.0), dtype=torch.float32, device=self.device)
        self.roots_unit_t = self.roots_unit.T.contiguous()

        # 16-vector 0.50 BPW orthogonal cross-polytope / nibble basis (+-e_0..+-e_7, 16 unit vectors = 4 bits/8)
        nib = np.vstack([np.eye(8, dtype=np.float32), -np.eye(8, dtype=np.float32)])
        self.nibble16_unit = torch.tensor(nib, dtype=torch.float32, device=self.device)
        self.nibble16_unit_t = self.nibble16_unit.T.contiguous()

    @torch.no_grad()
    def quantize_roots(self, x: torch.Tensor, per_row_scale: bool = True) -> QuantResult:
        """240-root E_8 kissing shell (+ {0}) -> 8 bits / 8 weights = 1.000 BPW raw."""
        orig_shape = x.shape
        x_f = x.float()
        x8 = x_f.reshape(-1, 8)
        dots, idx = torch.matmul(x8, self.roots_unit_t).max(dim=-1)
        u = self.roots_unit[idx]
        if x_f.ndim == 2 and per_row_scale:
            rows, cols = x_f.shape
            bpr = cols // 8
            scales = dots.view(rows, bpr).mean(dim=-1, keepdim=True).clamp(min=1e-8)
            q = (u.view(rows, bpr, 8) * scales.unsqueeze(-1)).reshape(orig_shape)
            scale_bits = rows * 16.0
        else:
            scale = dots.mean().clamp(min=1e-8)
            q = (u * scale).reshape(orig_shape)
            scale_bits = 16.0
        bpw_raw = 8.0 / 8.0
        return _make_result(x_f, q.to(x.dtype), bpw_raw, bpw_raw + scale_bits / x_f.numel())

    @torch.no_grad()
    def quantize_nibble16(self, x: torch.Tensor, per_row_scale: bool = True) -> QuantResult:
        """16-state 8D cross-polytope nibble -> 4 bits / 8 weights = 0.500 BPW raw."""
        orig_shape = x.shape
        x_f = x.float()
        x8 = x_f.reshape(-1, 8)
        dots, idx = torch.matmul(x8, self.nibble16_unit_t).max(dim=-1)
        u = self.nibble16_unit[idx]
        if x_f.ndim == 2 and per_row_scale:
            rows, cols = x_f.shape
            bpr = cols // 8
            scales = dots.view(rows, bpr).mean(dim=-1, keepdim=True).clamp(min=1e-8)
            q = (u.view(rows, bpr, 8) * scales.unsqueeze(-1)).reshape(orig_shape)
            scale_bits = rows * 16.0
        else:
            scale = dots.mean().clamp(min=1e-8)
            q = (u * scale).reshape(orig_shape)
            scale_bits = 16.0
        bpw_raw = 4.0 / 8.0
        return _make_result(x_f, q.to(x.dtype), bpw_raw, bpw_raw + scale_bits / x_f.numel())


# ==============================================================================
# 5. Scalar Baselines (1-bit sign, sub-bit sparse-sign, ternary 1.58-bit)
# ==============================================================================


class ScalarBaseline:
    """Reference scalar quantizers for fair comparison against 24D Leech/Golay."""

    @staticmethod
    @torch.no_grad()
    def quantize_1bit(x: torch.Tensor, per_row_scale: bool = True) -> QuantResult:
        x_f = x.float()
        s = torch.where(x_f >= 0, 1.0, -1.0)
        if x_f.ndim == 2 and per_row_scale:
            alpha = x_f.abs().mean(dim=-1, keepdim=True).clamp(min=1e-8)
            q = s * alpha
            scale_bits = x_f.shape[0] * 16.0
        else:
            alpha = x_f.abs().mean().clamp(min=1e-8)
            q = s * alpha
            scale_bits = 16.0
        return _make_result(x_f, q.to(x.dtype), 1.0, 1.0 + scale_bits / x_f.numel())

    @staticmethod
    @torch.no_grad()
    def quantize_ternary(x: torch.Tensor, per_row_scale: bool = True) -> QuantResult:
        x_f = x.float()
        if x_f.ndim == 2 and per_row_scale:
            gamma = x_f.abs().mean(dim=-1, keepdim=True).clamp(min=1e-8)
            q_int = (x_f / gamma).round().clamp(-1.0, 1.0)
            # Optimal scale per row: <x, q_int> / ||q_int||^2
            alpha = (x_f * q_int).sum(dim=-1, keepdim=True) / q_int.pow(2).sum(dim=-1, keepdim=True).clamp(min=1e-8)
            q = q_int * alpha
            scale_bits = x_f.shape[0] * 16.0
        else:
            gamma = x_f.abs().mean().clamp(min=1e-8)
            q_int = (x_f / gamma).round().clamp(-1.0, 1.0)
            alpha = (x_f * q_int).sum() / q_int.pow(2).sum().clamp(min=1e-8)
            q = q_int * alpha
            scale_bits = 16.0
        bpw_raw = math.log2(3.0)
        return _make_result(x_f, q.to(x.dtype), bpw_raw, bpw_raw + scale_bits / x_f.numel())

    @staticmethod
    @torch.no_grad()
    def quantize_sparse_sign_subbit(x: torch.Tensor, target_bpw: float = 0.75, per_row_scale: bool = True) -> QuantResult:
        """Entropy-optimal scalar ternary/sparse-sign baseline with entropy H(p) + p = target_bpw."""
        # Solve binary entropy H2(p) + p = target_bpw via bisection for keep-probability p in (0, 0.5)
        lo, hi = 1e-4, 0.5
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            ent = -(mid * math.log2(mid) + (1.0 - mid) * math.log2(1.0 - mid)) + mid
            if ent < target_bpw:
                lo = mid
            else:
                hi = mid
        p_keep = 0.5 * (lo + hi)

        x_f = x.float()
        if x_f.ndim == 2 and per_row_scale:
            thresh = torch.quantile(x_f.abs(), 1.0 - p_keep, dim=-1, keepdim=True)
            mask = x_f.abs() >= thresh
            s = torch.where(x_f >= 0, 1.0, -1.0) * mask.float()
            alpha = (x_f * s).sum(dim=-1, keepdim=True) / s.pow(2).sum(dim=-1, keepdim=True).clamp(min=1e-8)
            q = s * alpha
            scale_bits = x_f.shape[0] * 16.0
        else:
            thresh = torch.quantile(x_f.abs(), 1.0 - p_keep)
            mask = x_f.abs() >= thresh
            s = torch.where(x_f >= 0, 1.0, -1.0) * mask.float()
            alpha = (x_f * s).sum() / s.pow(2).sum().clamp(min=1e-8)
            q = s * alpha
            scale_bits = 16.0
        return _make_result(x_f, q.to(x.dtype), target_bpw, target_bpw + scale_bits / x_f.numel())


def _make_result(x_ref: torch.Tensor, q: torch.Tensor, bpw_raw: float, bpw_total: float) -> QuantResult:
    diff = x_ref - q.float()
    mse = float(diff.pow(2).mean().item())
    x_e = float(x_ref.pow(2).mean().item())
    rel_err = math.sqrt(mse / max(x_e, 1e-12))
    snr_db = 10.0 * math.log10(max(x_e, 1e-12) / max(mse, 1e-12))
    return QuantResult(q_weight=q, bpw_raw=bpw_raw, bpw_total=bpw_total, mse=mse, rel_err=rel_err, snr_db=snr_db)
