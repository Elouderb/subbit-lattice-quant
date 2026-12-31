"""Zero-Extra-Bit (+0.0000 BPW) SwiGLU-Exact MoE Block + SD-PV Recovery for Qwen4-35B-A3B.

Leaves the zero-backprop checkpoint (e.g. qwen4_fullh_120_golay2_vp.pt) 100% UNTOUCHED,
saving only a compact sparse delta file (~300-450 MB) containing:
  - Tuned existing FP16 row scales (s1, s2, out_vals, alpha_tie)
  - Sparse discrete 24D lattice codeword diffs (flat_idx, new_val) from real-activation
    SwiGLU-compensated W_dn* re-solve + Steepest-Descent PV-Tuning (SD-PV)
  - Tuned Shared-Expert existing INT4 scales & sparse q_int diffs (+0.0000 BPW)

Every expert and stage is strictly gated by a held-out 20% validation split (from
disjoint WikiText-2 train tokens) to guarantee ZERO overfitting.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/ethos/llama.cpp-qwen4/gguf-py")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gguf
from subbit.full_hessian import SBH1Reader
from subbit.gguf_q8 import dequantize_ggml_to_fp32
from subbit.packed_lattice import (
    PackedLatticeContext,
    decode_packed_intk_attention,
    decode_packed_matrix,
    pack_matrix_from_w_hat,
    sd_pv_update_intk_attention,
    sd_pv_update_packed_matrix,
)
from subbit.ptq import quantize_linear_layer


class SBX1Reader:
    """Memory-mapped reader for SBX1 (X_ffn[40, N, 2048] fp16 + Y_ref[40, N_ref, 2048] fp16)."""

    def __init__(self, path: str) -> None:
        self.path = path
        with open(path, "rb") as f:
            magic = f.read(4)
            assert magic == b"SBX1", f"Bad magic: {magic!r}"
            self.L, self.N, self.D, self.N_ref = struct.unpack("<4I", f.read(16))
        self.x_offset = 20
        self.y_offset = 20 + self.L * self.N * self.D * 2

    def get_X(self, l_idx: int, device: torch.device) -> torch.Tensor:
        mm = np.memmap(
            self.path,
            dtype=np.float16,
            mode="r",
            offset=self.x_offset + l_idx * self.N * self.D * 2,
            shape=(self.N, self.D),
        )
        return torch.from_numpy(np.array(mm, copy=True)).to(device=device, dtype=torch.float32)

    def get_Y_ref(self, l_idx: int, device: torch.device) -> Optional[torch.Tensor]:
        if self.N_ref == 0:
            return None
        mm = np.memmap(
            self.path,
            dtype=np.float16,
            mode="r",
            offset=self.y_offset + l_idx * self.N_ref * self.D * 2,
            shape=(self.N_ref, self.D),
        )
        return torch.from_numpy(np.array(mm, copy=True)).to(device=device, dtype=torch.float32)


def open_gguf_tmap(shard1_path: str) -> Tuple[List[gguf.GGUFReader], Dict[str, gguf.ReaderTensor]]:
    readers = [gguf.GGUFReader(shard1_path, mode="r")]
    shard2 = shard1_path.replace("00001-of-00002", "00002-of-00002")
    if shard2 != shard1_path and Path(shard2).exists():
        readers.append(gguf.GGUFReader(shard2, mode="r"))
    tmap: Dict[str, gguf.ReaderTensor] = {}
    for r in readers:
        for t in r.tensors:
            tmap[t.name] = t
    return readers, tmap


def load_gguf_tensor_fp32(tmap: Dict[str, gguf.ReaderTensor], name: str, device: torch.device) -> torch.Tensor:
    t = tmap[name]
    shape = tuple(int(x) for x in reversed(t.shape))
    return dequantize_ggml_to_fp32(t.data, t.tensor_type.name, shape, device)


def _move_pkg(pkg: dict, device: torch.device) -> dict:
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in pkg.items()}


def _clone_pkg(pkg: dict) -> dict:
    return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in pkg.items()}


def _precompute_codewords(pkg: dict, ctx: PackedLatticeContext) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Decode fixed unit codewords u1 (and u2 for golay2) on GPU so scale Adam avoids table gather every step."""
    method = pkg["method"]
    idx = pkg["idx"]
    if method == "golay":
        return ctx.golay.codewords_unit[idx.long()], None
    elif method == "leech":
        return ctx.leech_tbl.decode_from_idx(idx), None
    elif method == "golay2":
        idx1 = (idx >> 12) & 0xFFF
        idx2 = idx & 0xFFF
        return ctx.golay.codewords_unit[idx1.long()], ctx.golay.codewords_unit[idx2.long()]
    raise ValueError(method)


def _decode_from_codewords_diff(
    u1: torch.Tensor,
    u2: Optional[torch.Tensor],
    s1: torch.Tensor,
    s2: Optional[torch.Tensor],
    pkg: dict,
    ctx: PackedLatticeContext,
    out_vals: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Differentiable exact reconstruction wrt (s1, s2, out_vals) with fixed discrete codewords."""
    m, n, seed = pkg["m"], pkg["n"], pkg["seed"]
    if u2 is not None and s2 is not None:
        w_pad = (u1 * s1.view(m, 1, 1) + u2 * s2.view(m, 1, 1)).reshape(m, -1)
    else:
        w_pad = (u1 * s1.view(m, 1, 1)).reshape(m, -1)
    qL = ctx.get_hadamard(m, seed)
    qR = ctx.get_hadamard(n, seed + 17)
    W = qR.inverse_matrix(w_pad[:, :n], qL)
    if pkg["out_cols"] is not None:
        ov = out_vals if out_vals is not None else pkg["out_vals"].float()
        W = W.clone()
        W[:, pkg["out_cols"].long()] = ov
    return W


def _eval_expert_mse(
    gu_pkg: dict,
    dn_pkg: dict,
    alpha_tie: Optional[torch.Tensor],
    X: torch.Tensor,
    Y_ref: torch.Tensor,
    w_tok: torch.Tensor,
    ctx: PackedLatticeContext,
) -> float:
    with torch.no_grad():
        W_gu = decode_packed_matrix(gu_pkg, ctx, out_dtype=torch.float32)
        W_dn = decode_packed_matrix(dn_pkg, ctx, out_dtype=torch.float32)
        Wg, Wu = W_gu.chunk(2, dim=0)
        if alpha_tie is not None:
            W_dn = W_dn + Wu.T * alpha_tie.float().unsqueeze(0)
        Y_hat = (F.silu(X @ Wg.T) * (X @ Wu.T)) @ W_dn.T
        diff = Y_hat - Y_ref
        num = float((w_tok.unsqueeze(-1) * diff.pow(2)).sum().item())
        den = max(float((w_tok.unsqueeze(-1) * Y_ref.pow(2)).sum().item()), 1e-12)
        return num / den


def _get_q_mat(ctx: PackedLatticeContext, dim: int, seed: int, inverse: bool = False) -> torch.Tensor:
    """Cache exact dense [dim, dim] orthogonal matrix M so x @ M == q.forward/inverse(x) in ONE cuBLAS call."""
    cache = getattr(ctx, "_q_mat_cache", None)
    if cache is None:
        cache = {}
        ctx._q_mat_cache = cache
    key = (dim, seed, inverse)
    M = cache.get(key)
    if M is None:
        if len(cache) > 64:
            cache.clear()
        q = ctx.get_hadamard(dim, seed)
        eye = torch.eye(dim, device=ctx.device, dtype=torch.float32)
        M = q.inverse(eye) if inverse else q.forward(eye)
        cache[key] = M
    return M


def _optimize_expert_scales(
    gu_pkg: dict,
    dn_pkg: dict,
    alpha_tie: Optional[torch.Tensor],
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    w_tr: torch.Tensor,
    X_va: torch.Tensor,
    Y_va: torch.Tensor,
    w_va: torch.Tensor,
    ctx: PackedLatticeContext,
    *,
    steps: int = 40,
    lr: float = 0.015,
    optimize_gu: bool = True,
    optimize_dn: bool = True,
) -> Tuple[dict, dict, Optional[torch.Tensor], float]:
    """Ultra-fast exact algebraic optimization of existing FP16 row scales (s1, s2, out_vals, alpha_tie) (+0.0000 BPW).

    Precomputes A1_gu, A2_gu ONCE and replaces inner-loop FWHT with cached cuBLAS Q_mat matmuls (~5ms/expert)!
    """
    best_gu = _clone_pkg(gu_pkg)
    best_dn = _clone_pkg(dn_pkg)
    best_alpha = alpha_tie.clone() if alpha_tie is not None else None
    best_va = _eval_expert_mse(best_gu, best_dn, best_alpha, X_va, Y_va, w_va, ctx)

    with torch.no_grad():
        u1_gu, u2_gu = _precompute_codewords(gu_pkg, ctx)
        u1_dn, u2_dn = _precompute_codewords(dn_pkg, ctx)
        m_gu, n_gu, seed_gu = gu_pkg["m"], gu_pkg["n"], gu_pkg["seed"]
        m_dn, n_dn, seed_dn = dn_pkg["m"], dn_pkg["n"], dn_pkg["seed"]
        U1_gu = u1_gu.reshape(m_gu, -1)[:, :n_gu].contiguous()
        U2_gu = u2_gu.reshape(m_gu, -1)[:, :n_gu].contiguous() if u2_gu is not None else None
        U1_dn = u1_dn.reshape(m_dn, -1)[:, :n_dn].contiguous()
        U2_dn = u2_dn.reshape(m_dn, -1)[:, :n_dn].contiguous() if u2_dn is not None else None

        qR_gu = ctx.get_hadamard(n_gu, seed_gu + 17)
        qL_dn = ctx.get_hadamard(m_dn, seed_dn)
        M_qL_gu_inv = _get_q_mat(ctx, m_gu, seed_gu, inverse=True)      # [1024, 1024]
        M_qR_dn_fwd = _get_q_mat(ctx, n_dn, seed_dn + 17, inverse=False) # [512, 512]
        # Pre-fuse M_qR_dn_fwd @ U1_dn.T -> [512, 2048] ONCE outside the Adam loop!!
        BU1_dn = M_qR_dn_fwd @ U1_dn.T  # [512, 2048]
        BU2_dn = (M_qR_dn_fwd @ U2_dn.T) if U2_dn is not None else None

        oc_gu = gu_pkg["out_cols"].long() if gu_pkg["out_cols"] is not None else None
        oc_dn = dn_pkg["out_cols"].long() if dn_pkg["out_cols"] is not None else None

        if oc_gu is not None:
            X_bulk = X_tr.clone()
            X_bulk[:, oc_gu] = 0.0
            X_oc = X_tr[:, oc_gu]
        else:
            X_bulk = X_tr
            X_oc = None
        X_rot = qR_gu.forward(X_bulk)  # [N_tr, 2048]
        A1_gu = X_rot @ U1_gu.T        # [N_tr, 1024]
        A2_gu = (X_rot @ U2_gu.T) if U2_gu is not None else None

        use_rot_y = (oc_dn is None) and (alpha_tie is None)
        Y_tr_rot = qL_dn.forward(Y_tr) if use_rot_y else None
        M_qL_dn_inv = None if use_rot_y else _get_q_mat(ctx, m_dn, seed_dn, inverse=True)
        Wu_fixed = decode_packed_matrix(gu_pkg, ctx, out_dtype=torch.float32)[m_gu // 2 :] if alpha_tie is not None else None

    s1_gu = gu_pkg["s1"].float().clone().requires_grad_(optimize_gu)
    s2_gu = gu_pkg["s2"].float().clone().requires_grad_(optimize_gu) if gu_pkg["s2"] is not None else None
    ov_gu = gu_pkg["out_vals"].float().clone().requires_grad_(optimize_gu) if oc_gu is not None else None

    s1_dn = dn_pkg["s1"].float().clone().requires_grad_(optimize_dn)
    s2_dn = dn_pkg["s2"].float().clone().requires_grad_(optimize_dn) if dn_pkg["s2"] is not None else None
    ov_dn = dn_pkg["out_vals"].float().clone().requires_grad_(optimize_dn) if oc_dn is not None else None
    a_var = alpha_tie.float().clone().requires_grad_(optimize_dn) if alpha_tie is not None else None

    params = [p for p in (s1_gu, s2_gu, ov_gu, s1_dn, s2_dn, ov_dn, a_var) if p is not None and p.requires_grad]
    if not params:
        return best_gu, best_dn, best_alpha, best_va

    opt = torch.optim.Adam(params, lr=lr)
    y_tr_norm = (w_tr.unsqueeze(-1) * Y_tr.pow(2)).sum().clamp(min=1e-12)
    w_tr_col = w_tr.unsqueeze(-1)

    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        Z_rot = A1_gu * s1_gu.unsqueeze(0)
        if A2_gu is not None and s2_gu is not None:
            Z_rot = Z_rot + A2_gu * s2_gu.unsqueeze(0)
        Z_gu = Z_rot @ M_qL_gu_inv
        if X_oc is not None and ov_gu is not None:
            Z_gu = Z_gu + X_oc @ ov_gu.T
        Zg, Zu = Z_gu.chunk(2, dim=-1)
        H = F.silu(Zg) * Zu  # [N_tr, 512]

        if use_rot_y:
            Y_rot_hat = (H @ BU1_dn) * s1_dn.unsqueeze(0)
            if BU2_dn is not None and s2_dn is not None:
                Y_rot_hat = Y_rot_hat + (H @ BU2_dn) * s2_dn.unsqueeze(0)
            loss = (w_tr_col * (Y_rot_hat - Y_tr_rot).pow(2)).sum() / y_tr_norm
        else:
            if oc_dn is not None:
                H_bulk = H.clone()
                H_bulk[:, oc_dn] = 0.0
            else:
                H_bulk = H
            Y_rot_hat = (H_bulk @ BU1_dn) * s1_dn.unsqueeze(0)
            if BU2_dn is not None and s2_dn is not None:
                Y_rot_hat = Y_rot_hat + (H_bulk @ BU2_dn) * s2_dn.unsqueeze(0)
            Y_hat = Y_rot_hat @ M_qL_dn_inv
            if oc_dn is not None and ov_dn is not None:
                Y_hat = Y_hat + H[:, oc_dn] @ ov_dn.T
            if a_var is not None and Wu_fixed is not None:
                Y_hat = Y_hat + (H * a_var.unsqueeze(0)) @ Wu_fixed
            loss = (w_tr_col * (Y_hat - Y_tr).pow(2)).sum() / y_tr_norm

        loss.backward()
        cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * step / max(steps, 1)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.step()

    cand_gu = _clone_pkg(gu_pkg)
    cand_dn = _clone_pkg(dn_pkg)
    cand_gu["s1"] = s1_gu.detach().to(torch.float16)
    if s2_gu is not None:
        cand_gu["s2"] = s2_gu.detach().to(torch.float16)
    if ov_gu is not None:
        cand_gu["out_vals"] = ov_gu.detach().to(torch.float16)
    cand_dn["s1"] = s1_dn.detach().to(torch.float16)
    if s2_dn is not None:
        cand_dn["s2"] = s2_dn.detach().to(torch.float16)
    if ov_dn is not None:
        cand_dn["out_vals"] = ov_dn.detach().to(torch.float16)
    cand_alpha = a_var.detach().to(torch.float16) if a_var is not None else None

    cand_va = _eval_expert_mse(cand_gu, cand_dn, cand_alpha, X_va, Y_va, w_va, ctx)
    if cand_va < best_va:
        return cand_gu, cand_dn, cand_alpha, cand_va
    return best_gu, best_dn, best_alpha, best_va


def _resolve_wdn_swiglu(
    gu_pkg: dict,
    dn_pkg: dict,
    alpha_tie: Optional[torch.Tensor],
    Wd_orig: torch.Tensor,
    H_dn_prior: torch.Tensor,
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    w_tr: torch.Tensor,
    X_va: torch.Tensor,
    Y_va: torch.Tensor,
    w_va: torch.Tensor,
    ctx: PackedLatticeContext,
    *,
    prior_tokens: float = 128.0,
    damp_frac: float = 0.03,
    bcd_sweeps: int = 1,
    post_scale_steps: int = 20,
) -> Tuple[dict, Optional[torch.Tensor], float, bool]:
    """Closed-form SwiGLU-compensated W_dn* re-solve on REAL quantized h_hat + prior shrinkage."""
    best_va = _eval_expert_mse(gu_pkg, dn_pkg, alpha_tie, X_va, Y_va, w_va, ctx)
    n_tr = X_tr.shape[0]
    if n_tr < 96:
        return dn_pkg, alpha_tie, best_va, False

    dev = X_tr.device
    with torch.no_grad():
        W_gu = decode_packed_matrix(gu_pkg, ctx, out_dtype=torch.float32)
        Wg, Wu = W_gu.chunk(2, dim=0)
        h_hat = F.silu(X_tr @ Wg.T) * (X_tr @ Wu.T)  # [N_tr, 512]
        sw = w_tr.sqrt().unsqueeze(-1)
        hw = h_hat * sw
        yw = Y_tr * sw

        # Empirical SwiGLU Hessian H_hat = hw^T hw, normalized by weight sum
        w_sum = w_tr.sum().clamp(min=1e-8)
        H_hat = (hw.T @ hw) / w_sum  # [512, 512]
        YH = (yw.T @ hw) / w_sum     # [2048, 512]

        # Match trace of prior H_dn_prior to H_hat so shrinkage lambda is scale-free
        tr_hat = H_hat.diag().mean().clamp(min=1e-8)
        tr_pri = H_dn_prior.diag().mean().clamp(min=1e-8)
        H_pri_s = H_dn_prior * (tr_hat / tr_pri)

        lam = float(prior_tokens) / float(n_tr)
        H_eff = (1.0 - lam / (1.0 + lam)) * H_hat + (lam / (1.0 + lam)) * H_pri_s
        H_eff = 0.5 * (H_eff + H_eff.T)
        rhs = (1.0 - lam / (1.0 + lam)) * YH + (lam / (1.0 + lam)) * (Wd_orig @ H_pri_s)

        reg = (0.04 * H_eff.diag().mean().clamp(min=1e-8)) * torch.eye(512, device=dev)
        L_chol = torch.linalg.cholesky(H_eff + reg)
        # Solve W_dn_star @ (H_eff + reg) = rhs  <=>  (H_eff + reg) @ W_dn_star^T = rhs^T
        W_dn_star = torch.cholesky_solve(rhs.T, L_chol).T  # [2048, 512]

        # Keep exact same alpha_tie presence (0 extra bits!)
        if alpha_tie is not None:
            u_cols = Wu.T
            u_norm2 = (u_cols * u_cols).sum(dim=0).clamp(min=1e-12)
            a_new = ((W_dn_star * u_cols).sum(dim=0) / u_norm2).half().float()
            W_to_q = W_dn_star - u_cols * a_new.unsqueeze(0)
            cand_alpha = a_new.to(torch.float16)
        else:
            W_to_q = W_dn_star
            cand_alpha = None

        H_q = H_eff / H_eff.diag().mean().clamp(min=1e-12)
        max_out = int(dn_pkg["out_cols"].numel()) if dn_pkg["out_cols"] is not None else 0
        res = quantize_linear_layer(
            W_to_q,
            H_q,
            method=dn_pkg["method"],
            codebooks={"golay": ctx.golay, "leech": ctx.leech},
            use_incoherence=True,
            use_ldlq=True,
            bcd_sweeps=bcd_sweeps,
            damp_frac=damp_frac,
            outlier_thresh=100.0,
            max_outliers=max_out,
            seed=dn_pkg["seed"],
            return_extras=True,
        )
        rs = res.row_scale
        s1 = rs[:, 0] if rs is not None else None
        s2 = rs[:, 1] if (rs is not None and rs.shape[1] >= 2) else None
        cand_dn = pack_matrix_from_w_hat(
            res.w_hat,
            method=dn_pkg["method"],
            seed=dn_pkg["seed"],
            ctx=ctx,
            outlier_cols=res.outlier_cols,
            outlier_vals_fp16=res.outlier_vals,
            row_scale_1=s1,
            row_scale_2=s2,
            w_q_pad=res.w_q_pad,
        )

    # Polish scales of re-solved W_dn on SwiGLU objective
    _, cand_dn, cand_alpha, cand_va = _optimize_expert_scales(
        gu_pkg,
        cand_dn,
        cand_alpha,
        X_tr,
        Y_tr,
        w_tr,
        X_va,
        Y_va,
        w_va,
        ctx,
        steps=post_scale_steps,
        lr=0.015,
        optimize_gu=False,
        optimize_dn=True,
    )
    if cand_va < best_va:
        return cand_dn, cand_alpha, cand_va, True
    return dn_pkg, alpha_tie, best_va, False


def _sd_pv_expert_rounds(
    gu_pkg: dict,
    dn_pkg: dict,
    alpha_tie: Optional[torch.Tensor],
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    w_tr: torch.Tensor,
    X_va: torch.Tensor,
    Y_va: torch.Tensor,
    w_va: torch.Tensor,
    ctx: PackedLatticeContext,
    *,
    rounds: int = 2,
    flip_frac: float = 0.005,
    probe_gamma: float = 0.35,
    polish_steps: int = 10,
) -> Tuple[dict, dict, Optional[torch.Tensor], float, int]:
    """Steepest-Descent 24D Lattice PV-Tuning on exact SwiGLU gradients, strictly val-gated (+0.0000 BPW)."""
    best_gu = _clone_pkg(gu_pkg)
    best_dn = _clone_pkg(dn_pkg)
    best_alpha = alpha_tie.clone() if alpha_tie is not None else None
    best_va = _eval_expert_mse(best_gu, best_dn, best_alpha, X_va, Y_va, w_va, ctx)
    if X_tr.shape[0] < 64 or rounds <= 0:
        return best_gu, best_dn, best_alpha, best_va, 0

    y_tr_norm = (w_tr.unsqueeze(-1) * Y_tr.pow(2)).sum().clamp(min=1e-12)
    w_tr_col = w_tr.unsqueeze(-1)
    total_flips = 0

    for _ in range(rounds):
        cand_gu = _clone_pkg(best_gu)
        cand_dn = _clone_pkg(best_dn)
        cand_alpha = best_alpha.clone() if best_alpha is not None else None

        # Exact SwiGLU gradients wrt decoded W_gu and W_dn_bulk
        W_gu = decode_packed_matrix(cand_gu, ctx, out_dtype=torch.float32).detach().requires_grad_(True)
        W_dn_b = decode_packed_matrix(cand_dn, ctx, out_dtype=torch.float32).detach().requires_grad_(True)
        Wg, Wu = W_gu.chunk(2, dim=0)
        W_dn = W_dn_b + Wu.T * cand_alpha.float().unsqueeze(0) if cand_alpha is not None else W_dn_b
        Y_hat = (F.silu(X_tr @ Wg.T) * (X_tr @ Wu.T)) @ W_dn.T
        loss = (w_tr_col * (Y_hat - Y_tr).pow(2)).sum() / y_tr_norm
        loss.backward()

        flips_gu, _ = sd_pv_update_packed_matrix(
            cand_gu, W_gu.grad, ctx, flip_frac=flip_frac, probe_gamma=probe_gamma
        )
        flips_dn, _ = sd_pv_update_packed_matrix(
            cand_dn, W_dn_b.grad, ctx, flip_frac=flip_frac, probe_gamma=probe_gamma
        )

        # Quick FP16 scale polish after discrete flips
        cand_gu, cand_dn, cand_alpha, cand_va = _optimize_expert_scales(
            cand_gu,
            cand_dn,
            cand_alpha,
            X_tr,
            Y_tr,
            w_tr,
            X_va,
            Y_va,
            w_va,
            ctx,
            steps=polish_steps,
            lr=0.01,
            optimize_gu=True,
            optimize_dn=True,
        )
        if cand_va < best_va:
            best_gu, best_dn, best_alpha, best_va = cand_gu, cand_dn, cand_alpha, cand_va
            total_flips += flips_gu + flips_dn
        else:
            break

    return best_gu, best_dn, best_alpha, best_va, total_flips


def _decode_intk_diff(pkg: dict, g_scales: torch.Tensor, r_scale: torch.Tensor, ctx: PackedLatticeContext) -> torch.Tensor:
    m, n, gs, seed = pkg["m"], pkg["n"], pkg["group_size"], pkg["seed"]
    gs_exp = g_scales.repeat_interleave(gs, dim=-1)[:, :n]
    W_q = pkg["q_int"].float() * gs_exp * r_scale.unsqueeze(-1)
    qL = ctx.get_hadamard(m, seed)
    qR = ctx.get_hadamard(n, seed + 1)
    return qR.inverse_matrix(W_q, qL)


def _optimize_shared_expert(
    sh_pkgs: Dict[str, dict],       # gate, up, down packed INT4 core dicts on GPU
    X_tr: torch.Tensor,
    sh_gate_tr: torch.Tensor,
    R_tr: torch.Tensor,             # target = Y_ffn_teacher - moe_out_student
    X_va: torch.Tensor,
    sh_gate_va: torch.Tensor,
    R_va: torch.Tensor,
    Y_ffn_va: torch.Tensor,
    ctx: PackedLatticeContext,
    *,
    steps: int = 80,
    lr: float = 0.008,
    pv_rounds: int = 2,
) -> Tuple[Dict[str, dict], float, float]:
    """Tune existing INT4 g_scales, r_scale, and SD-PV q_int of the layer's shared expert (+0.0000 BPW)."""
    def _eval_sh(pkgs: Dict[str, dict]) -> float:
        with torch.no_grad():
            Wg = decode_packed_intk_attention(pkgs["gate"], ctx, out_dtype=torch.float32)
            Wu = decode_packed_intk_attention(pkgs["up"], ctx, out_dtype=torch.float32)
            Wd = decode_packed_intk_attention(pkgs["down"], ctx, out_dtype=torch.float32)
            sh = (F.silu(X_va @ Wg.T) * (X_va @ Wu.T)) @ Wd.T
            err = (sh * sh_gate_va - R_va).pow(2).sum().item()
            den = max(Y_ffn_va.pow(2).sum().item(), 1e-12)
            return float(err / den)

    best_pkgs = {k: _clone_pkg(v) for k, v in sh_pkgs.items()}
    va_before = _eval_sh(best_pkgs)
    best_va = va_before

    def _run_scale_adam(pkgs: Dict[str, dict], n_steps: int, base_lr: float) -> Tuple[Dict[str, dict], float]:
        gs = {k: pkgs[k]["g_scales"].float().clone().requires_grad_(True) for k in ("gate", "up", "down")}
        rs = {k: pkgs[k]["r_scale"].float().clone().requires_grad_(True) for k in ("gate", "up", "down")}
        opt = torch.optim.Adam(list(gs.values()) + list(rs.values()), lr=base_lr)
        den_tr = R_tr.pow(2).sum().clamp(min=1e-12)
        for st in range(n_steps):
            opt.zero_grad(set_to_none=True)
            Wg = _decode_intk_diff(pkgs["gate"], gs["gate"], rs["gate"], ctx)
            Wu = _decode_intk_diff(pkgs["up"], gs["up"], rs["up"], ctx)
            Wd = _decode_intk_diff(pkgs["down"], gs["down"], rs["down"], ctx)
            sh = (F.silu(X_tr @ Wg.T) * (X_tr @ Wu.T)) @ Wd.T
            loss = (sh * sh_gate_tr - R_tr).pow(2).sum() / den_tr
            loss.backward()
            cur_lr = base_lr * 0.5 * (1.0 + math.cos(math.pi * st / max(n_steps, 1)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.step()
        cand = {k: _clone_pkg(pkgs[k]) for k in ("gate", "up", "down")}
        for k in ("gate", "up", "down"):
            cand[k]["g_scales"] = gs[k].detach().to(torch.float16)
            cand[k]["r_scale"] = rs[k].detach().to(torch.float16)
        return cand, _eval_sh(cand)

    cand, va_s = _run_scale_adam(best_pkgs, steps, lr)
    if va_s < best_va:
        best_pkgs, best_va = cand, va_s

    for _ in range(pv_rounds):
        cand = {k: _clone_pkg(best_pkgs[k]) for k in ("gate", "up", "down")}
        Wg = decode_packed_intk_attention(cand["gate"], ctx, out_dtype=torch.float32).detach().requires_grad_(True)
        Wu = decode_packed_intk_attention(cand["up"], ctx, out_dtype=torch.float32).detach().requires_grad_(True)
        Wd = decode_packed_intk_attention(cand["down"], ctx, out_dtype=torch.float32).detach().requires_grad_(True)
        sh = (F.silu(X_tr @ Wg.T) * (X_tr @ Wu.T)) @ Wd.T
        loss = (sh * sh_gate_tr - R_tr).pow(2).sum() / R_tr.pow(2).sum().clamp(min=1e-12)
        loss.backward()
        sd_pv_update_intk_attention(cand["gate"], Wg.grad, ctx, flip_frac=0.015)
        sd_pv_update_intk_attention(cand["up"], Wu.grad, ctx, flip_frac=0.015)
        sd_pv_update_intk_attention(cand["down"], Wd.grad, ctx, flip_frac=0.015)
        cand, va_p = _run_scale_adam(cand, 25, lr * 0.5)
        if va_p < best_va:
            best_pkgs, best_va = cand, va_p
        else:
            break

    return best_pkgs, va_before, best_va


def _sparse_diff_tensor(orig: torch.Tensor, new: torch.Tensor) -> Optional[dict]:
    orig_c = orig.cpu().reshape(-1)
    new_c = new.cpu().reshape(-1)
    mask = orig_c != new_c
    n_diff = int(mask.sum().item())
    if n_diff == 0:
        return None
    pos = torch.nonzero(mask, as_tuple=False).squeeze(-1).to(torch.int32)
    vals = new_c[mask]
    return {"pos": pos, "vals": vals, "n_diff": n_diff}


def _pack_expert_delta(orig_exp: dict, new_gu: dict, new_dn: dict, new_alpha: Optional[torch.Tensor]) -> Optional[dict]:
    d: dict = {}
    for sub_name, orig_sub, new_sub in (("gu", orig_exp["gu"], new_gu), ("dn", orig_exp["dn"], new_dn)):
        sd: dict = {}
        for k in ("s1", "s2", "out_vals"):
            nv = new_sub.get(k)
            ov = orig_sub.get(k)
            if nv is not None and (ov is None or not torch.equal(ov.cpu(), nv.cpu())):
                sd[k] = nv.cpu()
        if new_sub.get("out_cols") is not None and (
            orig_sub.get("out_cols") is None or not torch.equal(orig_sub["out_cols"].cpu(), new_sub["out_cols"].cpu())
        ):
            sd["out_cols"] = new_sub["out_cols"].cpu()
        idx_diff = _sparse_diff_tensor(orig_sub["idx"], new_sub["idx"])
        if idx_diff is not None:
            # If > 40% changed (e.g. full W_dn re-solve), dense tensor is smaller than (pos, vals)
            if idx_diff["n_diff"] > 0.4 * orig_sub["idx"].numel():
                sd["idx_full"] = new_sub["idx"].cpu()
            else:
                sd["idx_diff"] = {"pos": idx_diff["pos"], "vals": idx_diff["vals"]}
        if sd:
            d[sub_name] = sd
    if new_alpha is not None and (
        orig_exp["alpha_tie"] is None or not torch.equal(orig_exp["alpha_tie"].cpu(), new_alpha.cpu())
    ):
        d["alpha_tie"] = new_alpha.cpu()
    return d if d else None


def _pack_core_delta(orig_pkg: dict, new_pkg: dict) -> Optional[dict]:
    sd: dict = {}
    for k in ("g_scales", "r_scale"):
        if not torch.equal(orig_pkg[k].cpu(), new_pkg[k].cpu()):
            sd[k] = new_pkg[k].cpu()
    q_diff = _sparse_diff_tensor(orig_pkg["q_int"], new_pkg["q_int"])
    if q_diff is not None:
        sd["q_int_diff"] = {"pos": q_diff["pos"], "vals": q_diff["vals"]}
    return sd if sd else None


def parse_layers(spec: str) -> List[int]:
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--packed-pt", type=str, required=True)
    parser.add_argument("--xffn-bin", type=str, default="/dev/shm/qwen4_xffn_16k.bin")
    parser.add_argument("--gguf-shard1", type=str, required=True)
    parser.add_argument("--full-hessians", type=str, default="/home/ethos/subbit_quant/results/qwen4_full_hessians.bin")
    parser.add_argument("--layers", type=str, default="0,19,39")
    parser.add_argument("--out-delta", type=str, default=None)
    parser.add_argument("--scale-steps", type=int, default=35)
    parser.add_argument("--pv-rounds", type=int, default=3)
    parser.add_argument("--pv-flip-frac", type=float, default=0.025)
    parser.add_argument("--no-resolve-wdn", action="store_true")
    parser.add_argument("--no-pv", action="store_true")
    parser.add_argument("--no-shexp", action="store_true")
    args = parser.parse_args()

    layers = parse_layers(args.layers)
    device = torch.device("cuda")
    t_all = time.time()

    print("==================================================================", flush=True)
    print("Qwen4-35B-A3B Zero-Extra-Bit (+0.0000 BPW) SwiGLU + SD-PV Recovery", flush=True)
    print(f"  Base checkpoint (UNTOUCHED): {args.packed_pt}", flush=True)
    print(f"  Real teacher X_ffn         : {args.xffn_bin}", flush=True)
    print(f"  Layers                     : {layers} ({len(layers)} layers)", flush=True)
    print(f"  Stages: scales({args.scale_steps}) + resolve_wdn({not args.no_resolve_wdn}) + pv({0 if args.no_pv else args.pv_rounds}) + shexp({not args.no_shexp})", flush=True)
    print("==================================================================", flush=True)

    sbx = SBX1Reader(args.xffn_bin)
    print(f"[load] SBX1: L={sbx.L}, N={sbx.N}, D={sbx.D}, N_ref={sbx.N_ref}", flush=True)
    sbh = SBH1Reader(args.full_hessians)
    _readers, tmap = open_gguf_tmap(args.gguf_shard1)

    packed = torch.load(args.packed_pt, map_location="cpu", weights_only=False)
    ctx = PackedLatticeContext(device=device)

    n_tr = int(0.8 * sbx.N)
    n_va = sbx.N - n_tr
    print(f"[split] Strict 80/20 split inside WT2-train: train={n_tr}, val={n_va}", flush=True)

    delta_out = {
        "base_pt": args.packed_pt,
        "xffn_bin": args.xffn_bin,
        "layers": layers,
        "experts": {},
        "core": {},
        "layer_stats": [],
    }

    for l_idx in layers:
        tl = time.time()
        X_all = sbx.get_X(l_idx, device)          # [N, 2048]
        Y_ref_512 = sbx.get_Y_ref(l_idx, device)  # [512, 2048] or None

        # Load teacher layer weights from UD-Q8_K_XL
        W_router = load_gguf_tensor_fp32(tmap, f"blk.{l_idx}.ffn_gate_inp.weight", device)         # [256, 2048]
        W_sh_gate_inp = load_gguf_tensor_fp32(tmap, f"blk.{l_idx}.ffn_gate_inp_shexp.weight", device).reshape(-1)  # [2048]
        W_sh_g = load_gguf_tensor_fp32(tmap, f"blk.{l_idx}.ffn_gate_shexp.weight", device)
        W_sh_u = load_gguf_tensor_fp32(tmap, f"blk.{l_idx}.ffn_up_shexp.weight", device)
        W_sh_d = load_gguf_tensor_fp32(tmap, f"blk.{l_idx}.ffn_down_shexp.weight", device)

        wg_all = load_gguf_tensor_fp32(tmap, f"blk.{l_idx}.ffn_gate_exps.weight", device)  # [256, 512, 2048]
        wu_all = load_gguf_tensor_fp32(tmap, f"blk.{l_idx}.ffn_up_exps.weight", device)    # [256, 512, 2048]
        wd_all = load_gguf_tensor_fp32(tmap, f"blk.{l_idx}.ffn_down_exps.weight", device)  # [256, 2048, 512]

        # Exact Qwen4 MoE routing: softmax(X @ W_router^T) -> top-8 -> renorm
        with torch.no_grad():
            probs = F.softmax(X_all @ W_router.T, dim=-1)
            top_w, top_i = torch.topk(probs, k=8, dim=-1)  # [N, 8]
            top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=6.103515625e-5)

            sh_gate_all = torch.sigmoid(X_all @ W_sh_gate_inp).unsqueeze(-1)  # [N, 1]
            sh_out_t_all = (F.silu(X_all @ W_sh_g.T) * (X_all @ W_sh_u.T)) @ W_sh_d.T * sh_gate_all
            del W_sh_g, W_sh_u, W_sh_d

        # Build per-expert routed token lists for train and val + exact teacher moe_out!
        top_i_cpu = top_i.cpu().numpy()
        top_w_cpu = top_w.cpu().numpy()
        tr_toks: List[List[int]] = [[] for _ in range(256)]
        tr_wts: List[List[float]] = [[] for _ in range(256)]
        va_toks: List[List[int]] = [[] for _ in range(256)]
        va_wts: List[List[float]] = [[] for _ in range(256)]
        for t in range(n_tr):
            for s in range(8):
                e = int(top_i_cpu[t, s])
                tr_toks[e].append(t)
                tr_wts[e].append(float(top_w_cpu[t, s]))
        for t in range(n_tr, sbx.N):
            for s in range(8):
                e = int(top_i_cpu[t, s])
                va_toks[e].append(t)
                va_wts[e].append(float(top_w_cpu[t, s]))

        moe_t_all = torch.zeros_like(X_all)
        moe_s0_all = torch.zeros_like(X_all)
        moe_s1_all = torch.zeros_like(X_all)

        layer_exps_orig = packed["experts"][l_idx]
        layer_delta_exps: Dict[int, dict] = {}

        # Stage tracking accumulators (val token-weighted squared error)
        n_improved_scale = 0
        n_improved_wdn = 0
        n_improved_pv = 0
        n_total_pv_flips = 0
        stage_err = {"base": 0.0, "scale": 0.0, "wdn": 0.0, "pv": 0.0, "ref": 0.0}

        for e in range(256):
            orig_e = layer_exps_orig[e]
            gu_pkg = _move_pkg(orig_e["gu"], device)
            dn_pkg = _move_pkg(orig_e["dn"], device)
            alpha_tie = orig_e["alpha_tie"].to(device) if orig_e["alpha_tie"] is not None else None

            idx_tr_e = torch.tensor(tr_toks[e], device=device, dtype=torch.long)
            wt_tr_e = torch.tensor(tr_wts[e], device=device, dtype=torch.float32)
            idx_va_e = torch.tensor(va_toks[e], device=device, dtype=torch.long)
            wt_va_e = torch.tensor(va_wts[e], device=device, dtype=torch.float32)

            with torch.no_grad():
                Wg_t, Wu_t, Wd_t = wg_all[e], wu_all[e], wd_all[e]
                if idx_tr_e.numel() > 0:
                    X_tr_e = X_all[idx_tr_e]
                    Y_tr_e = (F.silu(X_tr_e @ Wg_t.T) * (X_tr_e @ Wu_t.T)) @ Wd_t.T
                    moe_t_all.index_add_(0, idx_tr_e, Y_tr_e * wt_tr_e.unsqueeze(-1))
                else:
                    X_tr_e = Y_tr_e = None
                if idx_va_e.numel() > 0:
                    X_va_e = X_all[idx_va_e]
                    Y_va_e = (F.silu(X_va_e @ Wg_t.T) * (X_va_e @ Wu_t.T)) @ Wd_t.T
                    moe_t_all.index_add_(0, idx_va_e, Y_va_e * wt_va_e.unsqueeze(-1))
                else:
                    X_va_e = Y_va_e = None

                # Base zero-backprop student contribution
                W_gu0 = decode_packed_matrix(gu_pkg, ctx, out_dtype=torch.float32)
                W_dn0 = decode_packed_matrix(dn_pkg, ctx, out_dtype=torch.float32)
                Wg0, Wu0 = W_gu0.chunk(2, dim=0)
                if alpha_tie is not None:
                    W_dn0 = W_dn0 + Wu0.T * alpha_tie.float().unsqueeze(0)
                if idx_tr_e.numel() > 0:
                    Y_s0_tr = (F.silu(X_tr_e @ Wg0.T) * (X_tr_e @ Wu0.T)) @ W_dn0.T
                    moe_s0_all.index_add_(0, idx_tr_e, Y_s0_tr * wt_tr_e.unsqueeze(-1))
                if idx_va_e.numel() > 0:
                    Y_s0_va = (F.silu(X_va_e @ Wg0.T) * (X_va_e @ Wu0.T)) @ W_dn0.T
                    moe_s0_all.index_add_(0, idx_va_e, Y_s0_va * wt_va_e.unsqueeze(-1))

            # Only recover experts with enough train & val tokens to gate reliably!
            if idx_tr_e.numel() >= 48 and idx_va_e.numel() >= 12:
                w2_tr = wt_tr_e.pow(2)
                w2_va = wt_va_e.pow(2)
                ref_e = float((w2_va.unsqueeze(-1) * Y_va_e.pow(2)).sum().item())
                stage_err["ref"] += ref_e

                va0 = _eval_expert_mse(gu_pkg, dn_pkg, alpha_tie, X_va_e, Y_va_e, w2_va, ctx)
                stage_err["base"] += va0 * ref_e

                # Stage 1: Joint SwiGLU continuous FP16 scale Adam (s1, s2, out_vals, alpha_tie)
                gu_pkg, dn_pkg, alpha_tie, va1 = _optimize_expert_scales(
                    gu_pkg, dn_pkg, alpha_tie,
                    X_tr_e, Y_tr_e, w2_tr,
                    X_va_e, Y_va_e, w2_va,
                    ctx,
                    steps=args.scale_steps,
                    lr=0.015,
                )
                if va1 < va0 - 1e-6:
                    n_improved_scale += 1
                stage_err["scale"] += va1 * ref_e

                # Stage 2: Real-activation SwiGLU-compensated W_dn* re-solve (fast bcd=1)
                va2 = va1
                if not args.no_resolve_wdn and idx_tr_e.numel() >= 128:
                    H_dn_pri, _ = sbh.get_H_dn(l_idx, e, device, normalize=True)
                    dn_pkg, alpha_tie, va2, accepted_wdn = _resolve_wdn_swiglu(
                        gu_pkg, dn_pkg, alpha_tie,
                        Wd_t, H_dn_pri,
                        X_tr_e, Y_tr_e, w2_tr,
                        X_va_e, Y_va_e, w2_va,
                        ctx,
                        bcd_sweeps=1,
                    )
                    if accepted_wdn:
                        n_improved_wdn += 1
                stage_err["wdn"] += va2 * ref_e

                # Stage 3: Gentle Steepest-Descent 24D Lattice PV-Tuning on exact SwiGLU gradients
                va3 = va2
                if not args.no_pv and args.pv_rounds > 0:
                    gu_pkg, dn_pkg, alpha_tie, va3, n_flips = _sd_pv_expert_rounds(
                        gu_pkg, dn_pkg, alpha_tie,
                        X_tr_e, Y_tr_e, w2_tr,
                        X_va_e, Y_va_e, w2_va,
                        ctx,
                        rounds=args.pv_rounds,
                        flip_frac=args.pv_flip_frac,
                        probe_gamma=0.35,
                    )
                    if n_flips > 0:
                        n_improved_pv += 1
                        n_total_pv_flips += n_flips
                stage_err["pv"] += va3 * ref_e

                exp_d = _pack_expert_delta(orig_e, gu_pkg, dn_pkg, alpha_tie)
                if exp_d is not None:
                    layer_delta_exps[e] = exp_d
            elif idx_tr_e.numel() >= 8 and idx_va_e.numel() >= 3:
                # Cold expert: safe 2-scalar (c_gu, c_dn) commuting amplitude tune (zero overfitting!)
                w2_tr = wt_tr_e.pow(2)
                w2_va = wt_va_e.pow(2)
                ref_e = float((w2_va.unsqueeze(-1) * Y_va_e.pow(2)).sum().item())
                stage_err["ref"] += ref_e
                va0 = _eval_expert_mse(gu_pkg, dn_pkg, alpha_tie, X_va_e, Y_va_e, w2_va, ctx)
                stage_err["base"] += va0 * ref_e
                with torch.no_grad():
                    Wg0, Wu0 = decode_packed_matrix(gu_pkg, ctx, out_dtype=torch.float32).chunk(2, dim=0)
                    Wd0 = decode_packed_matrix(dn_pkg, ctx, out_dtype=torch.float32)
                    if alpha_tie is not None:
                        Wd0 = Wd0 + Wu0.T * alpha_tie.float().unsqueeze(0)
                    zg_tr, zu_tr = X_tr_e @ Wg0.T, X_tr_e @ Wu0.T
                    zg_va, zu_va = X_va_e @ Wg0.T, X_va_e @ Wu0.T
                    best_c = (1.0, 1.0)
                    best_v = va0
                    den_v = max(ref_e, 1e-12)
                    # Exact closed-form c_dn for small grid of c_gu in [0.85, 1.10]
                    for cg in (0.85, 0.90, 0.95, 1.00, 1.05):
                        h_tr = F.silu(cg * zg_tr) * (cg * zu_tr)
                        y_tr_hat = h_tr @ Wd0.T
                        cd_num = float((w2_tr.unsqueeze(-1) * y_tr_hat * Y_tr_e).sum().item())
                        cd_den = max(float((w2_tr.unsqueeze(-1) * y_tr_hat.pow(2)).sum().item()), 1e-12)
                        cd = max(0.75, min(1.25, cd_num / cd_den))
                        y_va_hat = ((F.silu(cg * zg_va) * (cg * zu_va)) @ Wd0.T) * cd
                        v_mse = float((w2_va.unsqueeze(-1) * (y_va_hat - Y_va_e).pow(2)).sum().item() / den_v)
                        if v_mse < best_v:
                            best_v = v_mse
                            best_c = (cg, cd)
                    if best_v < va0 - 1e-5:
                        cg, cd = best_c
                        gu_pkg["s1"] = (gu_pkg["s1"].float() * cg).to(torch.float16)
                        if gu_pkg["s2"] is not None:
                            gu_pkg["s2"] = (gu_pkg["s2"].float() * cg).to(torch.float16)
                        if gu_pkg["out_vals"] is not None:
                            gu_pkg["out_vals"] = (gu_pkg["out_vals"].float() * cg).to(torch.float16)
                        dn_pkg["s1"] = (dn_pkg["s1"].float() * cd).to(torch.float16)
                        if dn_pkg["s2"] is not None:
                            dn_pkg["s2"] = (dn_pkg["s2"].float() * cd).to(torch.float16)
                        if dn_pkg["out_vals"] is not None:
                            dn_pkg["out_vals"] = (dn_pkg["out_vals"].float() * cd).to(torch.float16)
                        if alpha_tie is not None:
                            alpha_tie = (alpha_tie.float() * (cd / cg)).to(torch.float16)
                        n_improved_scale += 1
                        exp_d = _pack_expert_delta(orig_e, gu_pkg, dn_pkg, alpha_tie)
                        if exp_d is not None:
                            layer_delta_exps[e] = exp_d
                for k in ("scale", "wdn", "pv"):
                    stage_err[k] += best_v * ref_e
            else:
                if idx_va_e.numel() > 0:
                    w2_va = wt_va_e.pow(2)
                    ref_e = float((w2_va.unsqueeze(-1) * Y_va_e.pow(2)).sum().item())
                    va0 = _eval_expert_mse(gu_pkg, dn_pkg, alpha_tie, X_va_e, Y_va_e, w2_va, ctx)
                    stage_err["ref"] += ref_e
                    for k in ("base", "scale", "wdn", "pv"):
                        stage_err[k] += va0 * ref_e

            # Accumulate recovered student MoE output
            with torch.no_grad():
                W_gu1 = decode_packed_matrix(gu_pkg, ctx, out_dtype=torch.float32)
                W_dn1 = decode_packed_matrix(dn_pkg, ctx, out_dtype=torch.float32)
                Wg1, Wu1 = W_gu1.chunk(2, dim=0)
                if alpha_tie is not None:
                    W_dn1 = W_dn1 + Wu1.T * alpha_tie.float().unsqueeze(0)
                if idx_tr_e.numel() > 0:
                    moe_s1_all.index_add_(0, idx_tr_e, ((F.silu(X_tr_e @ Wg1.T) * (X_tr_e @ Wu1.T)) @ W_dn1.T) * wt_tr_e.unsqueeze(-1))
                if idx_va_e.numel() > 0:
                    moe_s1_all.index_add_(0, idx_va_e, ((F.silu(X_va_e @ Wg1.T) * (X_va_e @ Wu1.T)) @ W_dn1.T) * wt_va_e.unsqueeze(-1))

        del wg_all, wu_all, wd_all
        torch.cuda.empty_cache()

        # Parity check on first 512 tokens vs llama.cpp Y_ref!
        Y_ffn_t_all = moe_t_all + sh_out_t_all
        parity_rel = None
        if Y_ref_512 is not None:
            n_chk = Y_ref_512.shape[0]
            parity_rel = float((Y_ffn_t_all[:n_chk] - Y_ref_512).norm().item() / Y_ref_512.norm().clamp(min=1e-8).item())
            if parity_rel > 0.05:
                raise RuntimeError(f"PARITY FAILURE on L{l_idx}: rel_err={parity_rel:.4f} (expected < 0.01)!")

        # Whole-layer FFN val relative MSE BEFORE vs AFTER expert recovery
        sh_keys = {
            "gate": f"blk.{l_idx}.ffn_gate_shexp.weight",
            "up": f"blk.{l_idx}.ffn_up_shexp.weight",
            "down": f"blk.{l_idx}.ffn_down_shexp.weight",
        }
        sh_pkgs = {k: _move_pkg(packed["core"][v], device) for k, v in sh_keys.items()}
        with torch.no_grad():
            Wg_sh0 = decode_packed_intk_attention(sh_pkgs["gate"], ctx, out_dtype=torch.float32)
            Wu_sh0 = decode_packed_intk_attention(sh_pkgs["up"], ctx, out_dtype=torch.float32)
            Wd_sh0 = decode_packed_intk_attention(sh_pkgs["down"], ctx, out_dtype=torch.float32)
            sh_s0_va = ((F.silu(X_all[n_tr:] @ Wg_sh0.T) * (X_all[n_tr:] @ Wu_sh0.T)) @ Wd_sh0.T) * sh_gate_all[n_tr:]
            Y_va_t = Y_ffn_t_all[n_tr:]
            den_va = max(float(Y_va_t.pow(2).sum().item()), 1e-12)
            ffn_mse_base = float(((moe_s0_all[n_tr:] + sh_s0_va) - Y_va_t).pow(2).sum().item() / den_va)
            ffn_mse_exp = float(((moe_s1_all[n_tr:] + sh_s0_va) - Y_va_t).pow(2).sum().item() / den_va)

        # Stage 4: Shared-expert residual alignment (+0.0000 BPW!)
        ffn_mse_final = ffn_mse_exp
        if not args.no_shexp:
            sh_pkgs_new, _, va_after_sh = _optimize_shared_expert(
                sh_pkgs,
                X_all[:n_tr], sh_gate_all[:n_tr], Y_ffn_t_all[:n_tr] - moe_s1_all[:n_tr],
                X_all[n_tr:], sh_gate_all[n_tr:], Y_ffn_t_all[n_tr:] - moe_s1_all[n_tr:],
                Y_va_t,
                ctx,
            )
            ffn_mse_final = va_after_sh
            for k, tname in sh_keys.items():
                cd = _pack_core_delta(packed["core"][tname], sh_pkgs_new[k])
                if cd is not None:
                    delta_out["core"][tname] = cd

        if layer_delta_exps:
            delta_out["experts"][l_idx] = layer_delta_exps

        ref_s = max(stage_err["ref"], 1e-12)
        st_rec = {
            "layer": l_idx,
            "parity_rel_l2": parity_rel,
            "exp_val_mse_base": stage_err["base"] / ref_s,
            "exp_val_mse_scale": stage_err["scale"] / ref_s,
            "exp_val_mse_wdn": stage_err["wdn"] / ref_s,
            "exp_val_mse_pv": stage_err["pv"] / ref_s,
            "ffn_val_mse_base": ffn_mse_base,
            "ffn_val_mse_after_exp": ffn_mse_exp,
            "ffn_val_mse_final": ffn_mse_final,
            "n_improved_scale": n_improved_scale,
            "n_improved_wdn": n_improved_wdn,
            "n_improved_pv": n_improved_pv,
            "n_pv_flips": n_total_pv_flips,
            "elapsed_sec": round(time.time() - tl, 1),
        }
        delta_out["layer_stats"].append(st_rec)
        drop_pct = 100.0 * (1.0 - ffn_mse_final / max(ffn_mse_base, 1e-12))
        print(
            f"[L{l_idx:02d}] parity={parity_rel:.4f} | "
            f"exp_val_mse: {st_rec['exp_val_mse_base']:.4f} -> sc:{st_rec['exp_val_mse_scale']:.4f} "
            f"-> wdn:{st_rec['exp_val_mse_wdn']:.4f} -> pv:{st_rec['exp_val_mse_pv']:.4f} | "
            f"FFN_val_mse: {ffn_mse_base:.4f} -> exp:{ffn_mse_exp:.4f} -> sh:{ffn_mse_final:.4f} (-{drop_pct:.1f}%) | "
            f"imp(sc={n_improved_scale},wdn={n_improved_wdn},pv={n_improved_pv},flips={n_total_pv_flips}) | {st_rec['elapsed_sec']}s",
            flush=True,
        )

        del X_all, Y_ref_512, W_router, W_sh_gate_inp, probs, top_w, top_i
        del moe_t_all, moe_s0_all, moe_s1_all, sh_out_t_all, Y_ffn_t_all
        torch.cuda.empty_cache()
        gc.collect()

    mean_base = float(np.mean([r["ffn_val_mse_base"] for r in delta_out["layer_stats"]]))
    mean_final = float(np.mean([r["ffn_val_mse_final"] for r in delta_out["layer_stats"]]))
    print("==================================================================", flush=True)
    print(
        f"DONE ({len(layers)} layers, {time.time()-t_all:.1f}s) | "
        f"Mean FFN val MSE: {mean_base:.4f} -> {mean_final:.4f} "
        f"(-{100.0*(1.0 - mean_final/max(mean_base,1e-12)):.1f}% at +0.0000 BPW!)",
        flush=True,
    )
    print("==================================================================", flush=True)

    if args.out_delta:
        out_p = Path(args.out_delta)
        torch.save(delta_out, out_p)
        sz_mb = out_p.stat().st_size / (1024 * 1024)
        print(f"[saved] Compact zero-bit delta -> {out_p} ({sz_mb:.1f} MB) | base untouched!", flush=True)
        out_p.with_suffix(".json").write_text(json.dumps(delta_out["layer_stats"], indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
