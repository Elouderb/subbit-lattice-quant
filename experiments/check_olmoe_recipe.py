"""Quick 90s verification on cached Layer 1 & 8:
1. 4-tier waterfill (16 G2, 16 Le, 16 G1, 16 P50) vs 2-tier (32 Le, 32 G1) at matched ~0.64 BPW.
2. Full stack (expH + seqRidge25 + Herm + bcd1) + per-expert output gain gamma_e.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.lab_olmoe_layer import CACHE_PT, eval_moe_block, make_waterfill_plan, quantize_moe_layer_fast
from subbit.lattices import Golay24Codebook, Leech24Codebook


@torch.no_grad()
def apply_expert_output_rescale(wg_q, wu_q, wd_q, wg_fp, wu_fp, wd_fp, X_cal_flat, idx_cal, w_cal):
    """Closed-form per-expert scalar gain gamma_e matching FP expert output (64 floats/layer, 0.000003 BPW)."""
    Xf = X_cal_flat.float()
    wd_out = wd_q.clone()
    gammas = []
    for e in range(wg_q.shape[0]):
        tp, kp = torch.where(idx_cal == e)
        if tp.numel() < 16:
            continue
        xe = Xf[tp]
        rw = w_cal[tp, kp].float().unsqueeze(-1)
        y_fp = F.linear(F.silu(F.linear(xe, wg_fp[e])) * F.linear(xe, wu_fp[e]), wd_fp[e]) * rw
        y_q = F.linear(F.silu(F.linear(xe, wg_q[e])) * F.linear(xe, wu_q[e]), wd_q[e]) * rw
        num = (y_fp * y_q).sum().item()
        den = (y_q * y_q).sum().item()
        if den > 1e-10:
            g = float(np.clip(num / den, 0.70, 1.35))
            wd_out[e].mul_(g)
            gammas.append(g)
    return wd_out, float(np.mean(gammas)) if gammas else 1.0


def main():
    device = torch.device("cuda")
    cache = torch.load(CACHE_PT, map_location="cpu", weights_only=False)
    codebooks = {
        "golay": Golay24Codebook(device=device),
        "leech": Leech24Codebook(device=device),
    }

    for l_idx in [1, 8]:
        print(f"\n=== LAYER {l_idx} FINAL RECIPE CHECK (bcd=1) ===", flush=True)
        ld = cache["layers"][l_idx]
        gu = ld["gate_up_proj"].to(device, dtype=torch.float32)
        wd_fp = ld["down_proj"].to(device, dtype=torch.float32)
        wg_fp, wu_fp = gu.chunk(2, dim=1)

        X_cal_flat = ld["X_cal"].reshape(-1, 2048).to(device)
        X_test_3d = ld["X_test"].to(device)
        idx_cal = ld["idx_cal"].to(device, dtype=torch.long)
        w_cal = ld["w_cal"].to(device, dtype=torch.float32)
        idx_test = ld["idx_test"].to(device, dtype=torch.long)
        w_test = ld["w_test"].to(device, dtype=torch.float32)
        Y_ref, _ = eval_moe_block(X_test_3d, idx_test, w_test, wg_fp, wu_fp, wd_fp)

        traffic = np.zeros(64, dtype=np.float64)
        for e in range(64):
            tp, kp = torch.where(idx_cal == e)
            if tp.numel() > 0:
                traffic[e] = float((w_cal[tp, kp] ** 2).sum().item())

        plans = [
            ("M63_2tier_32Le_32G1", (0, 32, 32, 0)),
            ("M63_4tier_16G2_16Le_16G1_16P50", (16, 16, 16, 16)),
            ("G50_3tier_16Le_32G1_16P50", (0, 16, 32, 16)),
            ("L75_3tier_16G2_32Le_16G1", (16, 32, 16, 0)),
        ]
        for name, counts in plans:
            ts = time.time()
            m_plan, p_plan = make_waterfill_plan(traffic, counts)
            wg_q, wu_q, wd_q, qinfo = quantize_moe_layer_fast(
                wg_fp, wu_fp, wd_fp, X_cal_flat, idx_cal, w_cal, codebooks,
                expert_methods=m_plan, prune_fracs=p_plan,
                use_expert_hessian=True, use_seq_down_ridge=True, ridge_lam_frac=0.25,
                use_hermitian_tie=True, bcd_sweeps=1,
            )
            _, m_raw = eval_moe_block(X_test_3d, idx_test, w_test, wg_q, wu_q, wd_q, Y_ref=Y_ref)
            wd_rs, g_mean = apply_expert_output_rescale(wg_q, wu_q, wd_q, wg_fp, wu_fp, wd_fp, X_cal_flat, idx_cal, w_cal)
            _, m_rs = eval_moe_block(X_test_3d, idx_test, w_test, wg_q, wu_q, wd_rs, Y_ref=Y_ref)
            dt = time.time() - ts
            print(
                f"  {name:31s} | BPW={qinfo['bpw_experts']:.4f} | "
                f"RAW: RelNoB={m_raw['rel_nobos']:.4f} CosTk={m_raw['cos_tok']:.4f} | "
                f"RESC(g={g_mean:.3f}): RelNoB={m_rs['rel_nobos']:.4f} CosTk={m_rs['cos_tok']:.4f} | {dt:.1f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
