"""Stage 1a End-to-End Sub-Bit PTQ Benchmark on GPT-2 (124M, 12L, d=768) — Zero Recovery Training!

Tests a comprehensive grid of strictly Tier-0 (zero backprop) methods on WikiText-2 test PPL:
  - FP32 reference
  - 1.00 BPW references: Scalar 1-Bit + LDLQ, E8 240-Roots + LDLQ
  - ~0.75 BPW candidates:
      * Pure Leech-24 Kissing Shell (0.75 BPW) — RTN vs Incoh+LDLQ vs Sequential Drift-Absorb
      * Hybrid Golay-24 (0.50) + Analytical Hessian-SVD Low-Rank (~0.25 BPW) = 0.75 BPW TOTAL!
      * Hybrid Leech-24 MultiShell (s=0.65, ~0.44 BPW) + Low-Rank (~0.31 BPW) = 0.75 BPW TOTAL!
      * Sensitivity-Aware Mixed-BPW (Leech-MS on attn + Golay/Leech on MLP)
  - ~0.50 BPW candidates:
      * Pure Golay-24 (0.50 BPW) + Incoh + Block-24 LDLQ + Sequential
      * Hybrid Leech-24 MultiShell (s=0.60, ~0.35 BPW) + Low-Rank (~0.15 BPW) = 0.50 BPW TOTAL!
"""

from __future__ import annotations

import copy
import json
import os
import sys
import time
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from subbit.eval_llm import eval_perplexity, get_wikitext2_tokens, make_chunks
from subbit.lattices import E8Codebook, Golay24Codebook, Leech24Codebook
from subbit.ptq import quantize_linear_layer


GPT2_LAYER_NAMES = ["attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj"]


@torch.no_grad()
def run_gpt2_ptq(
    base_state: Dict[str, torch.Tensor],
    model: nn.Module,
    calib_chunks: torch.Tensor,
    test_chunks: torch.Tensor,
    device: torch.device,
    codebooks: dict,
    cfg: dict,
    ref_logits: Optional[List[torch.Tensor]] = None,
) -> dict:
    """Quantize all 48 transformer linear layers of GPT-2 sequentially and evaluate WikiText-2 PPL."""
    t0 = time.perf_counter()
    model.load_state_dict(base_state)
    model.to(device).eval()

    # Build initial hidden states entering block 0 (FP embeddings + pos embeddings)
    n_cal = calib_chunks.shape[0]
    bs_cal = 4
    fp_inputs: List[torch.Tensor] = []
    for s in range(0, n_cal, bs_cal):
        ids = calib_chunks[s : s + bs_cal].to(device)
        pos = torch.arange(ids.shape[1], device=device).unsqueeze(0)
        h = model.transformer.wte(ids) + model.transformer.wpe(pos)
        fp_inputs.append(h.cpu())

    q_inputs = [h.clone() for h in fp_inputs]

    total_params = 0
    total_bits = 0.0
    total_lat_bits = 0.0
    total_lr_bits = 0.0
    h_errs = []
    w_errs = []

    use_sequential = cfg.get("sequential", True)
    use_drift_absorb = cfg.get("drift_absorb", False)

    for b_idx, block in enumerate(model.transformer.h):
        named = dict(block.named_modules())

        # Collect FP inputs per sublayer (if drift_absorb is enabled) and quantized-prefix Hessians
        fp_sub_x: Dict[str, List[torch.Tensor]] = {nm: [] for nm in GPT2_LAYER_NAMES}
        if use_drift_absorb:
            fp_next = []
            handles = []
            for nm in GPT2_LAYER_NAMES:
                def _mk(name):
                    def _h(_m, inp, _o):
                        fp_sub_x[name].append(inp[0].detach().cpu())
                    return _h
                handles.append(named[nm].register_forward_hook(_mk(nm)))
            for h_in in fp_inputs:
                out = block(h_in.to(device))
                h_out = out[0] if isinstance(out, tuple) else out
                fp_next.append(h_out.detach().cpu())
            for h in handles:
                h.remove()
            fp_inputs = fp_next

        # Collect quantized-prefix Hessians (and cross-covariance X_fp^T X_q if drift_absorb)
        hessians: Dict[str, torch.Tensor] = {}
        cross_cov: Dict[str, torch.Tensor] = {}
        counts: Dict[str, int] = {nm: 0 for nm in GPT2_LAYER_NAMES}
        cur_batch_idx = [0]
        handles = []
        for nm in GPT2_LAYER_NAMES:
            def _mk_q(name):
                def _h(_m, inp, _o):
                    xq = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                    d = xq.shape[-1]
                    if name not in hessians:
                        hessians[name] = torch.zeros((d, d), device=device, dtype=torch.float32)
                        if use_drift_absorb:
                            cross_cov[name] = torch.zeros((d, d), device=device, dtype=torch.float32)
                    hessians[name].addmm_(xq.T, xq)
                    if use_drift_absorb:
                        xf = fp_sub_x[name][cur_batch_idx[0]].to(device).float().reshape(-1, d)
                        cross_cov[name].addmm_(xf.T, xq)
                    counts[name] += xq.shape[0]
                return _h
            handles.append(named[nm].register_forward_hook(_mk_q(nm)))

        src_in = q_inputs if use_sequential else fp_inputs
        for idx_b, h_in in enumerate(src_in):
            cur_batch_idx[0] = idx_b
            block(h_in.to(device))
        for h in handles:
            h.remove()

        for nm in GPT2_LAYER_NAMES:
            hessians[nm] /= max(counts[nm], 1)
            if use_drift_absorb:
                cross_cov[nm] /= max(counts[nm], 1)

        # Quantize each of the 4 Conv1D matrices in this block
        for l_i, nm in enumerate(GPT2_LAYER_NAMES):
            mod = named[nm]
            # GPT-2 Conv1D weight is [in_features, out_features] -> transpose to [out, in]!
            W = mod.weight.data.T.contiguous()
            H = hessians[nm]

            # Per-layer config overrides (for mixed-BPW experiments)
            layer_cfg = cfg.get("per_layer", {}).get(nm, cfg)
            method = layer_cfg.get("method", cfg["method"])
            n_radii = layer_cfg.get("n_radii", cfg.get("n_radii", 1))
            scale_mult = layer_cfg.get("scale_mult", cfg.get("scale_mult", 0.80))
            lr_rank = layer_cfg.get("lowrank_rank", cfg.get("lowrank_rank", 0))
            lr_bits = layer_cfg.get("lowrank_bits", cfg.get("lowrank_bits", 8))
            alt_iters = layer_cfg.get("alt_iters", cfg.get("alt_iters", 2))

            # Optional closed-form cross-layer drift absorption:
            # W* = argmin ||W* X_q - W X_fp||_F^2 = W (X_fp^T X_q) (X_q^T X_q + lambda I)^{-1}
            W_target = None
            if use_drift_absorb and b_idx > 0:
                n_in = H.shape[0]
                lam = 0.05 * H.diag().mean().clamp(min=1e-6)
                H_reg = H + torch.eye(n_in, device=device) * lam
                # Solve H_reg @ W_star^T = (W @ cross_cov)^T
                rhs = torch.matmul(W.float(), cross_cov[nm]).T
                W_target = torch.linalg.solve(H_reg, rhs).T

            res = quantize_linear_layer(
                W,
                H,
                method=method,
                codebooks=codebooks,
                n_radii=n_radii,
                scale_mult=scale_mult,
                use_incoherence=cfg.get("use_incoherence", True),
                use_ldlq=cfg.get("use_ldlq", True),
                lowrank_rank=lr_rank,
                lowrank_bits=lr_bits,
                alt_iters=alt_iters,
                damp_frac=cfg.get("damp_frac", 0.01),
                seed=42 + b_idx * 100 + l_i * 7,
                W_target_override=W_target,
            )
            mod.weight.data.copy_(res.w_hat.T)

            n_w = W.numel()
            total_params += n_w
            total_bits += res.bpw_total * n_w
            total_lat_bits += res.bpw_lattice * n_w
            total_lr_bits += res.bpw_lowrank * n_w
            h_errs.append(res.hessian_rel_err)
            w_errs.append(res.weight_rel_err)

        # Propagate quantized activations forward to block b_idx + 1
        if use_sequential:
            q_next = []
            for h_in in q_inputs:
                out = block(h_in.to(device))
                h_out = out[0] if isinstance(out, tuple) else out
                q_next.append(h_out.detach().cpu())
            q_inputs = q_next

    elapsed = time.perf_counter() - t0
    ev = eval_perplexity(model, test_chunks, device=device, batch_size=4, ref_logits=ref_logits)

    return {
        "name": cfg["name"],
        "bpw_total": total_bits / total_params,
        "bpw_lat": total_lat_bits / total_params,
        "bpw_lr": total_lr_bits / total_params,
        "ppl": ev["ppl"],
        "nll": ev["nll"],
        "kl": ev.get("kl", 0.0),
        "mean_h_err": sum(h_errs) / len(h_errs),
        "mean_w_err": sum(w_errs) / len(w_errs),
        "time_s": elapsed,
    }


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {dev} ({torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'})")

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained("gpt2", dtype=torch.float32)
    base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Load WikiText-2 train (for calibration Hessians: 64 chunks x 512 = 32,768 tokens) & test (full)
    train_ids = get_wikitext2_tokens(tokenizer, split="train", max_tokens=100_000)
    test_ids = get_wikitext2_tokens(tokenizer, split="test")
    calib_chunks = make_chunks(train_ids, seq_len=512, n_chunks=64)
    test_chunks = make_chunks(test_ids, seq_len=512, n_chunks=64)  # 32,768 test tokens
    print(f"Calib: {calib_chunks.shape}, Test: {test_chunks.shape}")

    # Evaluate FP32 reference + capture reference logits for exact KL divergence
    model.to(dev).eval()
    ref_logits = []
    with torch.no_grad():
        for s in range(0, test_chunks.shape[0], 4):
            batch = test_chunks[s : s + 4].to(dev)
            ref_logits.append(model(batch).logits[:, :-1, :].half().cpu())
    fp_ev = eval_perplexity(model, test_chunks, device=dev, batch_size=4)
    print(f"FP32 Reference: WikiText-2 PPL = {fp_ev['ppl']:.3f} (NLL = {fp_ev['nll']:.4f})")

    codebooks = {
        "golay": Golay24Codebook(device=dev),
        "leech": Leech24Codebook(device=dev),
        "e8": E8Codebook(device=dev),
    }

    # For GPT-2 (768x768, 768x2304, 768x3072, 3072x768):
    # Note: rank r in INT8 costs:
    #   on 768x768:  2*768*r*8 / 768^2   = 0.02083 * r BPW (r=12 -> 0.25 BPW)
    #   on 768x3072: 3840*r*8 / 2359296  = 0.01302 * r BPW (r=19 -> 0.25 BPW)
    # Average across all 4 matrices (~7.08M params/block): r=16 in INT8 ~ 0.228 BPW, r=16 in INT4 ~ 0.114 BPW!
    configs = [
        # --- 1.00 BPW References ---
        {"name": "Scalar 1-Bit + Incoh + LDLQ", "method": "scalar_1bit", "use_incoherence": True, "use_ldlq": True, "sequential": True},
        {"name": "E8 240-Roots + Incoh + LDLQ", "method": "e8_roots", "use_incoherence": True, "use_ldlq": True, "sequential": True},
        # --- 0.75 BPW Pure Lattice Ablation Ladder ---
        {"name": "Leech-24 Kiss (0.75) RTN only", "method": "leech", "use_incoherence": False, "use_ldlq": False, "sequential": False},
        {"name": "Leech-24 Kiss (0.75) + Incoh", "method": "leech", "use_incoherence": True, "use_ldlq": False, "sequential": False},
        {"name": "Leech-24 Kiss (0.75) + Incoh + LDLQ", "method": "leech", "use_incoherence": True, "use_ldlq": True, "sequential": True},
        {"name": "Leech-24 Kiss (0.75) + LDLQ + DriftAbs", "method": "leech", "use_incoherence": True, "use_ldlq": True, "sequential": True, "drift_absorb": True},
        # --- 0.75 BPW Hybrid (Sub-Bit Lattice + Analytical Hessian-SVD Low-Rank!) ---
        {"name": "Golay(0.50) + LR-r16(INT8) [~0.75]", "method": "golay", "lowrank_rank": 16, "lowrank_bits": 8, "alt_iters": 2, "sequential": True},
        {"name": "Golay(0.50) + LR-r32(INT4) [~0.75]", "method": "golay", "lowrank_rank": 32, "lowrank_bits": 4, "alt_iters": 2, "sequential": True},
        {"name": "Golay(0.50) + LR-r32(INT4) + DriftAbs", "method": "golay", "lowrank_rank": 32, "lowrank_bits": 4, "alt_iters": 2, "sequential": True, "drift_absorb": True},
        {"name": "Leech-MS(s=0.65) + LR-r32(INT4) [~0.75]", "method": "leech_ms", "scale_mult": 0.65, "lowrank_rank": 32, "lowrank_bits": 4, "alt_iters": 2, "sequential": True},
        # --- 0.85 - 0.90 BPW (Sub-1-Bit High-Quality Frontier) ---
        {"name": "Leech-24 Kiss(0.75) + LR-r16(INT4) [~0.88]", "method": "leech", "lowrank_rank": 16, "lowrank_bits": 4, "alt_iters": 2, "sequential": True},
        {"name": "Leech-MS(s=0.85) pure [~0.85]", "method": "leech_ms", "scale_mult": 0.85, "sequential": True},
        # --- 0.50 BPW Ultra-Aggressive Frontier ---
        {"name": "Golay-24 Pure (0.50) + Incoh + LDLQ", "method": "golay", "use_incoherence": True, "use_ldlq": True, "sequential": True},
        {"name": "Leech-MS(s=0.62) + LR-r16(INT4) [~0.50]", "method": "leech_ms", "scale_mult": 0.62, "lowrank_rank": 16, "lowrank_bits": 4, "alt_iters": 2, "sequential": True},
    ]

    results = []
    hdr = f"{'Method':<42} {'BPW':>6} {'Lat':>5} {'LR':>5} {'PPL':>8} {'KL':>7} {'H_err':>6} {'W_err':>6} {'Time':>6}"
    print("\n" + "=" * len(hdr))
    print(hdr)
    print("-" * len(hdr))

    for cfg in configs:
        r = run_gpt2_ptq(base_state, model, calib_chunks, test_chunks, dev, codebooks, cfg, ref_logits=ref_logits)
        results.append(r)
        print(
            f"{r['name']:<42} {r['bpw_total']:6.3f} {r['bpw_lat']:5.3f} {r['bpw_lr']:5.3f} "
            f"{r['ppl']:8.2f} {r['kl']:7.3f} {r['mean_h_err']:6.3f} {r['mean_w_err']:6.3f} {r['time_s']:5.1f}s",
            flush=True,
        )

    os.makedirs("D:/quantization/results", exist_ok=True)
    out_path = "D:/quantization/results/gpt2_subbit_ptq.json"
    with open(out_path, "w") as f:
        json.dump({"fp32": fp_ev, "results": results}, f, indent=2)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
