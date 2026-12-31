"""Step 3: Fast Single-Layer MoE Sub-Bit Compression Lab on OLMoE-1B-7B-0924 (Layer 1 & Layer 8).

Optimizations:
  - Stacks W_gate and W_up into [2*h_e, 2048] whenever m_g == m_u (exact same H_in -> 2x faster, better GPU saturation).
  - Caches Layer 1 & 8 calib/test inputs & FP weights to disk for instant re-runs.
  - Reports BOTH global RelErr/CosFlat AND per-token CosTok / RelErr_noBOS (so high-norm sink tokens cannot mask content quality!).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from subbit.eval_llm import get_wikitext2_tokens, make_chunks
from subbit.lattices import Golay24Codebook, Leech24Codebook
from subbit.ptq import quantize_linear_layer

BASE_JSON = Path(__file__).resolve().parents[1] / "results" / "olmoe_fp_baseline.json"
CACHE_PT = Path(__file__).resolve().parents[1] / "results" / "olmoe_l1_l8_cache.pt"
OUT_JSON = Path(__file__).resolve().parents[1] / "results" / "olmoe_layer_lab.json"


@torch.no_grad()
def build_or_load_cache(device: torch.device) -> dict:
    if CACHE_PT.exists():
        print(f"[1/2] Loading cached Layer 1 & 8 tensors from {CACHE_PT}...", flush=True)
        return torch.load(CACHE_PT, map_location="cpu", weights_only=False)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = json.loads(BASE_JSON.read_text())
    snap_dir = base["snapshot_dir"]
    print("[1/2] Loading OLMoE-1B-7B-0924 & caching Layer 1 + Layer 8 calib/test activations & weights...", flush=True)
    tok = AutoTokenizer.from_pretrained(snap_dir)
    model = AutoModelForCausalLM.from_pretrained(
        snap_dir, dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True
    )
    top_k = getattr(model.config, "num_experts_per_tok", 8)
    norm_topk = getattr(model.config, "norm_topk_prob", False)

    cal_chunks = make_chunks(get_wikitext2_tokens(tok, split="train", max_tokens=200_000), seq_len=512, n_chunks=32)
    test_chunks = make_chunks(get_wikitext2_tokens(tok, split="test", max_tokens=200_000), seq_len=512, n_chunks=16)

    def _collect(chunks: torch.Tensor, target_layers: List[int]):
        backbone = model.model
        n_chunks, seq_len = chunks.shape
        backbone.embed_tokens.to(device)
        backbone.rotary_emb.to(device)
        pos_ids = torch.arange(seq_len, device=device).unsqueeze(0)
        cos_sin_cache = None
        hidden_cpu = []
        for s in range(0, n_chunks, 4):
            b = chunks[s : s + 4].to(device)
            h = backbone.embed_tokens(b)
            if cos_sin_cache is None:
                cos_sin_cache = backbone.rotary_emb(h, pos_ids.expand(b.shape[0], -1))
            hidden_cpu.append(h.cpu())
        backbone.embed_tokens.to("cpu")
        torch.cuda.empty_cache()

        captured = {l: [] for l in target_layers}
        for l_idx in range(max(target_layers) + 1):
            layer = backbone.layers[l_idx]
            layer.to(device)
            h_hook = None
            if l_idx in captured:
                def _cap(_m, inp, _out):
                    captured[l_idx].append(inp[0].detach().cpu())  # [B, T, 2048]
                h_hook = layer.mlp.register_forward_hook(_cap)

            new_h = []
            for h_c in hidden_cpu:
                h_g = h_c.to(device)
                bs = h_g.shape[0]
                pe = (cos_sin_cache[0][:bs], cos_sin_cache[1][:bs])
                out = layer(h_g, position_ids=pos_ids.expand(bs, -1), position_embeddings=pe, use_cache=False)
                new_h.append((out[0] if isinstance(out, tuple) else out).cpu())
            if h_hook is not None:
                h_hook.remove()
            layer.to("cpu")
            hidden_cpu = new_h
            torch.cuda.empty_cache()

        backbone.rotary_emb.to("cpu")
        return {l: torch.cat(v, dim=0) for l, v in captured.items()}  # [N_chunks, 512, 2048]

    t0 = time.time()
    X_cal = _collect(cal_chunks, [1, 8])
    X_test = _collect(test_chunks, [1, 8])

    cache = {"top_k": top_k, "norm_topk": norm_topk, "layers": {}}
    for l_idx in [1, 8]:
        layer = model.model.layers[l_idx]
        gate = layer.mlp.gate.to(device)
        xc_flat = X_cal[l_idx].reshape(-1, 2048).to(device)
        xt_flat = X_test[l_idx].reshape(-1, 2048).to(device)
        _, wc, ic = gate(xc_flat)
        _, wt, it = gate(xt_flat)
        gate.to("cpu")
        cache["layers"][l_idx] = {
            "X_cal": X_cal[l_idx],          # [32, 512, 2048] bf16
            "X_test": X_test[l_idx],        # [16, 512, 2048] bf16
            "idx_cal": ic.cpu().to(torch.int16),
            "w_cal": wc.cpu().to(torch.float16),
            "idx_test": it.cpu().to(torch.int16),
            "w_test": wt.cpu().to(torch.float16),
            "gate_up_proj": layer.mlp.experts.gate_up_proj.detach().cpu(),
            "down_proj": layer.mlp.experts.down_proj.detach().cpu(),
        }
    torch.save(cache, CACHE_PT)
    print(f"  Cached Layer 1 & 8 in {time.time()-t0:.1f}s -> {CACHE_PT}", flush=True)
    return cache


@torch.no_grad()
def eval_moe_block(
    X_test_3d: torch.Tensor,  # [N_chunks, 512, 2048]
    topk_idx: torch.Tensor,   # [N_tok, 8]
    topk_w: torch.Tensor,     # [N_tok, 8]
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    Y_ref: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    N_ch, T, D = X_test_3d.shape
    Xf = X_test_3d.reshape(-1, D).float()
    N = Xf.shape[0]
    E = wg.shape[0]
    Y = torch.zeros((N, D), device=Xf.device, dtype=torch.float32)

    for e in range(E):
        tok_pos, k_pos = torch.where(topk_idx == e)
        if tok_pos.numel() == 0:
            continue
        xe = Xf[tok_pos]
        z = F.silu(F.linear(xe, wg[e])) * F.linear(xe, wu[e])
        ye = F.linear(z, wd[e]) * topk_w[tok_pos, k_pos].unsqueeze(-1)
        Y.index_add_(0, tok_pos, ye)

    metrics = {}
    if Y_ref is not None:
        diff = Y - Y_ref
        rel_err = float(diff.norm().item() / max(Y_ref.norm().item(), 1e-12))
        cos_flat = float(F.cosine_similarity(Y.reshape(-1), Y_ref.reshape(-1), dim=0).item())

        # Content-only (exclude pos 0 of each chunk, and also per-token mean cosine!)
        Y_3d = Y.view(N_ch, T, D)[:, 1:, :].reshape(-1, D)
        Yr_3d = Y_ref.view(N_ch, T, D)[:, 1:, :].reshape(-1, D)
        rel_nobos = float((Y_3d - Yr_3d).norm().item() / max(Yr_3d.norm().item(), 1e-12))
        cos_tok = float(F.cosine_similarity(Y_3d, Yr_3d, dim=-1).mean().item())
        metrics = {
            "rel_err": rel_err,
            "rel_nobos": rel_nobos,
            "mse_nobos": rel_nobos ** 2,
            "cos_flat": cos_flat,
            "cos_tok": cos_tok,
        }
    return Y, metrics


@torch.no_grad()
def quantize_moe_layer_fast(
    wg_fp: torch.Tensor,
    wu_fp: torch.Tensor,
    wd_fp: torch.Tensor,
    X_cal_flat: torch.Tensor,
    idx_cal: torch.Tensor,
    w_cal: torch.Tensor,
    codebooks: dict,
    *,
    expert_methods: List[Tuple[str, str, str]],
    prune_fracs: Optional[List[float]] = None,
    use_expert_hessian: bool = True,
    shrink_n0: float = 256.0,
    use_seq_down_ridge: bool = False,
    ridge_lam_frac: float = 0.25,
    use_hermitian_tie: bool = False,
    herm_min_gain: float = 0.03,
    bcd_sweeps: int = 2,
    outlier_thresh: float = 100.0,
    max_outliers: int = 8,
    seed_base: int = 1000,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
    E, H_dim, D_dim = wg_fp.shape
    device = wg_fp.device
    Xf = X_cal_flat.float()
    H_shared = torch.matmul(Xf.T, Xf) / max(Xf.shape[0], 1)

    wg_q = torch.empty_like(wg_fp)
    wu_q = torch.empty_like(wu_fp)
    wd_q = torch.empty_like(wd_fp)

    total_bits = 0.0
    total_weights = E * (3 * H_dim * D_dim)
    herm_applied = 0

    for e in range(E):
        tok_pos, k_pos = torch.where(idx_cal == e)
        n_e = int(tok_pos.numel())
        m_g, m_u, m_d = expert_methods[e]
        p_frac = 0.0 if prune_fracs is None else prune_fracs[e]

        if n_e > 0:
            xe = Xf[tok_pos]
            rw = w_cal[tok_pos, k_pos].float()
            w_sum = (rw * rw).sum().clamp(min=1e-12)
            xe_w = xe * rw.unsqueeze(-1)
            H_e = torch.matmul(xe_w.T, xe_w) / w_sum
        else:
            xe = None
            rw = None
            H_e = H_shared

        if use_expert_hessian and n_e > 0:
            beta = shrink_n0 / (n_e + shrink_n0)
            H_in = (1.0 - beta) * H_e + beta * H_shared
        else:
            H_in = H_shared

        active_idx = None
        Wg_e, Wu_e, Wd_e = wg_fp[e], wu_fp[e], wd_fp[e]
        if p_frac > 0.0:
            k_keep = max(24, (int(round(H_dim * (1.0 - p_frac))) // 24) * 24)
            if xe is not None and n_e >= 8:
                z_fp = F.silu(F.linear(xe, Wg_e)) * F.linear(xe, Wu_e)
                score = (Wd_e * Wd_e).sum(dim=0) * ((z_fp * rw.unsqueeze(-1)) ** 2).mean(dim=0)
            else:
                score = (Wd_e * Wd_e).sum(dim=0) * ((Wg_e * Wg_e).sum(dim=1) + (Wu_e * Wu_e).sum(dim=1))
            active_idx = torch.topk(score, k=k_keep, largest=True).indices.sort().values
            Wg_e, Wu_e, Wd_e = Wg_e[active_idx], Wu_e[active_idx], Wd_e[:, active_idx]

        # Stack gate & up when same method -> 2x faster & identical H_in!
        if m_g == m_u:
            W_gu = torch.cat([Wg_e, Wu_e], dim=0)
            res_gu = quantize_linear_layer(
                W_gu, H_in, method=m_g, codebooks=codebooks,
                use_incoherence=True, use_ldlq=True, bcd_sweeps=bcd_sweeps,
                damp_frac=0.10, outlier_thresh=outlier_thresh, max_outliers=max_outliers,
                seed=seed_base + e * 10 + 1,
            )
            Wg_hat, Wu_hat = res_gu.w_hat.chunk(2, dim=0)
            total_bits += res_gu.bpw_total * W_gu.numel()
        else:
            res_g = quantize_linear_layer(
                Wg_e, H_in, method=m_g, codebooks=codebooks,
                use_incoherence=True, use_ldlq=True, bcd_sweeps=bcd_sweeps,
                damp_frac=0.10, outlier_thresh=outlier_thresh, max_outliers=max_outliers,
                seed=seed_base + e * 10 + 1,
            )
            res_u = quantize_linear_layer(
                Wu_e, H_in, method=m_u, codebooks=codebooks,
                use_incoherence=True, use_ldlq=True, bcd_sweeps=bcd_sweeps,
                damp_frac=0.10, outlier_thresh=outlier_thresh, max_outliers=max_outliers,
                seed=seed_base + e * 10 + 2,
            )
            Wg_hat, Wu_hat = res_g.w_hat, res_u.w_hat
            total_bits += res_g.bpw_total * Wg_e.numel() + res_u.bpw_total * Wu_e.numel()

        # Sequential quantized-hidden Hessian for W_down
        Wd_target = Wd_e
        if xe is not None and n_e >= 8:
            z_hat = F.silu(F.linear(xe, Wg_hat)) * F.linear(xe, Wu_hat)
            zh_w = z_hat * rw.unsqueeze(-1)
            w_sum = (rw * rw).sum().clamp(min=1e-12)
            H_down = torch.matmul(zh_w.T, zh_w) / w_sum

            if use_seq_down_ridge:
                z_fp_full = F.silu(F.linear(xe, wg_fp[e])) * F.linear(xe, wu_fp[e])
                Y_w = F.linear(z_fp_full, wd_fp[e]) * rw.unsqueeze(-1)
                C_yz = torch.matmul(Y_w.T, zh_w) / w_sum
                h_med = float(H_down.diag().median().item())
                lam = max(ridge_lam_frac * h_med, 1e-5) * (1.0 + 512.0 / max(n_e, 1))
                A = H_down + lam * torch.eye(H_down.shape[0], device=device)
                Wd_target = torch.linalg.solve(A, (C_yz + lam * Wd_e).T).T
        else:
            H_down = torch.eye(Wd_e.shape[1], device=device)

        # Optional Hermitian-Tie: d_k = alpha_k * u_hat_k + delta_k
        alpha_tie = None
        if use_hermitian_tie:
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
            wg_q[e], wu_q[e], wd_q[e] = Wg_hat, Wu_hat, Wd_hat
        else:
            wg_q[e].zero_(); wu_q[e].zero_(); wd_q[e].zero_()
            wg_q[e, active_idx] = Wg_hat
            wu_q[e, active_idx] = Wu_hat
            wd_q[e, :, active_idx] = Wd_hat

    return wg_q, wu_q, wd_q, {"bpw_experts": total_bits / total_weights, "herm_applied": herm_applied}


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


def main():
    device = torch.device("cuda")
    cache = build_or_load_cache(device)

    codebooks = {
        "golay": Golay24Codebook(device=device),
        "leech": Leech24Codebook(device=device),
    }

    all_results = {}
    for l_idx in [1, 8]:
        print(f"\n================ LAYER {l_idx} MoE COMPRESSION LAB ================", flush=True)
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

        if l_idx == 1:
            configs = [
                ("L75_expH_bcd1", make_waterfill_plan(traffic, (0, 64, 0, 0)), dict(bcd_sweeps=1, use_expert_hessian=True, use_hermitian_tie=False)),
                ("L75_expH_bcd2", make_waterfill_plan(traffic, (0, 64, 0, 0)), dict(bcd_sweeps=2, use_expert_hessian=True, use_hermitian_tie=False)),
                ("L75_expH_Herm", make_waterfill_plan(traffic, (0, 64, 0, 0)), dict(bcd_sweeps=2, use_expert_hessian=True, use_hermitian_tie=True)),
                ("L75_expH_seqRidge25", make_waterfill_plan(traffic, (0, 64, 0, 0)), dict(bcd_sweeps=2, use_expert_hessian=True, use_seq_down_ridge=True, ridge_lam_frac=0.25, use_hermitian_tie=True)),
                ("L75_wf_16G2_32Le_16G1", make_waterfill_plan(traffic, (16, 32, 16, 0)), dict(bcd_sweeps=2, use_expert_hessian=True, use_hermitian_tie=True)),
                ("M63_wf_32Le_32G1", make_waterfill_plan(traffic, (0, 32, 32, 0)), dict(bcd_sweeps=2, use_expert_hessian=True, use_hermitian_tie=True)),
                ("M58_asym_GLe_UG1_DG1", ([("leech", "golay", "golay")] * 64, [0.0] * 64), dict(bcd_sweeps=2, use_expert_hessian=True, use_hermitian_tie=True)),
                ("G50_expH_Herm", make_waterfill_plan(traffic, (0, 0, 64, 0)), dict(bcd_sweeps=2, use_expert_hessian=True, use_hermitian_tie=True)),
                ("G50_wf_16Le_32G1_16P50", make_waterfill_plan(traffic, (0, 16, 32, 16)), dict(bcd_sweeps=2, use_expert_hessian=True, use_hermitian_tie=True)),
            ]
        else:
            configs = [
                ("L75_sharedH_bcd2", make_waterfill_plan(traffic, (0, 64, 0, 0)), dict(bcd_sweeps=2, use_expert_hessian=False, use_hermitian_tie=False)),
                ("L75_expH_bcd2", make_waterfill_plan(traffic, (0, 64, 0, 0)), dict(bcd_sweeps=2, use_expert_hessian=True, use_hermitian_tie=False)),
                ("L75_wf_16G2_32Le_16G1", make_waterfill_plan(traffic, (16, 32, 16, 0)), dict(bcd_sweeps=2, use_expert_hessian=True, use_hermitian_tie=True)),
                ("M63_wf_32Le_32G1", make_waterfill_plan(traffic, (0, 32, 32, 0)), dict(bcd_sweeps=2, use_expert_hessian=True, use_hermitian_tie=True)),
                ("G50_expH", make_waterfill_plan(traffic, (0, 0, 64, 0)), dict(bcd_sweeps=2, use_expert_hessian=True, use_hermitian_tie=False)),
                ("G50_wf_16Le_32G1_16P50", make_waterfill_plan(traffic, (0, 16, 32, 16)), dict(bcd_sweeps=2, use_expert_hessian=True, use_hermitian_tie=False)),
            ]

        layer_recs = []
        print(f"  {'Config':26s} | {'BPW_exp':7s} | {'RelAll':6s} | {'RelNoB':6s} | {'MSENoB':6s} | {'CosFl':6s} | {'CosTk':6s} | {'Hm':2s} | {'Time':5s}", flush=True)
        for name, (m_plan, p_plan), kw in configs:
            ts = time.time()
            wg_q, wu_q, wd_q, qinfo = quantize_moe_layer_fast(
                wg_fp, wu_fp, wd_fp, X_cal_flat, idx_cal, w_cal, codebooks,
                expert_methods=m_plan, prune_fracs=p_plan, **kw
            )
            _, metrics = eval_moe_block(X_test_3d, idx_test, w_test, wg_q, wu_q, wd_q, Y_ref=Y_ref)
            dt = time.time() - ts
            rec = {"name": name, **qinfo, **metrics, "sec": round(dt, 2)}
            layer_recs.append(rec)
            print(
                f"  {name:26s} | {rec['bpw_experts']:7.4f} | {rec['rel_err']:6.4f} | "
                f"{rec['rel_nobos']:6.4f} | {rec['mse_nobos']:6.4f} | {rec['cos_flat']:6.4f} | "
                f"{rec['cos_tok']:6.4f} | {rec['herm_applied']:2d} | {dt:4.1f}s",
                flush=True,
            )
            del wg_q, wu_q, wd_q
        all_results[f"layer_{l_idx}"] = layer_recs
        del gu, wd_fp, wg_fp, wu_fp, X_cal_flat, X_test_3d, Y_ref
        torch.cuda.empty_cache()

    OUT_JSON.write_text(json.dumps(all_results, indent=2))
    print(f"\nSaved Layer Lab results to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
