"""Step 2: Deep Structural Profile of OLMoE-1B-7B-0924.

Measures:
  1. Exact OlmoeExperts.forward slicing (gate vs up order).
  2. Intra-expert Hermitian coupling (Sym% of W_down W_up, cos(u_k, d_k), cos(g_k, u_k)) across all 16 layers.
  3. Cross-expert redundancy:
     - Naive mean R^2 & Expert-mode SVD variance explained (r = 1, 2, 4, 8, 16, 32) on Layers 0, 4, 8, 12, 15.
     - Shared 2048D input/output subspace spectrum.
     - Exact Hungarian neuron-permutation alignment across all 64 experts on Layer 8 (0 inference bits!).
  4. Calibration activation profile (WikiText-2 train, 32x512 = 16,384 tok):
     - Routing frequency skew & train-vs-test correlation across all 16 layers.
     - Massive activation outlier ratios (max/median H_diag).
     - Expert-specific vs layer-shared input Hessian specialization (effective rank & cosine similarity).
"""

from __future__ import annotations

import inspect
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from subbit.eval_llm import get_wikitext2_tokens, make_chunks

MODEL_ID = "allenai/OLMoE-1B-7B-0924"
BASE_JSON = Path(__file__).resolve().parents[1] / "results" / "olmoe_fp_baseline.json"
OUT_JSON = Path(__file__).resolve().parents[1] / "results" / "olmoe_structure_profile.json"


def split_gate_up(gate_up_proj: torch.Tensor):
    """Return (W_gate, W_up) each [E, 1024, 2048] assuming chunk(2, dim=1)."""
    return gate_up_proj.chunk(2, dim=1)


@torch.no_grad()
def analyze_intra_expert_hermitian(model, device: torch.device):
    """Compute Sym% of W_down W_up and neuron cosines across all 16 layers."""
    results = []
    for l_idx, layer in enumerate(model.model.layers):
        gu = layer.mlp.experts.gate_up_proj.detach().to(device, dtype=torch.float32)  # [64, 2048, 2048]
        wd = layer.mlp.experts.down_proj.detach().to(device, dtype=torch.float32)     # [64, 2048, 1024]
        wg, wu = split_gate_up(gu)  # each [64, 1024, 2048]

        # M_e = W_down_e @ W_up_e -> [64, 2048, 2048]
        # Compute Sym% = ||(M + M^T)/2||_F^2 / ||M||_F^2 = 0.5 + 0.5 * <M, M^T> / ||M||_F^2
        # Process in chunks of 16 experts to stay well within 8 GB VRAM
        sym_fracs = []
        for s in range(0, 64, 16):
            M = torch.bmm(wd[s : s + 16], wu[s : s + 16])  # [16, 2048, 2048]
            norm2 = (M * M).sum(dim=(1, 2)).clamp(min=1e-12)
            tr_m2 = (M * M.transpose(1, 2)).sum(dim=(1, 2))
            sym = 0.5 * (1.0 + tr_m2 / norm2)
            sym_fracs.append(sym.cpu())
        sym_all = torch.cat(sym_fracs)  # [64]

        # Neuron-level cosines: u_{e,k} is wu[e, k, :], d_{e,k} is wd[e, :, k]
        u_n = F.normalize(wu, dim=-1)                   # [64, 1024, 2048]
        d_n = F.normalize(wd.transpose(1, 2), dim=-1)   # [64, 1024, 2048]
        g_n = F.normalize(wg, dim=-1)                   # [64, 1024, 2048]

        cos_ud = (u_n * d_n).sum(dim=-1)  # [64, 1024]
        cos_gu = (g_n * u_n).sum(dim=-1)
        cos_gd = (g_n * d_n).sum(dim=-1)

        rec = {
            "layer": l_idx,
            "sym_mean": float(sym_all.mean().item()),
            "sym_min": float(sym_all.min().item()),
            "sym_max": float(sym_all.max().item()),
            "cos_ud_mean": float(cos_ud.mean().item()),
            "cos_ud_p90": float(torch.quantile(cos_ud.reshape(-1), 0.90).item()),
            "cos_gu_mean": float(cos_gu.mean().item()),
            "cos_gd_mean": float(cos_gd.mean().item()),
        }
        results.append(rec)
        del gu, wd, wg, wu, u_n, d_n, g_n
    torch.cuda.empty_cache()
    return results


@torch.no_grad()
def analyze_cross_expert_svd(model, layers_to_check, device: torch.device):
    """Measure unaligned cross-expert mean R^2, expert-mode SVD spectrum, and shared input/output subspaces."""
    out = {}
    for l_idx in layers_to_check:
        layer = model.model.layers[l_idx]
        gu = layer.mlp.experts.gate_up_proj.detach().to(device, dtype=torch.float32)
        wd = layer.mlp.experts.down_proj.detach().to(device, dtype=torch.float32)
        wg, wu = split_gate_up(gu)

        layer_res = {}
        for name, W in [("gate", wg), ("up", wu), ("down", wd)]:
            E = W.shape[0]
            flat = W.reshape(E, -1)  # [64, D]
            tot_e = float((flat * flat).sum().item())
            mean_w = flat.mean(dim=0, keepdim=True)
            mean_r2 = 1.0 - float(((flat - mean_w) ** 2).sum().item()) / max(tot_e, 1e-12)

            # 64 x 64 Gram matrix -> exact singular values of [64, D]
            G = torch.matmul(flat, flat.T)  # [64, 64]
            eigvals = torch.linalg.eigvalsh(G).flip(0).clamp(min=0.0)
            cum_var = (eigvals.cumsum(0) / eigvals.sum().clamp(min=1e-12)).cpu().tolist()

            # Shared 2048D column/row subspace spectrum
            if name in ("gate", "up"):
                # Input dim = 2048: S_in = sum_e W_e^T W_e [2048, 2048]
                S_2048 = torch.einsum("ekd,ekf->df", W, W)
            else:
                # Output dim = 2048: S_out = sum_e W_e W_e^T [2048, 2048]
                S_2048 = torch.einsum("edk,efk->df", W, W)
            ev2048 = torch.linalg.eigvalsh(S_2048).flip(0).clamp(min=0.0)
            cv2048 = (ev2048.cumsum(0) / ev2048.sum().clamp(min=1e-12)).cpu()

            layer_res[name] = {
                "mean_r2": mean_r2,
                "exp_svd_r1": cum_var[0],
                "exp_svd_r4": cum_var[3],
                "exp_svd_r8": cum_var[7],
                "exp_svd_r16": cum_var[15],
                "exp_svd_r32": cum_var[31],
                "subspace2048_r256": float(cv2048[255].item()),
                "subspace2048_r512": float(cv2048[511].item()),
                "subspace2048_r1024": float(cv2048[1023].item()),
            }
        out[str(l_idx)] = layer_res
        del gu, wd, wg, wu
    torch.cuda.empty_cache()
    return out


@torch.no_grad()
def analyze_hungarian_neuron_alignment(model, layer_idx: int, device: torch.device, n_iters: int = 2):
    """Align all 64 experts' 1024 hidden neurons via exact Hungarian matching (0 extra inference bits!)."""
    t0 = time.time()
    layer = model.model.layers[layer_idx]
    gu = layer.mlp.experts.gate_up_proj.detach().to(device, dtype=torch.float32)
    wd = layer.mlp.experts.down_proj.detach().to(device, dtype=torch.float32)
    wg, wu = split_gate_up(gu)  # [64, 1024, 2048], wd: [64, 2048, 1024]

    # Build joint neuron signature [64, 1024, 6144] (preserving relative norms across g/u/d)
    # Normalize each neuron triple as a unit vector so Hungarian maximizes cosine similarity
    sigs = torch.cat([wg, wu, wd.transpose(1, 2)], dim=-1)  # [64, 1024, 6144]
    sigs_n = F.normalize(sigs, dim=-1)

    E, H, _ = sigs.shape
    # Initialize template with expert 0
    template = sigs_n[0].clone()  # [1024, 6144]
    perms = torch.arange(H, device="cpu").unsqueeze(0).repeat(E, 1)  # [64, 1024]

    for it in range(n_iters):
        aligned_sum = torch.zeros_like(template)
        cos_means = []
        for e in range(E):
            # Similarity matrix S[i, j] = <template_i, neuron_{e,j}>
            S = torch.matmul(template, sigs_n[e].T).cpu().numpy()  # [1024, 1024]
            row_ind, col_ind = linear_sum_assignment(-S)
            perms[e] = torch.from_numpy(col_ind)
            cos_means.append(float(S[row_ind, col_ind].mean()))
            aligned_sum.add_(sigs_n[e, col_ind])
        template = F.normalize(aligned_sum, dim=-1)
        print(
            f"  [Hungarian L{layer_idx} iter {it+1}] mean matched neuron cos = {np.mean(cos_means):.4f} "
            f"({time.time()-t0:.1f}s)",
            flush=True,
        )

    # Apply permutations to wg, wu, wd and re-measure cross-expert mean R^2 & SVD!
    idx_g = perms.to(device).unsqueeze(-1).expand(E, H, wg.shape[-1])
    wg_a = torch.gather(wg, 1, idx_g)
    wu_a = torch.gather(wu, 1, idx_g)
    idx_d = perms.to(device).unsqueeze(1).expand(E, wd.shape[1], H)
    wd_a = torch.gather(wd, 2, idx_d)

    aligned_res = {}
    for name, W in [("gate", wg_a), ("up", wu_a), ("down", wd_a)]:
        flat = W.reshape(E, -1)
        tot_e = float((flat * flat).sum().item())
        mean_w = flat.mean(dim=0, keepdim=True)
        mean_r2 = 1.0 - float(((flat - mean_w) ** 2).sum().item()) / max(tot_e, 1e-12)
        G = torch.matmul(flat, flat.T)
        ev = torch.linalg.eigvalsh(G).flip(0).clamp(min=0.0)
        cv = (ev.cumsum(0) / ev.sum().clamp(min=1e-12)).cpu().tolist()
        aligned_res[name] = {
            "aligned_mean_r2": mean_r2,
            "aligned_svd_r1": cv[0],
            "aligned_svd_r4": cv[3],
            "aligned_svd_r8": cv[7],
            "aligned_svd_r16": cv[15],
        }
    del gu, wd, wg, wu, sigs, sigs_n, wg_a, wu_a, wd_a
    torch.cuda.empty_cache()
    return aligned_res


@torch.no_grad()
def profile_calibration_activations(model, chunks: torch.Tensor, device: torch.device, batch_size: int = 4):
    """Stream 16 layers on calibration tokens to measure routing skew, outlier spikes, and Layer-8 expert Hessians."""
    model.eval()
    backbone = model.model
    layers = backbone.layers
    n_chunks, seq_len = chunks.shape
    n_exp = model.config.num_experts
    top_k = model.config.num_experts_per_tok

    backbone.embed_tokens.to(device)
    backbone.rotary_emb.to(device)
    pos_ids = torch.arange(seq_len, device=device).unsqueeze(0)
    cos_sin_cache = None
    hidden_cpu = []
    for s in range(0, n_chunks, batch_size):
        b = chunks[s : s + batch_size].to(device)
        h = backbone.embed_tokens(b)
        if cos_sin_cache is None:
            cos_sin_cache = backbone.rotary_emb(h, pos_ids.expand(b.shape[0], -1))
        hidden_cpu.append(h.cpu())
    backbone.embed_tokens.to("cpu")
    torch.cuda.empty_cache()

    calib_router_counts = []
    outlier_stats = []
    l8_hessian_profile = {}

    for l_idx, layer in enumerate(layers):
        layer.to(device)
        exp_hits = torch.zeros(n_exp, dtype=torch.long)

        # Track H_diag (mean x^2) on attn_in, o_proj_in, moe_in
        h_diag = {}
        h_cnt = {}

        def make_diag_hook(key: str):
            def _h(_m, inp, _out):
                x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                sq = (x * x).sum(dim=0)
                if key not in h_diag:
                    h_diag[key] = sq.clone()
                    h_cnt[key] = x.shape[0]
                else:
                    h_diag[key].add_(sq)
                    h_cnt[key] += x.shape[0]
            return _h

        # On Layer 8, also collect exact layer-shared H_moe [2048, 2048] and per-expert H_e for 8 experts
        # spanning hottest to coldest, plus down_proj input diag stats!
        l8_H_shared = torch.zeros((2048, 2048), device=device, dtype=torch.float32) if l_idx == 8 else None
        l8_tok_total = 0
        l8_H_exp = {}
        l8_exp_tok = {}
        probe_exps = [0, 1, 2, 3, 4, 5, 6, 7]
        if l_idx == 8:
            for e in probe_exps:
                l8_H_exp[e] = torch.zeros((2048, 2048), device=device, dtype=torch.float32)
                l8_exp_tok[e] = 0
            l8_down_max_ratio = []

        def _gate_hook(_m, inp, out):
            nonlocal l8_tok_total
            logits = out[0] if isinstance(out, tuple) else out
            flat_l = logits.detach().float().reshape(-1, logits.shape[-1])
            _, topk_idx = torch.topk(flat_l, k=top_k, dim=-1)
            bc = torch.bincount(topk_idx.reshape(-1).cpu(), minlength=n_exp)
            exp_hits.add_(bc)

            if l_idx == 8:
                x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])  # [N, 2048]
                l8_H_shared.addmm_(x.T, x)
                l8_tok_total += x.shape[0]
                for e in probe_exps:
                    mask = (topk_idx == e).any(dim=-1)
                    if mask.any():
                        xe = x[mask]
                        l8_H_exp[e].addmm_(xe.T, xe)
                        l8_exp_tok[e] += xe.shape[0]

        handles = [
            layer.self_attn.q_proj.register_forward_hook(make_diag_hook("attn_in")),
            layer.self_attn.o_proj.register_forward_hook(make_diag_hook("o_in")),
            layer.mlp.gate.register_forward_hook(make_diag_hook("moe_in")),
            layer.mlp.gate.register_forward_hook(_gate_hook),
        ]

        new_hidden_cpu = []
        for h_c in hidden_cpu:
            h_g = h_c.to(device)
            bs = h_g.shape[0]
            pe = (cos_sin_cache[0][:bs], cos_sin_cache[1][:bs])
            out = layer(
                h_g,
                position_ids=pos_ids.expand(bs, -1),
                position_embeddings=pe,
                use_cache=False,
            )
            h_out = out[0] if isinstance(out, tuple) else out
            new_hidden_cpu.append(h_out.cpu())

        for h in handles:
            h.remove()

        # Outlier ratios
        ostat = {"layer": l_idx}
        for key in ("attn_in", "o_in", "moe_in"):
            d = h_diag[key] / max(h_cnt[key], 1)
            med = float(d.median().item())
            mx = float(d.max().item())
            top5 = torch.topk(d, k=5).values.cpu().tolist()
            ostat[f"{key}_max_over_med"] = mx / max(med, 1e-12)
            ostat[f"{key}_top1"] = top5[0]
        outlier_stats.append(ostat)
        calib_router_counts.append(exp_hits.tolist())

        if l_idx == 8:
            H_sh = l8_H_shared / max(l8_tok_total, 1)
            ev_sh = torch.linalg.eigvalsh(H_sh).flip(0).clamp(min=0.0)
            p_sh = ev_sh / ev_sh.sum().clamp(min=1e-12)
            eff_rank_sh = float(torch.exp(-(p_sh * (p_sh + 1e-12).log()).sum()).item())
            H_sh_n = H_sh / H_sh.norm().clamp(min=1e-12)

            exp_specs = []
            for e in probe_exps:
                cnt = l8_exp_tok[e]
                if cnt > 0:
                    He = l8_H_exp[e] / cnt
                    ev = torch.linalg.eigvalsh(He).flip(0).clamp(min=0.0)
                    pe = ev / ev.sum().clamp(min=1e-12)
                    er = float(torch.exp(-(pe * (pe + 1e-12).log()).sum()).item())
                    cos_sh = float((He / He.norm().clamp(min=1e-12) * H_sh_n).sum().item())
                    exp_specs.append({"expert": e, "tokens": cnt, "eff_rank": er, "cos_to_shared_H": cos_sh})
            l8_hessian_profile = {
                "total_tokens": l8_tok_total,
                "shared_H_eff_rank": eff_rank_sh,
                "probe_experts": exp_specs,
            }

        layer.to("cpu")
        hidden_cpu = new_hidden_cpu
        torch.cuda.empty_cache()

    backbone.rotary_emb.to("cpu")
    return calib_router_counts, outlier_stats, l8_hessian_profile


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = json.loads(BASE_JSON.read_text())
    snap_dir = base["snapshot_dir"]
    test_router_counts = base["test_router_counts"]

    print("[1/5] Loading OLMoE-1B-7B-0924 from local snapshot...", flush=True)
    tok = AutoTokenizer.from_pretrained(snap_dir)
    model = AutoModelForCausalLM.from_pretrained(
        snap_dir,
        dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    device = torch.device("cuda")

    # Verify OlmoeExperts.forward exact definition
    print("\n[Inspect] OlmoeExperts.forward source:", flush=True)
    print(inspect.getsource(type(model.model.layers[0].mlp.experts).forward), flush=True)

    print("\n[2/5] Measuring Intra-Expert Hermitian Coupling across all 16 layers...", flush=True)
    herm = analyze_intra_expert_hermitian(model, device)
    print("  Layer |  Sym% (min..max)     | cos(u,d)  p90   | cos(g,u) | cos(g,d)", flush=True)
    for r in herm:
        print(
            f"   L{r['layer']:2d}  | {r['sym_mean']*100:5.1f}% ({r['sym_min']*100:4.1f}-{r['sym_max']*100:4.1f}%) | "
            f"{r['cos_ud_mean']:+7.4f} {r['cos_ud_p90']:+6.3f} | {r['cos_gu_mean']:+8.4f} | {r['cos_gd_mean']:+8.4f}",
            flush=True,
        )

    print("\n[3/5] Measuring Unaligned Cross-Expert SVD & Shared 2048D Subspaces (L0, L4, L8, L12, L15)...", flush=True)
    xexp = analyze_cross_expert_svd(model, [0, 4, 8, 12, 15], device)
    for l_str, d in xexp.items():
        print(f"  Layer {l_str}:", flush=True)
        for nm, s in d.items():
            print(
                f"    {nm:4s} | mean_R2={s['mean_r2']*100:5.2f}% | "
                f"expSVD r1={s['exp_svd_r1']*100:4.1f}% r4={s['exp_svd_r4']*100:4.1f}% "
                f"r8={s['exp_svd_r8']*100:4.1f}% r16={s['exp_svd_r16']*100:4.1f}% r32={s['exp_svd_r32']*100:4.1f}% | "
                f"sub2048 r512={s['subspace2048_r512']*100:4.1f}% r1024={s['subspace2048_r1024']*100:4.1f}%",
                flush=True,
            )

    print("\n[4/5] Running Exact Hungarian Neuron-Permutation Alignment on Layer 8 (64 experts x 1024 neurons)...", flush=True)
    hung = analyze_hungarian_neuron_alignment(model, layer_idx=8, device=device, n_iters=2)
    for nm, s in hung.items():
        print(
            f"    {nm:4s} (aligned) | mean_R2={s['aligned_mean_r2']*100:5.2f}% | "
            f"expSVD r1={s['aligned_svd_r1']*100:4.1f}% r4={s['aligned_svd_r4']*100:4.1f}% "
            f"r8={s['aligned_svd_r8']*100:4.1f}% r16={s['aligned_svd_r16']*100:4.1f}%",
            flush=True,
        )

    print("\n[5/5] Profiling Calibration Activations (WikiText-2 train 32x512 = 16,384 tok)...", flush=True)
    cal_ids = get_wikitext2_tokens(tok, split="train", max_tokens=200_000)
    cal_chunks = make_chunks(cal_ids, seq_len=512, n_chunks=32)
    cal_rc, ostats, l8_h = profile_calibration_activations(model, cal_chunks, device=device, batch_size=4)

    print("\n  Routing Skew & Calib-vs-Test Correlation:", flush=True)
    corrs = []
    for l_idx in range(16):
        c_p = np.array(cal_rc[l_idx], dtype=np.float64)
        c_p /= max(c_p.sum(), 1.0)
        t_p = np.array(test_router_counts[l_idx], dtype=np.float64)
        t_p /= max(t_p.sum(), 1.0)
        r_corr = float(np.corrcoef(c_p, t_p)[0, 1])
        corrs.append(r_corr)
        sp = np.sort(c_p)
        top16 = sp[-16:].sum() * 100
        bot16 = sp[:16].sum() * 100
        if l_idx in (0, 2, 4, 8, 12, 15):
            print(
                f"    L{l_idx:2d} | min={sp[0]*100:4.2f}% max={sp[-1]*100:4.2f}% | "
                f"top16={top16:4.1f}% bot16={bot16:4.1f}% | corr(cal,test)={r_corr:.4f}",
                flush=True,
            )
    print(f"    Mean calib-vs-test routing freq correlation across 16 layers: {np.mean(corrs):.4f}", flush=True)

    print("\n  Activation Outlier Ratios (max / median H_diag):", flush=True)
    for o in ostats:
        if o["layer"] in (0, 1, 2, 4, 8, 12, 14, 15):
            print(
                f"    L{o['layer']:2d} | attn_in={o['attn_in_max_over_med']:8.1f}x | "
                f"o_in={o['o_in_max_over_med']:8.1f}x | moe_in={o['moe_in_max_over_med']:8.1f}x",
                flush=True,
            )

    print(
        f"\n  Layer 8 Input Hessian Specialization: shared_H eff_rank = {l8_h['shared_H_eff_rank']:.1f} / 2048",
        flush=True,
    )
    for es in l8_h["probe_experts"]:
        print(
            f"    Expert {es['expert']:2d} (tok={es['tokens']:5d}) | "
            f"eff_rank={es['eff_rank']:6.1f} | cos(H_e, H_shared)={es['cos_to_shared_H']:.4f}",
            flush=True,
        )

    out_data = {
        "intra_expert_hermitian": herm,
        "cross_expert_svd": xexp,
        "layer8_hungarian_alignment": hung,
        "outlier_stats": ostats,
        "calib_router_counts": cal_rc,
        "router_calib_test_corrs": corrs,
        "layer8_hessian_profile": l8_h,
    }
    OUT_JSON.write_text(json.dumps(out_data, indent=2))
    print(f"\nSaved full structural profile to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
