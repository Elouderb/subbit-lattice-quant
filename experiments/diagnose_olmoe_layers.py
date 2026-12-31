"""Fast 4-minute End-to-End PPL Diagnostic on OLMoE-1B-7B-0924:
1. Single-layer PPL impact across Layers {0, 1, 4, 8, 12, 15} at target_075 (16 G2, 16 Le, 16 G1, 16 P50).
2. Direct end-to-end PPL ablation on Layer 0 & Layer 8:
   - 4-tier (with P50) vs 2-tier (no P50) at matched ~0.64 BPW
   - SeqRidge(0.25) ON vs OFF
   - Uniform Golay2 (1.00 BPW) on Layer 0 & Layer 15
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.bench_olmoe_ptq import quantize_olmoe_experts_layer
from subbit.eval_llm import get_wikitext2_tokens, make_chunks
from subbit.lattices import Golay24Codebook, Leech24Codebook

BASE_JSON = Path(__file__).resolve().parents[1] / "results" / "olmoe_fp_baseline.json"
OUT_JSON = Path(__file__).resolve().parents[1] / "results" / "olmoe_layer_sensitivity.json"


@torch.no_grad()
def eval_from_layer(model, start_layer: int, h_in_cpu, test_chunks, cos_sin_cache, device, batch_size=4):
    """Run layers[start_layer..15] + norm + lm_head on h_in_cpu -> exact WikiText-2 PPL."""
    backbone = model.model
    seq_len = test_chunks.shape[1]
    pos_ids = torch.arange(seq_len, device=device).unsqueeze(0)
    backbone.rotary_emb.to(device)

    hidden_cpu = h_in_cpu
    for l_idx in range(start_layer, len(backbone.layers)):
        layer = backbone.layers[l_idx]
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
    total_nll, total_tok = 0.0, 0
    for idx, s in enumerate(range(0, test_chunks.shape[0], batch_size)):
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
    nll = total_nll / max(total_tok, 1)
    return math.exp(min(nll, 50.0)), nll


@torch.no_grad()
def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = json.loads(BASE_JSON.read_text())
    snap_dir = base["snapshot_dir"]
    device = torch.device("cuda")

    tok = AutoTokenizer.from_pretrained(snap_dir)
    model = AutoModelForCausalLM.from_pretrained(
        snap_dir, dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True
    )
    backbone = model.model
    layers = backbone.layers

    # 32x512 calib, 12x512 test (fast ~5s per suffix eval!)
    cal_chunks = make_chunks(get_wikitext2_tokens(tok, split="train", max_tokens=200_000), seq_len=512, n_chunks=32)
    test_chunks = make_chunks(get_wikitext2_tokens(tok, split="test", max_tokens=200_000), seq_len=512, n_chunks=12)

    probe_layers = [0, 1, 4, 8, 12, 15]
    print(f"[1/2] Collecting FP hidden states entering layers {probe_layers}...", flush=True)

    def _collect_all(chunks, batch_size=4):
        n_c, sl = chunks.shape
        backbone.embed_tokens.to(device)
        backbone.rotary_emb.to(device)
        pos_ids = torch.arange(sl, device=device).unsqueeze(0)
        cs = None
        h_cpu = []
        for s in range(0, n_c, batch_size):
            b = chunks[s : s + batch_size].to(device)
            h = backbone.embed_tokens(b)
            if cs is None:
                cs = backbone.rotary_emb(h, pos_ids.expand(b.shape[0], -1))
            h_cpu.append(h.cpu())
        backbone.embed_tokens.to("cpu")
        torch.cuda.empty_cache()

        saved_in = {}
        saved_moe_in = {}
        for l_idx, layer in enumerate(layers):
            if l_idx in probe_layers:
                saved_in[l_idx] = h_cpu
            layer.to(device)
            moe_cap = []
            h_hook = None
            if l_idx in probe_layers:
                def _cap(_m, inp, _out):
                    moe_cap.append(inp[0].detach().cpu())
                h_hook = layer.mlp.register_forward_hook(_cap)

            new_h = []
            for hc in h_cpu:
                hg = hc.to(device)
                bs = hg.shape[0]
                pe = (cs[0][:bs], cs[1][:bs])
                out = layer(hg, position_ids=pos_ids.expand(bs, -1), position_embeddings=pe, use_cache=False)
                new_h.append((out[0] if isinstance(out, tuple) else out).cpu())
            if h_hook is not None:
                h_hook.remove()
            if l_idx in probe_layers:
                saved_moe_in[l_idx] = torch.cat(moe_cap, dim=0)
            layer.to("cpu")
            h_cpu = new_h
            torch.cuda.empty_cache()

        # Final FP PPL on test_chunks
        backbone.norm.to(device)
        model.lm_head.to(device)
        tot_nll, tot_tok = 0.0, 0
        for idx, s in enumerate(range(0, n_c, batch_size)):
            hg = h_cpu[idx].to(device)
            b = chunks[s : s + batch_size].to(device)
            logits = model.lm_head(backbone.norm(hg))[:, :-1, :].float()
            targets = b[:, 1:]
            tot_nll += float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum").item())
            tot_tok += targets.numel()
        backbone.norm.to("cpu")
        model.lm_head.to("cpu")
        backbone.rotary_emb.to("cpu")
        torch.cuda.empty_cache()
        return saved_in, saved_moe_in, cs, math.exp(tot_nll / tot_tok)

    _, cal_moe_in, _, _ = _collect_all(cal_chunks)
    test_in, _, test_cs, fp_ppl = _collect_all(test_chunks)
    print(f"  FP BF16 PPL (12x512 test) = {fp_ppl:.4f}", flush=True)

    codebooks = {
        "golay": Golay24Codebook(device=device),
        "leech": Leech24Codebook(device=device),
    }

    print("\n[2/2] Single-Layer Sensitivity & Ablations (quantizing ONLY 1 layer's experts, rest FP):", flush=True)
    results = {"fp_ppl_12x512": fp_ppl, "probes": []}

    tests = [
        # Layer-by-layer sensitivity at 4-tier (16 G2, 16 Le, 16 G1, 16 P50)
        (0, "L0_4tier_064_ridge", (16, 16, 16, 16), 0.25),
        (0, "L0_2tier_064_noP50", (0, 32, 32, 0), 0.25),
        (0, "L0_4tier_064_noRidge", (16, 16, 16, 16), 0.0),
        (0, "L0_G2_100", (64, 0, 0, 0), 0.25),
        (1, "L1_4tier_064_ridge", (16, 16, 16, 16), 0.25),
        (4, "L4_4tier_064_ridge", (16, 16, 16, 16), 0.25),
        (8, "L8_4tier_064_ridge", (16, 16, 16, 16), 0.25),
        (8, "L8_2tier_064_noP50", (0, 32, 32, 0), 0.25),
        (8, "L8_4tier_064_noRidge", (16, 16, 16, 16), 0.0),
        (12, "L12_4tier_064_ridge", (16, 16, 16, 16), 0.25),
        (15, "L15_4tier_064_ridge", (16, 16, 16, 16), 0.25),
        (15, "L15_G2_100", (64, 0, 0, 0), 0.25),
    ]

    for l_idx, tag, counts, ridge_lam in tests:
        t0 = time.time()
        layer = layers[l_idx]
        gu_orig = layer.mlp.experts.gate_up_proj.data.clone()
        wd_orig = layer.mlp.experts.down_proj.data.clone()

        layer.mlp.gate.to(device)
        X_cal_flat = cal_moe_in[l_idx].reshape(-1, 2048).to(device)
        _, w_cal, idx_cal = layer.mlp.gate(X_cal_flat)
        layer.mlp.gate.to("cpu")

        # Temporarily toggle ridge_lam_frac=0 -> disable seq ridge by passing a huge ridge_lam_frac!
        eff_lam = ridge_lam if ridge_lam > 0 else 1e9
        gu_q, wd_q, einfo = quantize_olmoe_experts_layer(
            gu_orig.to(device, dtype=torch.float32),
            wd_orig.to(device, dtype=torch.float32),
            X_cal_flat, idx_cal.long(), w_cal.float(),
            codebooks=codebooks, counts=counts,
            shrink_n0=256.0, ridge_lam_frac=eff_lam, herm_min_gain=0.03,
            bcd_sweeps=1, outlier_thresh=100.0, max_outliers=8,
            seed_base=10000 + l_idx * 1000,
        )
        layer.mlp.experts.gate_up_proj.data.copy_(gu_q.to(torch.bfloat16).cpu())
        layer.mlp.experts.down_proj.data.copy_(wd_q.to(torch.bfloat16).cpu())
        del gu_q, wd_q, X_cal_flat, w_cal, idx_cal
        torch.cuda.empty_cache()

        ppl, nll = eval_from_layer(model, l_idx, test_in[l_idx], test_chunks, test_cs, device)
        delta_ppl = ppl - fp_ppl
        dt = time.time() - t0
        print(
            f"  {tag:24s} | exp_BPW={einfo['bpw_experts']:.4f} | PPL={ppl:7.4f} (dPPL={delta_ppl:+6.3f}) | {dt:4.1f}s",
            flush=True,
        )
        results["probes"].append({
            "layer": l_idx, "tag": tag, "bpw_exp": einfo["bpw_experts"],
            "ppl": ppl, "delta_ppl": delta_ppl, "nll": nll,
        })

        # Restore FP weights!
        layer.mlp.experts.gate_up_proj.data.copy_(gu_orig)
        layer.mlp.experts.down_proj.data.copy_(wd_orig)

    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\nSaved sensitivity results to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
