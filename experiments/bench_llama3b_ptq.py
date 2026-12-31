"""Stage 1b Layer-Streaming Sub-Bit PTQ for Modern LLMs (Llama-3.2-3B / Qwen / Phi) on 8 GB VRAM.

Streams one transformer block at a time CPU -> GPU -> CPU so peak VRAM stays < 2.5 GB
(same streaming design scales directly to Qwen 4 35B and DeepSeek!).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from subbit.eval_llm import get_wikitext2_tokens, make_chunks
from subbit.lattices import E8Codebook, Golay24Codebook, Leech24Codebook
from subbit.ptq import quantize_linear_layer


LLAMA_LINEAR_NAMES = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
]


@torch.no_grad()
def eval_ppl_streaming(
    model: nn.Module,
    chunks: torch.Tensor,
    device: torch.device,
    batch_size: int = 2,
) -> Dict[str, float]:
    """Evaluate exact WikiText-2 PPL by streaming layers through GPU (works on 8 GB VRAM for 3B-35B!)."""
    model.eval()
    backbone = model.model
    embed = backbone.embed_tokens.to(device)
    rotary = backbone.rotary_emb.to(device)

    n_chunks, seq_len = chunks.shape
    pos_ids = torch.arange(seq_len, device=device).unsqueeze(0)

    # Initial hidden states on CPU in bf16
    h_list: List[torch.Tensor] = []
    for s in range(0, n_chunks, batch_size):
        ids = chunks[s : s + batch_size].to(device)
        h_list.append(embed(ids).to(torch.bfloat16).cpu())
    embed.cpu()

    # Stream each decoder layer through GPU
    for layer in backbone.layers:
        layer.to(device)
        next_h = []
        for h_cpu in h_list:
            h_gpu = h_cpu.to(device)
            pos_emb = rotary(h_gpu, pos_ids.expand(h_gpu.shape[0], -1))
            out = layer(h_gpu, position_embeddings=pos_emb)
            h_out = out[0] if isinstance(out, tuple) else out
            next_h.append(h_out.to(torch.bfloat16).cpu())
        layer.cpu()
        h_list = next_h

    rotary.cpu()
    norm = backbone.norm.to(device)
    lm_head = model.lm_head.to(device)

    total_nll = 0.0
    total_tok = 0
    for b_idx, h_cpu in enumerate(h_list):
        s = b_idx * batch_size
        e = min(s + batch_size, n_chunks)
        targets = chunks[s:e, 1:].to(device)
        h_gpu = norm(h_cpu.to(device))
        logits = lm_head(h_gpu)[:, :-1, :].float()
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum")
        total_nll += float(nll.item())
        total_tok += targets.numel()

    norm.cpu()
    lm_head.cpu()
    torch.cuda.empty_cache()

    mean_nll = total_nll / max(total_tok, 1)
    return {"nll": mean_nll, "ppl": math.exp(min(mean_nll, 50.0))}


@torch.no_grad()
def quantize_llama_streaming(
    model: nn.Module,
    calib_chunks: torch.Tensor,
    device: torch.device,
    codebooks: dict,
    cfg: dict,
) -> dict:
    """Out-of-core layer-by-layer sub-bit PTQ for Llama/Qwen models."""
    t0 = time.perf_counter()
    backbone = model.model
    embed = backbone.embed_tokens.to(device)
    rotary = backbone.rotary_emb.to(device)

    n_cal, seq_len = calib_chunks.shape
    bs_cal = 2
    pos_ids = torch.arange(seq_len, device=device).unsqueeze(0)

    fp_h: List[torch.Tensor] = []
    for s in range(0, n_cal, bs_cal):
        ids = calib_chunks[s : s + bs_cal].to(device)
        fp_h.append(embed(ids).to(torch.bfloat16).cpu())
    embed.cpu()

    q_h = [h.clone() for h in fp_h]
    use_drift = cfg.get("drift_absorb", False)
    need_fp = use_drift or (cfg.get("tier1a_steps", 0) > 0)

    total_params = 0
    total_bits = 0.0
    total_lat_bits = 0.0
    total_lr_bits = 0.0
    h_errs = []
    w_errs = []

    n_layers = len(backbone.layers)
    for b_idx, layer in enumerate(backbone.layers):
        layer.to(device)
        named = dict(layer.named_modules())
        present_names = [nm for nm in LLAMA_LINEAR_NAMES if nm in named]

        # Capture FP sublayer inputs/outputs if drift_absorb or tier1a_steps enabled
        fp_sub: Dict[str, List[torch.Tensor]] = {nm: [] for nm in present_names}
        if need_fp:
            fp_next = []
            handles = []
            if use_drift:
                for nm in present_names:
                    def _mk_f(name):
                        def _h(_m, inp, _o):
                            fp_sub[name].append(inp[0].detach().to(torch.bfloat16).cpu())
                        return _h
                    handles.append(named[nm].register_forward_hook(_mk_f(nm)))
            for h_cpu in fp_h:
                hg = h_cpu.to(device)
                pe = rotary(hg, pos_ids.expand(hg.shape[0], -1))
                out = layer(hg, position_embeddings=pe)
                fp_next.append((out[0] if isinstance(out, tuple) else out).detach().to(torch.bfloat16).cpu())
            for h in handles:
                h.remove()
            fp_h = fp_next

        # Collect quantized-prefix Hessians (one input Hessian per unique input tensor:
        # q/k/v share input; gate/up share input -> 4 unique Hessians per layer!)
        hessians: Dict[str, torch.Tensor] = {}
        cross_cov: Dict[str, torch.Tensor] = {}
        counts: Dict[str, int] = {nm: 0 for nm in present_names}
        cur_idx = [0]
        handles = []
        for nm in present_names:
            def _mk_q(name):
                def _h(_m, inp, _o):
                    xq = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                    d = xq.shape[-1]
                    if name not in hessians:
                        hessians[name] = torch.zeros((d, d), device=device, dtype=torch.float32)
                        if use_drift:
                            cross_cov[name] = torch.zeros((d, d), device=device, dtype=torch.float32)
                    hessians[name].addmm_(xq.T, xq)
                    if use_drift:
                        xf = fp_sub[name][cur_idx[0]].to(device).float().reshape(-1, d)
                        cross_cov[name].addmm_(xf.T, xq)
                    counts[name] += xq.shape[0]
                return _h
            handles.append(named[nm].register_forward_hook(_mk_q(nm)))

        for idx_b, h_cpu in enumerate(q_h):
            cur_idx[0] = idx_b
            hg = h_cpu.to(device)
            pe = rotary(hg, pos_ids.expand(hg.shape[0], -1))
            layer(hg, position_embeddings=pe)
        for h in handles:
            h.remove()

        for nm in present_names:
            hessians[nm] = (hessians[nm] / max(counts[nm], 1)).cpu()
            if use_drift:
                cross_cov[nm] = (cross_cov[nm] / max(counts[nm], 1)).cpu()
        torch.cuda.empty_cache()

        # Quantize all 7 linear layers in this decoder block (1 Hessian on GPU at a time -> < 2.5 GB VRAM!)
        layer_h_errs = []
        for l_i, nm in enumerate(present_names):
            mod = named[nm]
            W = mod.weight.data
            H = hessians.pop(nm).to(device)

            # Optional per-layer-type overrides (e.g. attention vs mlp)
            is_attn = nm.startswith("self_attn")
            sub_cfg = cfg.get("attn_cfg" if is_attn else "mlp_cfg", cfg)
            method = sub_cfg.get("method", cfg["method"])
            n_radii = sub_cfg.get("n_radii", cfg.get("n_radii", 1))
            scale_mult = sub_cfg.get("scale_mult", cfg.get("scale_mult", 0.80))
            lr_rank = sub_cfg.get("lowrank_rank", cfg.get("lowrank_rank", 0))
            lr_bits = sub_cfg.get("lowrank_bits", cfg.get("lowrank_bits", 4))
            alt_iters = sub_cfg.get("alt_iters", cfg.get("alt_iters", 2))

            W_target = None
            if use_drift:
                C_fq = cross_cov.pop(nm).to(device)
                if b_idx > 0:
                    n_in = H.shape[0]
                    lam = cfg.get("drift_damp", 0.15) * H.diag().mean().clamp(min=1e-6)
                    H_reg = H + torch.eye(n_in, device=device) * lam
                    rhs = torch.matmul(W.float(), C_fq).T
                    W_target = torch.linalg.solve(H_reg, rhs).T
                    del H_reg, rhs
                del C_fq

            res = quantize_linear_layer(
                W,
                H,
                method=method,
                codebooks=codebooks,
                n_radii=n_radii,
                scale_mult=scale_mult,
                use_incoherence=cfg.get("use_incoherence", True),
                use_ldlq=cfg.get("use_ldlq", True),
                bcd_sweeps=sub_cfg.get("bcd_sweeps", cfg.get("bcd_sweeps", 3)),
                lowrank_rank=lr_rank,
                lowrank_bits=lr_bits,
                alt_iters=alt_iters,
                damp_frac=cfg.get("damp_frac", 0.10),
                damp_lr=cfg.get("damp_lr", 2.0),
                outlier_thresh=cfg.get("outlier_thresh", 25.0),
                max_outliers=cfg.get("max_outliers", 8),
                seed=42 + b_idx * 100 + l_i * 7,
                W_target_override=W_target,
            )
            mod.weight.data.copy_(res.w_hat)
            del H, W_target
            torch.cuda.empty_cache()

            n_w = W.numel()
            total_params += n_w
            total_bits += res.bpw_total * n_w
            total_lat_bits += res.bpw_lattice * n_w
            total_lr_bits += res.bpw_lowrank * n_w
            h_errs.append(res.hessian_rel_err)
            w_errs.append(res.weight_rel_err)
            layer_h_errs.append(res.hessian_rel_err)

        # Free Hessians before optional Tier-1a blockwise scale+RMSNorm alignment
        del hessians, cross_cov, fp_sub
        torch.cuda.empty_cache()

        t1a_steps = cfg.get("tier1a_steps", 0)
        if t1a_steps > 0:
            # Tune ONLY per-row scales (1 float/row -> ZERO extra bits, folds into existing row_scale!)
            # and block RMSNorm gains with discrete sub-bit lattice weights 100% FROZEN!
            with torch.enable_grad():
                for p in layer.parameters():
                    p.requires_grad_(False)
                row_scales = {}
                orig_fwds = {}
                opt_params = []
                for nm in present_names:
                    mod = named[nm]
                    orig_fwds[nm] = mod.forward
                    sc = nn.Parameter(torch.ones((mod.weight.shape[0],), device=device, dtype=torch.float32))
                    row_scales[nm] = sc
                    opt_params.append(sc)
                    w_frozen = mod.weight.data.detach()
                    def _mk_f(wf, s_param):
                        def _f(x):
                            # Output-side scale: ZERO FP32 weight copies in autograd!
                            return (F.linear(x, wf).float() * s_param).to(x.dtype)
                        return _f
                    mod.forward = _mk_f(w_frozen, sc)
                for ln_nm in ("input_layernorm", "post_attention_layernorm"):
                    if hasattr(layer, ln_nm):
                        for p in getattr(layer, ln_nm).parameters():
                            p.requires_grad_(True)
                            opt_params.append(p)
                opt = torch.optim.Adam(opt_params, lr=5e-3)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t1a_steps, eta_min=5e-4)
                for step in range(t1a_steps):
                    bi = step % len(q_h)
                    hq = q_h[bi].to(device)
                    yf = fp_h[bi].to(device)  # fp_h already advanced to block output above!
                    pe = rotary(hq, pos_ids.expand(hq.shape[0], -1))
                    out = layer(hq, position_embeddings=pe)
                    yq = out[0] if isinstance(out, tuple) else out
                    # Token-norm-weighted relative MSE so BOS massive spike doesn't dominate block loss!
                    diff = (yq.float() - yf.float())
                    w_tok = 1.0 / (yf.float().pow(2).mean(dim=-1, keepdim=True).clamp(min=1e-2))
                    loss = (diff.pow(2) * w_tok).mean()
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(opt_params, 1.0)
                    opt.step()
                    sched.step()
                # Bake folded row scales back into layer weights and restore forwards
                with torch.no_grad():
                    for nm in present_names:
                        mod = named[nm]
                        mod.forward = orig_fwds[nm]
                        mod.weight.data.copy_((mod.weight.data.float() * row_scales[nm].unsqueeze(-1)).to(mod.weight.dtype))
                del opt, sched, row_scales, orig_fwds
                torch.cuda.empty_cache()

        # Propagate quantized hidden states forward
        q_next = []
        for h_cpu in q_h:
            hg = h_cpu.to(device)
            pe = rotary(hg, pos_ids.expand(hg.shape[0], -1))
            out = layer(hg, position_embeddings=pe)
            q_next.append((out[0] if isinstance(out, tuple) else out).detach().to(torch.bfloat16).cpu())
        q_h = q_next
        layer.cpu()
        torch.cuda.empty_cache()

        print(
            f"  Layer {b_idx:02d}/{n_layers-1} | mean H_err={sum(layer_h_errs)/len(layer_h_errs):.4f} "
            f"| cum BPW={total_bits/total_params:.3f} | elapsed={time.perf_counter()-t0:.1f}s",
            flush=True,
        )

    rotary.cpu()
    elapsed = time.perf_counter() - t0
    return {
        "bpw_total": total_bits / total_params,
        "bpw_lat": total_lat_bits / total_params,
        "bpw_lr": total_lr_bits / total_params,
        "mean_h_err": sum(h_errs) / len(h_errs),
        "mean_w_err": sum(w_errs) / len(w_errs),
        "time_s": elapsed,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="unsloth/Llama-3.2-3B")
    parser.add_argument("--preset", type=str, default="leech_075", choices=[
        "fp", "ternary_158", "golay2_100", "leech_075", "leech_075_t1a_nodrift",
        "leech_075_drift", "leech_075_t1a", "golay_050_t1a_nodrift", "golay_050_t1a",
        "golay_050_drift", "mixed_075_t1a", "scalar_1bit"
    ])
    parser.add_argument("--cal_chunks", type=int, default=32)
    parser.add_argument("--test_chunks", type=int, default=32)
    parser.add_argument("--seq_len", type=int, default=512)
    args = parser.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {args.model} on CPU (BF16), streaming on {dev}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, local_files_only=True)

    train_ids = get_wikitext2_tokens(tokenizer, split="train", max_tokens=150_000)
    test_ids = get_wikitext2_tokens(tokenizer, split="test")
    calib_chunks = make_chunks(train_ids, seq_len=args.seq_len, n_chunks=args.cal_chunks)
    test_chunks = make_chunks(test_ids, seq_len=args.seq_len, n_chunks=args.test_chunks)

    if args.preset == "fp":
        ev = eval_ppl_streaming(model, test_chunks, dev)
        print(f"[FP BF16] {args.model} WikiText-2 PPL = {ev['ppl']:.3f} (NLL = {ev['nll']:.4f})")
        return

    codebooks = {
        "golay": Golay24Codebook(device=dev),
        "leech": Leech24Codebook(device=dev),
        "e8": E8Codebook(device=dev),
    }

    presets = {
        "ternary_158": {"name": "Control: Scalar Ternary (1.58) + Outliers + LDLQ", "method": "scalar_ternary", "bcd_sweeps": 0},
        "scalar_1bit": {"name": "Scalar 1-Bit + Outliers + LDLQ", "method": "scalar_1bit", "bcd_sweeps": 0},
        "golay2_100": {"name": "T0: Golay2-24 (1.00) + Outliers + LDLQ + BCD3", "method": "golay2", "bcd_sweeps": 3},
        "leech_075": {"name": "T0: Leech-24 (0.75) + Outliers + LDLQ + BCD3", "method": "leech", "bcd_sweeps": 3},
        "leech_075_t1a_nodrift": {"name": "T1a: Leech-24 (0.75) + Outliers + BCD3 + Blk60 (no drift)", "method": "leech", "bcd_sweeps": 3, "tier1a_steps": 60},
        "leech_075_drift": {"name": "T0: Leech-24 (0.75) + Outliers + BCD3 + Drift", "method": "leech", "bcd_sweeps": 3, "drift_absorb": True},
        "leech_075_t1a": {"name": "T1a: Leech-24 (0.75) + Outliers + BCD3 + Drift + Blk60", "method": "leech", "bcd_sweeps": 3, "drift_absorb": True, "tier1a_steps": 60},
        "golay_050_t1a_nodrift": {"name": "T1a: Golay-24 (0.50) + Outliers + BCD3 + Blk60 (no drift)", "method": "golay", "bcd_sweeps": 3, "tier1a_steps": 60},
        "golay_050_drift": {"name": "T0: Golay-24 (0.50) + Outliers + BCD3 + Drift", "method": "golay", "bcd_sweeps": 3, "drift_absorb": True},
        "golay_050_t1a": {"name": "T1a: Golay-24 (0.50) + Outliers + BCD3 + Drift + Blk60", "method": "golay", "bcd_sweeps": 3, "drift_absorb": True, "tier1a_steps": 60},
        "mixed_075_t1a": {
            "name": "T1a: Mixed (Attn Golay2, MLP Leech) + Outliers + Blk60",
            "method": "leech",
            "bcd_sweeps": 3,
            "tier1a_steps": 60,
            "attn_cfg": {"method": "golay2"},
            "mlp_cfg": {"method": "leech"},
        },
    }
    cfg = presets[args.preset]
    print(f"Running preset: {cfg['name']}")
    stats = quantize_llama_streaming(model, calib_chunks, dev, codebooks, cfg)
    ev = eval_ppl_streaming(model, test_chunks, dev)
    res = {**stats, **ev, "preset": args.preset, "name": cfg["name"], "model": args.model}
    print(
        f"\n[RESULT] {cfg['name']} | BPW={res['bpw_total']:.3f} (lat={res['bpw_lat']:.3f}, lr={res['bpw_lr']:.3f}) "
        f"| PPL={res['ppl']:.3f} | H_err={res['mean_h_err']:.4f} | Time={res['time_s']:.1f}s"
    )
    os.makedirs("D:/quantization/results", exist_ok=True)
    out_file = f"D:/quantization/results/llama3b_{args.preset}.json"
    with open(out_file, "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
