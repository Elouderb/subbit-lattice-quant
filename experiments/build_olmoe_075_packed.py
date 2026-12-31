"""Step 3: Quantize OLMoE-1B-7B-0924 on FineWeb-Edu & Pack into a Bit-Exact ~1.5 GB <=0.75 BPW Model.

Outputs:
  1. D:\quantization\results\fineweb_edu_tokens_olmoe.pt       (~2.4 MB clean English tokens)
  2. D:\quantization\results\olmoe_fp_teacher_fineweb256.pt    (~100 MB FP Top-128 teacher logits for 131k disjoint tokens)
  3. D:\quantization\results\olmoe_075_packed.pt               (~1.5 GB complete bit-exact <=0.750 BPW 6.9B model!)

RAM-safe: frees each FP layer's weights right after packing so system RAM shrinks from ~14 GB -> ~3 GB!
"""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.bench_olmoe_ptq import make_waterfill_plan
from subbit.eval_llm import get_wikitext2_tokens, make_chunks
from subbit.olmoe_microkl import collect_fp_teacher_top_k
from subbit.packed_lattice import (
    PackedLatticeContext,
    decode_packed_intk_attention,
    decode_packed_matrix,
    pack_intk_attention,
    pack_matrix_from_w_hat,
)
from subbit.ptq import quantize_linear_layer

BASE_JSON = Path(__file__).resolve().parents[1] / "results" / "olmoe_fp_baseline.json"
OUT_DIR = Path(__file__).resolve().parents[1] / "results"
FW_TOK_PT = OUT_DIR / "fineweb_edu_tokens_olmoe.pt"
TEACHER_PT = OUT_DIR / "olmoe_fp_teacher_mix256.pt"
PACKED_PT = OUT_DIR / "olmoe_075_u_packed.pt"


def get_or_stream_fineweb_tokens(tokenizer, target_tokens: int = 200_000) -> torch.Tensor:
    if FW_TOK_PT.exists():
        toks = torch.load(FW_TOK_PT, map_location="cpu", weights_only=True)
        if toks.numel() >= target_tokens:
            print(f"  Loaded cached FineWeb-Edu tokens ({toks.numel():,d} tok) from {FW_TOK_PT}", flush=True)
            return toks[:target_tokens]

    from datasets import load_dataset

    print(f"  Streaming {target_tokens:,d} clean English tokens from HuggingFaceFW/fineweb-edu...", flush=True)
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    ids_list: List[torch.Tensor] = []
    tot = 0
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    for row in ds:
        txt = row["text"].strip()
        if len(txt) < 200:
            continue
        ids = tokenizer(txt, return_tensors="pt", add_special_tokens=False).input_ids[0]
        ids_list.append(ids)
        ids_list.append(torch.tensor([eos_id], dtype=torch.long))
        tot += ids.numel() + 1
        if tot >= target_tokens:
            break
    all_ids = torch.cat(ids_list, dim=0)[:target_tokens].contiguous()
    torch.save(all_ids, FW_TOK_PT)
    print(f"  Cached {all_ids.numel():,d} FineWeb-Edu tokens -> {FW_TOK_PT}", flush=True)
    return all_ids


@torch.no_grad()
def quantize_and_pack_experts_layer(
    gate_up_fp: torch.Tensor,
    down_fp: torch.Tensor,
    X_cal_flat: torch.Tensor,
    idx_cal: torch.Tensor,
    w_cal: torch.Tensor,
    ctx: PackedLatticeContext,
    counts: Tuple[int, int, int, int] = (16, 16, 16, 16),
    *,
    shrink_n0: float = 256.0,
    ridge_lam_frac: float = 0.25,
    herm_min_gain: float = 0.03,
    bcd_sweeps: int = 1,
    outlier_thresh: float = 100.0,
    max_outliers: int = 8,
    seed_base: int = 1000,
) -> Tuple[List[dict], torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Quantize all 64 experts of one layer AND return bit-exact packed dicts + reconstructed BF16 weights."""
    wg_fp, wu_fp = gate_up_fp.chunk(2, dim=1)
    E, H_dim, D_dim = wg_fp.shape
    device = wg_fp.device
    Xf = X_cal_flat.float()
    H_shared = torch.matmul(Xf.T, Xf) / max(Xf.shape[0], 1)

    codebooks = {"golay": ctx.golay, "leech": ctx.leech}

    traffic = np.zeros(E, dtype=np.float64)
    for e in range(E):
        tp, kp = torch.where(idx_cal == e)
        if tp.numel() > 0:
            traffic[e] = float((w_cal[tp, kp] ** 2).sum().item())

    expert_methods, prune_fracs = make_waterfill_plan(traffic, counts)

    gu_q = torch.zeros_like(gate_up_fp)
    wd_q = torch.zeros_like(down_fp)
    packed_experts: List[dict] = []

    total_bits = 0.0
    total_weights = E * (3 * H_dim * D_dim)
    herm_applied = 0
    max_pack_err = 0.0

    for e in range(E):
        tp, kp = torch.where(idx_cal == e)
        n_e = int(tp.numel())
        m_g, _, m_d = expert_methods[e]
        p_frac = prune_fracs[e]

        if n_e > 0:
            xe = Xf[tp]
            rw = w_cal[tp, kp].float()
            w_sum = (rw * rw).sum().clamp(min=1e-12)
            xe_w = xe * rw.unsqueeze(-1)
            H_e = torch.matmul(xe_w.T, xe_w) / w_sum
            beta = shrink_n0 / (n_e + shrink_n0)
            H_in = (1.0 - beta) * H_e + beta * H_shared
        else:
            xe = None
            rw = None
            H_in = H_shared

        active_idx = None
        Wg_e, Wu_e, Wd_e = wg_fp[e], wu_fp[e], down_fp[e]
        if p_frac > 0.0:
            k_keep = max(24, (int(round(H_dim * (1.0 - p_frac))) // 24) * 24)
            if xe is not None and n_e >= 8:
                z_fp = F.silu(F.linear(xe, Wg_e)) * F.linear(xe, Wu_e)
                score = (Wd_e * Wd_e).sum(dim=0) * ((z_fp * rw.unsqueeze(-1)) ** 2).mean(dim=0)
            else:
                score = (Wd_e * Wd_e).sum(dim=0) * ((Wg_e * Wg_e).sum(dim=1) + (Wu_e * Wu_e).sum(dim=1))
            active_idx = torch.topk(score, k=k_keep, largest=True).indices.sort().values
            Wg_e, Wu_e, Wd_e = Wg_e[active_idx], Wu_e[active_idx], Wd_e[:, active_idx]

        # 1. Quantize & pack stacked [W_gate; W_up]
        seed_gu = seed_base + e * 10 + 1
        W_gu = torch.cat([Wg_e, Wu_e], dim=0)
        res_gu = quantize_linear_layer(
            W_gu, H_in, method=m_g, codebooks=codebooks,
            use_incoherence=True, use_ldlq=True, bcd_sweeps=bcd_sweeps,
            damp_frac=0.10, outlier_thresh=outlier_thresh, max_outliers=max_outliers,
            seed=seed_gu, return_extras=True,
        )
        rs_gu = res_gu.row_scale
        s1_gu = rs_gu[:, 0] if rs_gu is not None else None
        s2_gu = rs_gu[:, 1] if (rs_gu is not None and rs_gu.shape[1] >= 2) else None
        pkg_gu = pack_matrix_from_w_hat(
            res_gu.w_hat, method=m_g, seed=seed_gu, ctx=ctx,
            outlier_cols=res_gu.outlier_cols, outlier_vals_fp16=res_gu.outlier_vals,
            row_scale_1=s1_gu, row_scale_2=s2_gu, w_q_pad=res_gu.w_q_pad,
        )
        # Reconstruct EXACT packed weights for downstream W_down calibration & verification!
        W_gu_dec = decode_packed_matrix(pkg_gu, ctx, out_dtype=torch.float32)
        pack_err_gu = float((W_gu_dec - res_gu.w_hat.float()).norm().item() / max(res_gu.w_hat.float().norm().item(), 1e-12))
        max_pack_err = max(max_pack_err, pack_err_gu)
        Wg_hat, Wu_hat = W_gu_dec.chunk(2, dim=0)
        total_bits += res_gu.bpw_total * W_gu.numel()

        # 2. Sequential quantized-SwiGLU W_down Hessian + damped Ridge
        Wd_target = Wd_e
        if xe is not None and n_e >= 8:
            z_hat = F.silu(F.linear(xe, Wg_hat)) * F.linear(xe, Wu_hat)
            zh_w = z_hat * rw.unsqueeze(-1)
            w_sum = (rw * rw).sum().clamp(min=1e-12)
            H_down = torch.matmul(zh_w.T, zh_w) / w_sum

            z_fp_full = F.silu(F.linear(xe, wg_fp[e])) * F.linear(xe, wu_fp[e])
            Y_w = F.linear(z_fp_full, down_fp[e]) * rw.unsqueeze(-1)
            C_yz = torch.matmul(Y_w.T, zh_w) / w_sum
            h_med = float(H_down.diag().median().item())
            lam = max(ridge_lam_frac * h_med, 1e-5) * (1.0 + 512.0 / max(n_e, 1))
            A = H_down + lam * torch.eye(H_down.shape[0], device=device)
            Wd_target = torch.linalg.solve(A, (C_yz + lam * Wd_e).T).T
        else:
            H_down = torch.eye(Wd_e.shape[1], device=device)

        # 3. Gated Intra-Expert Hermitian-Tie
        alpha_tie = None
        u_cols = Wu_hat.T
        u_norm2 = (u_cols * u_cols).sum(dim=0).clamp(min=1e-12)
        alpha_q = ((Wd_target * u_cols).sum(dim=0) / u_norm2).half().float()
        delta = Wd_target - u_cols * alpha_q.unsqueeze(0)
        gain = 1.0 - float((delta * delta).sum().item()) / max(float((Wd_target * Wd_target).sum().item()), 1e-12)
        if gain >= herm_min_gain:
            alpha_tie = alpha_q.to(torch.float16)
            Wd_to_quant = delta
            herm_applied += 1
            total_bits += 16.0 * alpha_q.numel()
        else:
            Wd_to_quant = Wd_target

        seed_d = seed_base + e * 10 + 3
        res_d = quantize_linear_layer(
            Wd_to_quant, H_down, method=m_d, codebooks=codebooks,
            use_incoherence=True, use_ldlq=True, bcd_sweeps=bcd_sweeps,
            damp_frac=0.10, outlier_thresh=outlier_thresh, max_outliers=max_outliers,
            seed=seed_d, return_extras=True,
        )
        rs_d = res_d.row_scale
        s1_d = rs_d[:, 0] if rs_d is not None else None
        s2_d = rs_d[:, 1] if (rs_d is not None and rs_d.shape[1] >= 2) else None
        pkg_d = pack_matrix_from_w_hat(
            res_d.w_hat, method=m_d, seed=seed_d, ctx=ctx,
            outlier_cols=res_d.outlier_cols, outlier_vals_fp16=res_d.outlier_vals,
            row_scale_1=s1_d, row_scale_2=s2_d, w_q_pad=res_d.w_q_pad,
        )
        Wd_bulk_dec = decode_packed_matrix(pkg_d, ctx, out_dtype=torch.float32)
        pack_err_d = float((Wd_bulk_dec - res_d.w_hat.float()).norm().item() / max(res_d.w_hat.float().norm().item(), 1e-12))
        max_pack_err = max(max_pack_err, pack_err_d)
        Wd_hat = Wd_bulk_dec + (Wu_hat.T * alpha_tie.float().unsqueeze(0) if alpha_tie is not None else 0.0)
        total_bits += res_d.bpw_total * Wd_e.numel()

        if active_idx is None:
            gu_q[e, :H_dim] = Wg_hat
            gu_q[e, H_dim:] = Wu_hat
            wd_q[e] = Wd_hat
        else:
            gu_q[e, active_idx] = Wg_hat
            gu_q[e, active_idx + H_dim] = Wu_hat
            wd_q[e, :, active_idx] = Wd_hat

        # Move packed dicts to CPU immediately (keeps GPU memory minimal during packing)
        def _cpu_pkg(p: dict) -> dict:
            return {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in p.items()}

        packed_experts.append({
            "gu": _cpu_pkg(pkg_gu),
            "dn": _cpu_pkg(pkg_d),
            "active_idx": active_idx.to(torch.int16).cpu() if active_idx is not None else None,
            "alpha_tie": alpha_tie.cpu() if alpha_tie is not None else None,
        })

    return packed_experts, gu_q, wd_q, {
        "bpw_experts": total_bits / total_weights,
        "total_bits_experts": total_bits,
        "herm_applied": herm_applied,
        "max_pack_rel_err": max_pack_err,
    }


@torch.no_grad()
def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = json.loads(BASE_JSON.read_text())
    snap_dir = base["snapshot_dir"]
    device = torch.device("cuda")

    print("============================================================", flush=True)
    print("Building Bit-Exact ~1.45 GB <=0.75 BPW U-Shaped Packed OLMoE-1B-7B", flush=True)
    print("Calibration & Teacher: Balanced FineWeb-Edu + WikiText-2 train (0% Test overlap!)", flush=True)
    print("============================================================", flush=True)

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(snap_dir)
    fw_tokens = get_or_stream_fineweb_tokens(tok, target_tokens=200_000)
    wt_train = get_wikitext2_tokens(tok, split="train", max_tokens=200_000)

    # PTQ Calibration: 32 FineWeb-Edu + 32 WikiText-2 train = 64 x 512 = 32,768 balanced tokens!
    cal_fw = make_chunks(fw_tokens[: 32 * 512], seq_len=512, n_chunks=32)
    cal_wt = make_chunks(wt_train[: 32 * 512], seq_len=512, n_chunks=32)
    cal_chunks = torch.cat([cal_fw, cal_wt], dim=0)

    # Disjoint FP Teacher: 160 FineWeb-Edu + 96 WikiText-2 train = 256 x 512 = 131,072 tokens
    # Interleave so every 8-chunk block has 5 FineWeb + 3 WikiText-2; reserve last 16 FineWeb chunks as FW_val!
    fw_kl_pool = make_chunks(fw_tokens[32 * 512 :], seq_len=512, n_chunks=176)
    fw_val_chunks = fw_kl_pool[-16:]           # 16 held-out FineWeb-Edu chunks (never trained on!)
    fw_kl = fw_kl_pool[:160]                   # 160 disjoint FineWeb-Edu chunks
    wt_kl = make_chunks(wt_train[32 * 512 :], seq_len=512, n_chunks=96)  # 96 disjoint WikiText-2 train chunks
    # Interleave 5 FW + 3 WT across 32 groups -> 256 chunks -> 64 balanced microbatches!
    interleaved = []
    for g in range(32):
        interleaved.append(fw_kl[g * 5 : (g + 1) * 5])
        interleaved.append(wt_kl[g * 3 : (g + 1) * 3])
    kl_chunks = torch.cat(interleaved, dim=0)  # [256, 512]
    assert kl_chunks.shape == (256, 512)

    print(f"[1/4] Loading FP BF16 OLMoE-1B-7B on CPU...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        snap_dir, dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True
    )
    print(f"  Loaded in {time.time()-t0:.1f}s", flush=True)

    # Collect FP Top-128 Teacher Logits on 256 x 512 balanced disjoint tokens!
    if not TEACHER_PT.exists():
        print(f"[2/4] Collecting FP Top-128 teacher logits on {kl_chunks.shape[0]}x512 balanced tokens...", flush=True)
        t_idx, t_prob = collect_fp_teacher_top_k(model, kl_chunks, device=device, batch_size=4, top_k_vocab=128)
        torch.save(
            {"kl_chunks": kl_chunks, "fw_val_chunks": fw_val_chunks, "teacher_idx": t_idx, "teacher_prob": t_prob},
            TEACHER_PT,
        )
        del t_idx, t_prob
        gc.collect()
        print(f"  Saved FP teacher targets -> {TEACHER_PT} ({TEACHER_PT.stat().st_size/1e6:.1f} MB)", flush=True)
    else:
        print(f"[2/4] FP teacher targets already exist at {TEACHER_PT}", flush=True)

    ctx = PackedLatticeContext(device=device)
    backbone = model.model
    layers = backbone.layers
    n_chunks, seq_len = cal_chunks.shape

    backbone.embed_tokens.to(device)
    backbone.rotary_emb.to(device)
    pos_ids = torch.arange(seq_len, device=device).unsqueeze(0)
    cos_sin_cache = None
    cal_hidden_cpu = []
    for s in range(0, n_chunks, 4):
        b = cal_chunks[s : s + 4].to(device)
        h = backbone.embed_tokens(b)
        if cos_sin_cache is None:
            cos_sin_cache = backbone.rotary_emb(h, pos_ids.expand(b.shape[0], -1))
        cal_hidden_cpu.append(h.cpu())
    backbone.embed_tokens.to("cpu")
    torch.cuda.empty_cache()

    packed_layers: List[dict] = []
    total_bits_attn = 0.0
    total_w_attn = 0
    total_bits_exp = 0.0
    total_w_exp = 0
    total_bits_other = 0.0
    total_w_other = 0

    print("[3/4] Quantizing & packing all 16 layers (freeing FP weights as we go!)...", flush=True)
    t_ptq = time.time()

    for l_idx, layer in enumerate(layers):
        tl = time.time()
        layer.to(device)

        # (A) Attention Hessians
        H_attn_in = torch.zeros((2048, 2048), device=device, dtype=torch.float32)
        H_o_in = torch.zeros((2048, 2048), device=device, dtype=torch.float32)
        n_tok_attn = 0

        def _h_q(_m, inp, _out):
            nonlocal n_tok_attn
            x = inp[0].detach().float().reshape(-1, 2048)
            H_attn_in.addmm_(x.T, x)
            n_tok_attn += x.shape[0]

        def _h_o(_m, inp, _out):
            x = inp[0].detach().float().reshape(-1, 2048)
            H_o_in.addmm_(x.T, x)

        hq = layer.self_attn.q_proj.register_forward_hook(_h_q)
        ho = layer.self_attn.o_proj.register_forward_hook(_h_o)
        for h_c in cal_hidden_cpu:
            h_g = h_c.to(device)
            bs = h_g.shape[0]
            pe = (cos_sin_cache[0][:bs], cos_sin_cache[1][:bs])
            layer.self_attn(layer.input_layernorm(h_g), position_embeddings=pe, attention_mask=None)
        hq.remove()
        ho.remove()
        H_attn_in /= max(n_tok_attn, 1)
        H_o_in /= max(n_tok_attn, 1)

        # Quantize & pack Attention INT3-g128
        packed_attn = {}
        attn_errs = []
        for idx_p, (pname, H_p) in enumerate([
            ("q_proj", H_attn_in), ("k_proj", H_attn_in),
            ("v_proj", H_attn_in), ("o_proj", H_o_in),
        ]):
            mod = getattr(layer.self_attn, pname)
            pkg_a, bpw_a, h_err = pack_intk_attention(
                mod.weight.data, H_p, ctx=ctx, bits=3, group_size=128,
                seed=5000 + l_idx * 20 + idx_p,
            )
            W_hat_a = decode_packed_intk_attention(pkg_a, ctx, out_dtype=torch.bfloat16)
            mod.weight.data.copy_(W_hat_a)
            packed_attn[pname] = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in pkg_a.items()}
            total_bits_attn += bpw_a * mod.weight.numel()
            total_w_attn += mod.weight.numel()
            attn_errs.append(h_err)
        del H_attn_in, H_o_in

        # (B) Collect exact MoE inputs
        moe_in_list = []
        for h_c in cal_hidden_cpu:
            h_g = h_c.to(device)
            bs = h_g.shape[0]
            pe = (cos_sin_cache[0][:bs], cos_sin_cache[1][:bs])
            attn_out = layer.self_attn(layer.input_layernorm(h_g), position_embeddings=pe, attention_mask=None)
            attn_out = attn_out[0] if isinstance(attn_out, tuple) else attn_out
            moe_in_list.append(layer.post_attention_layernorm(h_g + attn_out).detach().cpu())

        # (C) Quantize & pack all 64 Experts (U-shaped sensitivity-aware <=0.75 BPW allocation!)
        # Sensitive boundary layers (L0, L1, L12, L13, L14, L15): ZERO pruning (16 G2, 24 Le, 24 G1, 0 P50)
        # Robust middle layers (L2..L11): (12 G2, 12 Le, 16 G1, 24 P50) -> avg 0.621 raw (~0.746 BPW global!)
        layer_counts = (16, 24, 24, 0) if l_idx in (0, 1, 12, 13, 14, 15) else (12, 12, 16, 24)
        X_moe_flat = torch.cat(moe_in_list, dim=0).reshape(-1, 2048).to(device)
        _, w_cal, idx_cal = layer.mlp.gate(X_moe_flat)
        gu_fp = layer.mlp.experts.gate_up_proj.data.float()
        wd_fp = layer.mlp.experts.down_proj.data.float()
        packed_exps, gu_q, wd_q, einfo = quantize_and_pack_experts_layer(
            gu_fp, wd_fp, X_moe_flat, idx_cal.long(), w_cal.float(),
            ctx=ctx, counts=layer_counts,
            shrink_n0=256.0, ridge_lam_frac=0.25, herm_min_gain=0.03,
            bcd_sweeps=1, outlier_thresh=100.0, max_outliers=8,
            seed_base=10000 + l_idx * 1000,
        )
        layer.mlp.experts.gate_up_proj.data.copy_(gu_q.to(torch.bfloat16))
        layer.mlp.experts.down_proj.data.copy_(wd_q.to(torch.bfloat16))
        total_bits_exp += einfo["total_bits_experts"]
        total_w_exp += gu_fp.numel() + wd_fp.numel()
        del X_moe_flat, w_cal, idx_cal, gu_fp, wd_fp, gu_q, wd_q

        # Save FP16 routers & norms
        other_w = (
            layer.mlp.gate.weight.numel()
            + layer.input_layernorm.weight.numel()
            + layer.post_attention_layernorm.weight.numel()
            + layer.self_attn.q_norm.weight.numel()
            + layer.self_attn.k_norm.weight.numel()
        )
        total_bits_other += 16.0 * other_w
        total_w_other += other_w

        packed_layers.append({
            "attn": packed_attn,
            "experts": packed_exps,
            "gate_w": layer.mlp.gate.weight.detach().half().cpu(),
            "in_ln": layer.input_layernorm.weight.detach().half().cpu(),
            "post_ln": layer.post_attention_layernorm.weight.detach().half().cpu(),
            "q_norm": layer.self_attn.q_norm.weight.detach().half().cpu(),
            "k_norm": layer.self_attn.k_norm.weight.detach().half().cpu(),
        })

        # (D) Propagate quantized cal_hidden_cpu to next layer
        new_cal_hidden = []
        for h_c in cal_hidden_cpu:
            h_g = h_c.to(device)
            bs = h_g.shape[0]
            pe = (cos_sin_cache[0][:bs], cos_sin_cache[1][:bs])
            out = layer(h_g, position_ids=pos_ids.expand(bs, -1), position_embeddings=pe, use_cache=False)
            new_cal_hidden.append((out[0] if isinstance(out, tuple) else out).cpu())
        cal_hidden_cpu = new_cal_hidden

        # Immediately FREE this layer's 800 MB FP/BF16 expert tensors to keep RAM super low!
        layer.to("cpu")
        layer.mlp.experts.gate_up_proj.data = torch.empty(0, dtype=torch.bfloat16)
        layer.mlp.experts.down_proj.data = torch.empty(0, dtype=torch.bfloat16)
        gc.collect()
        torch.cuda.empty_cache()

        print(
            f"  Layer {l_idx:2d}/16 ({time.time()-tl:4.1f}s) | attn_Herr={np.mean(attn_errs):.4f} | "
            f"exp_BPW={einfo['bpw_experts']:.4f} | Herm={einfo['herm_applied']:2d}/64 | "
            f"packErr={einfo['max_pack_rel_err']:.2e}",
            flush=True,
        )

    total_bits_other += 16.0 * backbone.norm.weight.numel()
    total_w_other += backbone.norm.weight.numel()
    bpw_global = (total_bits_attn + total_bits_exp + total_bits_other) / (total_w_attn + total_w_exp + total_w_other)
    bpw_exp_avg = total_bits_exp / total_w_exp
    bpw_attn_avg = total_bits_attn / total_w_attn

    save_obj = {
        "snapshot_dir": snap_dir,
        "fp_ppl": base["fp_bf16_wikitext2_32x512"]["ppl"],
        "bpw_global_non_embed": bpw_global,
        "bpw_experts": bpw_exp_avg,
        "bpw_attn": bpw_attn_avg,
        "embed_tokens": backbone.embed_tokens.weight.detach().to(torch.bfloat16).cpu(),
        "final_norm": backbone.norm.weight.detach().half().cpu(),
        "lm_head": model.lm_head.weight.detach().to(torch.bfloat16).cpu(),
        "layers": packed_layers,
    }
    del model, cal_hidden_cpu
    gc.collect()

    print(f"\n[4/4] Saving bit-exact packed model -> {PACKED_PT}...", flush=True)
    torch.save(save_obj, PACKED_PT)
    sz_gb = PACKED_PT.stat().st_size / 1e9
    print(f"  Saved! File size = {sz_gb:.2f} GB (PTQ+pack time: {time.time()-t_ptq:.1f}s)", flush=True)
    print(f"  Honest Global Non-Embed BPW : {bpw_global:.4f} BPW (Experts: {bpw_exp_avg:.4f} | Attn: {bpw_attn_avg:.4f})", flush=True)


if __name__ == "__main__":
    main()
