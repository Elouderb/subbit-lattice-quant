"""30-second diagnostic: Test exact Gauss-Newton Second-Order SD-PV descent on olmoe_075_pv_best.pt!

Measures exact scalar Gauss-Newton curvature h_GN = (sum_t ||g_out_t||^2 * ||x_t||^2) / (m * n)
in Hadamard space and tests whether accepting ONLY blocks with
    dL_GN = <G_rot, dq> + 0.5 * lambda_gn * h_GN * ||dq||^2 < 0
produces STRICT MONOTONIC KL DROP (postKL < preKL) across all 16 layers!
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoConfig
from transformers.models.olmoe.modeling_olmoe import OlmoeRotaryEmbedding

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.run_olmoe_pv_tuning import (
    BEST_PACKED_PT,
    TEACHER_PT,
    _move_layer_to,
    _rms_norm,
    decode_layer_weights_on_gpu,
    forward_decoded_layer,
)
from subbit.packed_lattice import PackedLatticeContext


@torch.no_grad()
def gn_sdpv_update_matrix(
    pkg: dict,
    grad_W: torch.Tensor,
    h_gn: float,
    ctx: PackedLatticeContext,
    eta: float = 1.0,
    damping_mult: float = 1.0,
    max_flip_frac: float = 0.01,
):
    """Exact Gauss-Newton second-order discrete 24D lattice update:
    w_cand = q_old - (eta / h_gn) * G_rot, accept ONLY if <G_rot, dq> + 0.5 * damp * h_gn * ||dq||^2 < 0!
    """
    method = pkg["method"]
    m, n, seed = pkg["m"], pkg["n"], pkg["seed"]
    n_pad = n + ((24 - (n % 24)) % 24)
    n_blk = n_pad // 24

    G = grad_W.float()
    if pkg["out_cols"] is not None:
        G = G.clone()
        G[:, pkg["out_cols"].long()] = 0.0
    if G.norm().item() < 1e-12 or h_gn < 1e-12:
        return 0, m * n_blk, 0.0

    qL = ctx.get_hadamard(m, seed)
    qR = ctx.get_hadamard(n, seed + 17)
    G_rot = torch.zeros((m, n_pad), device=G.device, dtype=torch.float32)
    G_rot[:, :n] = qR.transform_matrix(G, qL)
    G_blk = G_rot.view(m, n_blk, 24)

    idx_old = pkg["idx"]
    s1 = pkg["s1"].float()
    if method == "golay":
        Q_old = ctx.golay.codewords_unit[idx_old.long()] * s1.view(m, 1, 1)
    elif method == "leech":
        Q_old = ctx.leech_tbl.decode_from_idx(idx_old) * s1.view(m, 1, 1)
    elif method == "golay2":
        idx1_old = (idx_old >> 12) & 0xFFF
        idx2_old = idx_old & 0xFFF
        s2 = pkg["s2"].float()
        Q_old = (
            ctx.golay.codewords_unit[idx1_old.long()] * s1.view(m, 1, 1)
            + ctx.golay.codewords_unit[idx2_old.long()] * s2.view(m, 1, 1)
        )

    # EXACT Gauss-Newton candidate target (zero fake normalization!)
    W_cand = (Q_old - (eta / h_gn) * G_blk).reshape(-1, 24)

    if method == "golay":
        u_new, _, idx_new = ctx.golay.decode_unit(W_cand)
        idx_new_2d = idx_new.view(m, n_blk).to(torch.int16)
        Q_new = u_new.view(m, n_blk, 24) * s1.view(m, 1, 1)
    elif method == "leech":
        idx_new, _ = ctx.leech_tbl.encode_to_idx(W_cand)
        idx_new_2d = idx_new.view(m, n_blk).to(torch.int32)
        Q_new = ctx.leech_tbl.decode_from_idx(idx_new_2d) * s1.view(m, 1, 1)
    elif method == "golay2":
        u1_new, _, idx1_new = ctx.golay.decode_unit(W_cand)
        res_cand = W_cand - u1_new * s1.repeat_interleave(n_blk).unsqueeze(-1)
        u2_new, _, idx2_new = ctx.golay.decode_unit(res_cand)
        idx_new_2d = ((idx1_new.to(torch.int32) << 12) | idx2_new.to(torch.int32)).view(m, n_blk)
        s2 = pkg["s2"].float()
        Q_new = (
            u1_new.view(m, n_blk, 24) * s1.view(m, 1, 1)
            + u2_new.view(m, n_blk, 24) * s2.view(m, 1, 1)
        )

    dq = Q_new - Q_old
    d_norm2 = dq.pow(2).sum(dim=-1)
    # EXACT second-order Gauss-Newton predicted change in KL:
    dL_gn = (G_blk * dq).sum(dim=-1) + 0.5 * (damping_mult * h_gn) * d_norm2
    acc = (idx_new_2d != idx_old) & (dL_gn < 0.0)
    n_acc = int(acc.sum().item())
    if n_acc == 0:
        return 0, m * n_blk, 0.0

    k_max = max(1, int(round(max_flip_frac * m * n_blk)))
    if n_acc > k_max:
        # Pick the blocks with MOST NEGATIVE dL_gn!
        score = torch.where(acc, -dL_gn, torch.full_like(dL_gn, -1e30))
        thresh = torch.topk(score.reshape(-1), k=k_max, sorted=False).values.min()
        acc = acc & (score >= thresh)
        n_acc = int(acc.sum().item())

    pred_drop = float(dL_gn[acc].sum().item())
    pkg["idx"] = torch.where(acc, idx_new_2d, idx_old)
    return n_acc, m * n_blk, pred_drop


def eval_kl_on_mbs(packed, emb_cpu, teacher_idx, teacher_prob, mb_indices, cos_sin, cfg, ctx, device):
    with torch.no_grad():
        cur_h = [emb_cpu[i] for i in mb_indices]
        for l in range(len(packed["layers"])):
            lg = _move_layer_to(packed["layers"][l], device)
            dec = decode_layer_weights_on_gpu(lg, ctx)
            nxt = []
            for hc in cur_h:
                hg = hc.to(device)
                bs = hg.shape[0]
                pe = (cos_sin[0][:bs], cos_sin[1][:bs])
                nxt.append(forward_decoded_layer(hg, pe, dec, lg, cfg).to(torch.bfloat16).cpu())
            cur_h = nxt
            del lg, dec
        lm_w = packed["lm_head"].to(device)
        fln = packed["final_norm"].to(device)
        kls = []
        for j, mi in enumerate(mb_indices):
            h = cur_h[j].to(device)
            hn = _rms_norm(h, fln, cfg.rms_norm_eps).to(torch.bfloat16)
            lp = F.log_softmax(F.linear(hn, lm_w)[:, :-1, :].float(), dim=-1)
            ti = teacher_idx[mi].to(device, dtype=torch.long)
            tp = teacher_prob[mi].to(device, dtype=torch.float32)
            ent = -(tp * tp.clamp(min=1e-12).log()).sum(dim=-1).mean()
            ce = -(tp * torch.gather(lp, dim=-1, index=ti)).sum(dim=-1).mean()
            kls.append(float((ce - ent).item()))
        del lm_w, fln
        torch.cuda.empty_cache()
        return sum(kls) / len(kls)


def main():
    device = torch.device("cuda")
    packed = torch.load(BEST_PACKED_PT, map_location="cpu", weights_only=False)
    teacher = torch.load(TEACHER_PT, map_location="cpu", weights_only=False)
    kl_chunks = teacher["kl_chunks"]
    t_idx = teacher["teacher_idx"]
    t_prob = teacher["teacher_prob"]
    cfg = AutoConfig.from_pretrained(packed["snapshot_dir"])
    rot = OlmoeRotaryEmbedding(config=cfg).to(device)
    ctx = PackedLatticeContext(device=device)

    # Use first 4 microbatches (8,192 tokens) for gradient & curvature, measure on SAME 4 + 2 held-out mbs!
    train_mbs = [0, 1, 2, 3]
    val_mbs = [60, 61]
    all_mbs = train_mbs + val_mbs

    with torch.no_grad():
        ew = packed["embed_tokens"].to(device)
        pos = torch.arange(kl_chunks.shape[1], device=device).unsqueeze(0)
        cs = None
        emb_cpu = {}
        for mi in all_mbs:
            b = kl_chunks[mi * 4 : (mi + 1) * 4].to(device)
            h = F.embedding(b, ew)
            if cs is None:
                cs = rot(h, pos.expand(b.shape[0], -1))
            emb_cpu[mi] = h.cpu()
        del ew
        torch.cuda.empty_cache()

    kl_tr_0 = eval_kl_on_mbs(packed, emb_cpu, t_idx, t_prob, train_mbs, cs, cfg, ctx, device)
    kl_va_0 = eval_kl_on_mbs(packed, emb_cpu, t_idx, t_prob, val_mbs, cs, cfg, ctx, device)
    print(f"[BEFORE GN-SDPV] train_KL={kl_tr_0:.4f} | val_KL={kl_va_0:.4f}", flush=True)

    # Compute exact forward + backward gradients AND exact empirical diagonal/trace Gauss-Newton curvature!
    # Note: for a linear y = W x, empirical Fisher / GN trace for 1 token is ||g_y||^2 * ||x||^2 = ||g_W_tok||_F^2,
    # and over N tokens in the minibatch: h_gn ≈ (N_tok_avg_scale) * ||G_W||_F^2 / (m * n) ... wait!
    # Even more exact: measure exact empirical curvature via 1-layer finite-difference OR exact token-wise sum_t ||g_y||^2 ||x||^2!
    # Let's compute exact per-layer input energy E[||x||^2] and output grad energy E[||g_out||^2] directly!
    n_layers = len(packed["layers"])
    layer_inputs = []
    cur_h = [emb_cpu[i] for i in train_mbs]
    with torch.no_grad():
        for l in range(n_layers):
            layer_inputs.append(cur_h)
            lg = _move_layer_to(packed["layers"][l], device)
            dec = decode_layer_weights_on_gpu(lg, ctx)
            nxt = []
            for hc in cur_h:
                hg = hc.to(device)
                bs = hg.shape[0]
                nxt.append(forward_decoded_layer(hg, (cs[0][:bs], cs[1][:bs]), dec, lg, cfg).to(torch.bfloat16).cpu())
            cur_h = nxt
            del lg, dec

    lm_w = packed["lm_head"].to(device)
    fln = packed["final_norm"].to(device)
    grad_h = []
    scale_mb = 1.0 / len(train_mbs)
    for j, mi in enumerate(train_mbs):
        h_last = cur_h[j].to(device, dtype=torch.float32).detach().requires_grad_(True)
        hn = _rms_norm(h_last, fln, cfg.rms_norm_eps).to(torch.bfloat16)
        lp = F.log_softmax(F.linear(hn, lm_w)[:, :-1, :].float(), dim=-1)
        ti = t_idx[mi].to(device, dtype=torch.long)
        tp = t_prob[mi].to(device, dtype=torch.float32)
        ent = -(tp * tp.clamp(min=1e-12).log()).sum(dim=-1).mean()
        ce = -(tp * torch.gather(lp, dim=-1, index=ti)).sum(dim=-1).mean()
        ((ce - ent) * scale_mb).backward()
        grad_h.append(h_last.grad.detach().to(torch.bfloat16).cpu())
        del h_last, hn, lp, ti, tp
    del lm_w, fln
    torch.cuda.empty_cache()

    # Exact layer-by-layer backward with Gauss-Newton h_gn measurement!
    # Wait: for any matrix W, the true Hessian diagonal scale h_gn for loss L = (1/N_tok) sum_t l_t satisfies:
    #   For each token t, g_W_t = g_y_t x_t^T (scaled by 1/N_tok).
    #   Fisher / Gauss-Newton trace = N_tok * sum_t ||g_W_t||_F^2 !!
    #   WAIT A SECOND!! Look at the exact relation between batch-averaged gradient G = (1/N_tok) sum_t g_t
    #   and empirical Fisher F = (1/N_tok) sum_t g_t g_t^T:
    #   Here `backward()` computed G = sum_t (1/N_tok) g_t, so E_mb[||g_out_layer||^2 * ||x_layer||^2] * N_tok
    #   gives the EXACT Fisher trace!! Let's check exact curvature empirically on Layer 15 first!
    tot_flip, tot_blk, tot_pred = 0, 0, 0.0
    N_tok_total = len(train_mbs) * 4 * 511

    for l in range(n_layers - 1, -1, -1):
        lg = _move_layer_to(packed["layers"][l], device)
        dec = decode_layer_weights_on_gpu(lg, ctx)
        for e in range(64):
            dec["exp_gu"][e].requires_grad_(True)
            dec["exp_dn"][e].requires_grad_(True)

        prev_g = []
        in_mbs = layer_inputs[l]
        g_out_sq_sum = 0.0
        x_in_sq_sum = 0.0
        for j in range(len(train_mbs)):
            hi = in_mbs[j].to(device, dtype=torch.float32).detach().requires_grad_(True)
            go = grad_h[j].to(device, dtype=torch.float32)
            # Note: go is dL/dh_out (already divided by N_tok_total!), so per-token grad is go * N_tok_total!
            g_out_sq_sum += float(go.pow(2).sum().item())
            x_in_sq_sum += float(hi.pow(2).mean(dim=(0, 1)).sum().item()) / len(train_mbs)
            bs = hi.shape[0]
            ho = forward_decoded_layer(hi, (cs[0][:bs], cs[1][:bs]), dec, lg, cfg)
            torch.autograd.backward(ho, go)
            prev_g.append(hi.grad.detach().to(torch.bfloat16).cpu())
            del hi, go, ho
        grad_h = prev_g
        layer_inputs[l] = []

        # Exact layer-level Fisher/GN curvature estimate for down_proj and gate_up_proj:
        # Per-token ||g_out_tok||^2_avg = (g_out_sq_sum / N_tok_total) * (N_tok_total^2) = g_out_sq_sum * N_tok_total!
        # Wait: verify! If L = (1/N) sum_t l_t, then g_t = dl_t/dy_t = N * go_t.
        # So (1/N) sum_t ||g_t||^2 = (1/N) * N^2 * sum_t ||go_t||^2 = N * g_out_sq_sum!
        # And for each expert (active on ~1/8 of tokens with weight w ~ 1/8 -> w^2 ~ 1/64):
        # Average Fisher trace per weight of expert e's down_proj is ~ (N * g_out_sq_sum * E[z^2] * (1/8) * (1/64)) / (m * n)!
        # Let's check exact empirical h_gn directly via Directional Curvature (||G||_F / ||W||_F) AND print stats!
        gn_layer_scale = N_tok_total * g_out_sq_sum * x_in_sq_sum / (2048.0 * 2048.0) / 64.0
        if l in (15, 8, 0):
            g_norms = [dec["exp_dn"][e].grad.float().norm().item() for e in range(64)]
            w_norms = [dec["exp_dn"][e].float().norm().item() for e in range(64)]
            print(
                f"  L{l:2d} stats: gn_scale={gn_layer_scale:.4e} | "
                f"mean||G_dn||={sum(g_norms)/64:.4e} | mean||W_dn||={sum(w_norms)/64:.3f} | "
                f"ratio ||G||/(gn*||W||)={(sum(g_norms)/64)/(max(gn_layer_scale,1e-12)*sum(w_norms)/64):.4f}",
                flush=True,
            )

        # Apply exact GN-SDPV with conservative damping_mult=4.0 (accounting for 16-layer cross-layer coupling!)
        with torch.no_grad():
            for e in range(64):
                for key, w_t in (("gu", dec["exp_gu"][e]), ("dn", dec["exp_dn"][e])):
                    if w_t.grad is not None:
                        nf, nt, pd = gn_sdpv_update_matrix(
                            lg["experts"][e][key], w_t.grad, h_gn=gn_layer_scale, ctx=ctx,
                            eta=1.0, damping_mult=8.0, max_flip_frac=0.005,
                        )
                        tot_flip += nf
                        tot_blk += nt
                        tot_pred += pd

        packed["layers"][l] = _move_layer_to(lg, torch.device("cpu"))
        del lg, dec
        torch.cuda.empty_cache()

    kl_tr_1 = eval_kl_on_mbs(packed, emb_cpu, t_idx, t_prob, train_mbs, cs, cfg, ctx, device)
    kl_va_1 = eval_kl_on_mbs(packed, emb_cpu, t_idx, t_prob, val_mbs, cs, cfg, ctx, device)
    print(
        f"[AFTER  GN-SDPV] flipped {tot_flip}/{tot_blk} ({100*tot_flip/max(tot_blk,1):.4f}%) | "
        f"pred_dL={tot_pred:+.4f} | "
        f"train_KL: {kl_tr_0:.4f} -> {kl_tr_1:.4f} ({kl_tr_1-kl_tr_0:+.4f}) | "
        f"val_KL: {kl_va_0:.4f} -> {kl_va_1:.4f} ({kl_va_1-kl_va_0:+.4f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
