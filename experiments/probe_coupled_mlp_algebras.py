"""Test 1: Full 28-layer Cartan/Coupled-Neuron Algebraic Profile of Hermes-3-Llama-3.2-3B MLPs & Attention.
Test 2: Direct Functional MLP Output MSE Comparison on Layer 14 (real activations!):
  - Independent Golay-24 (0.50 BPW) & Leech-24 (0.75 BPW) on (W_gate, W_up, W_down)
  - Cartan Coupled Hermitian/Skew Decomposition of (W_up, W_down) at matched 0.50 & 0.75 BPW!
  - Cross-matrix linear/algebraic tying (predicting W_down from W_up + W_gate)
  - Functional Blockwise Distillation into D:\\another_llm's 4-Algebra FFN (Weyl + Herm + Quat + Split-Quat)!
"""

from __future__ import annotations

import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, r"D:\another_llm")

from ron.hetero_moe import AlgebraicExpertHead
from subbit.eval_llm import get_wikitext2_tokens, make_chunks
from subbit.lattices import Golay24Codebook, Leech24Codebook
from subbit.ptq import quantize_linear_layer


@torch.no_grad()
def profile_all_28_layers(model, device: torch.device):
    print("=" * 96)
    print("1. ALL-28-LAYER COUPLED MLP & ATTENTION ALGEBRAIC PROFILE (Hermes-3-Llama-3.2-3B)")
    print("=" * 96)
    hdr = f"{'Lyr':>3} | {'cos(u,d)':>8} {'|cos|med':>8} {'p90':>6} | {'Sym%':>6} {'Skw%':>6} | {'PairMax':>7} {'Quat%':>6} {'Hyp%':>6} | {'OV_Sym%':>7}"
    print(hdr)
    print("-" * len(hdr))
    all_cos = []
    all_sym = []
    for i, layer in enumerate(model.model.layers):
        Wu = layer.mlp.up_proj.weight.data.float().to(device)    # [8192, 3072]
        Wd = layer.mlp.down_proj.weight.data.float().to(device)  # [3072, 8192]
        un = F.normalize(Wu, dim=-1)
        dn = F.normalize(Wd.T, dim=-1)
        c_ud = (un * dn).sum(dim=-1)
        all_cos.append(c_ud.abs().mean().item())

        # Effective M = Wd @ Wu Cartan Sym vs Skew
        M = Wd @ Wu
        e_tot = M.pow(2).sum().item()
        e_sym = (0.5 * (M + M.T)).pow(2).sum().item() / e_tot
        e_skw = 1.0 - e_sym
        all_sym.append(e_sym)

        # Cross-neuron pairing test on a 2048-neuron slice:
        # For each neuron k, find best OTHER neuron j != k maximizing |cos(d_k, u_j)|
        # Check if (d_k.u_j) and (d_j.u_k) have OPPOSITE sign (Quaternion rotation) or SAME sign (Split-Quat boost)!
        S = dn[:2048] @ un[:2048].T  # [2048, 2048]
        S_off = S.clone()
        S_off.fill_diagonal_(0.0)
        best_val, best_j = S_off.abs().max(dim=-1)
        idx = torch.arange(2048, device=device)
        s_kj = S[idx, best_j]
        s_jk = S[best_j, idx]
        prod = s_kj * s_jk
        quat_frac = (prod < 0).float().mean().item()
        hyp_frac = (prod > 0).float().mean().item()

        # Attention W_O @ W_V Cartan symmetry (note GQA: v_proj is [1024, 3072], repeat 3x to 3072!)
        Wv = layer.self_attn.v_proj.weight.data.float().to(device)
        Wo = layer.self_attn.o_proj.weight.data.float().to(device)
        # Repeat KV heads 3x (n_heads=24, n_kv=8, head_dim=128)
        Wv_full = Wv.view(8, 128, 3072).repeat_interleave(3, dim=0).reshape(3072, 3072)
        OV = Wo @ Wv_full
        ov_sym = (0.5 * (OV + OV.T)).pow(2).sum().item() / OV.pow(2).sum().item()

        if i in (0, 1, 2, 5, 10, 14, 18, 22, 25, 26, 27):
            print(
                f"{i:3d} | {c_ud.mean().item():+8.3f} {c_ud.abs().median().item():8.3f} {c_ud.abs().quantile(0.9).item():6.3f} "
                f"| {e_sym*100:5.1f}% {e_skw*100:5.1f}% | {best_val.mean().item():7.3f} {quat_frac*100:5.1f}% {hyp_frac*100:5.1f}% | {ov_sym*100:6.1f}%"
            )
    print(f"\nAcross ALL 28 layers: mean |cos(u_k, d_k)| = {sum(all_cos)/len(all_cos):.3f}, mean M=Wd@Wu Sym = {sum(all_sym)/len(all_sym)*100:.1f}%")


@torch.no_grad()
def test_coupled_vs_independent_mlp(model, tokenizer, device: torch.device, layer_idx: int = 14):
    print("\n" + "=" * 96)
    print(f"2. REAL ACTIVATION MLP OUTPUT MSE TEST ON LAYER {layer_idx} (Hermes-3-Llama-3.2-3B)")
    print("=" * 96)
    # Collect REAL input activations X entering Layer `layer_idx` MLP on WikiText-2 train (calib) and test (held-out)!
    train_ids = get_wikitext2_tokens(tokenizer, split="train", max_tokens=80_000)
    test_ids = get_wikitext2_tokens(tokenizer, split="test", max_tokens=40_000)
    cal_chunks = make_chunks(train_ids, 512, 16)
    tst_chunks = make_chunks(test_ids, 512, 8)

    bb = model.model
    emb = bb.embed_tokens.to(device)
    rot = bb.rotary_emb.to(device)
    pos = torch.arange(512, device=device).unsqueeze(0)

    def stream_to_layer(chunks):
        hs = []
        for s in range(0, chunks.shape[0], 2):
            hs.append(emb(chunks[s : s + 2].to(device)).to(torch.bfloat16).cpu())
        for li in range(layer_idx):
            ly = bb.layers[li].to(device)
            nxt = []
            for h in hs:
                hg = h.to(device)
                pe = rot(hg, pos.expand(hg.shape[0], -1))
                out = ly(hg, position_embeddings=pe)
                nxt.append((out[0] if isinstance(out, tuple) else out).to(torch.bfloat16).cpu())
            ly.cpu()
            hs = nxt
        # Capture input to layer_idx.mlp (after post_attention_layernorm!)
        ly = bb.layers[layer_idx].to(device)
        mlp_ins = []
        mlp_outs = []
        def _cap_hook(_m, inp, o):
            mlp_ins.append(inp[0].detach().float().cpu())
            mlp_outs.append(o.detach().float().cpu())
        hk = ly.mlp.register_forward_hook(_cap_hook)
        for h in hs:
            hg = h.to(device)
            pe = rot(hg, pos.expand(hg.shape[0], -1))
            ly(hg, position_embeddings=pe)
        hk.remove()
        ly.cpu()
        return torch.cat(mlp_ins, dim=0), torch.cat(mlp_outs, dim=0)

    X_cal, Y_cal = stream_to_layer(cal_chunks)  # [16, 512, 3072]
    X_tst, Y_tst = stream_to_layer(tst_chunks)  # [8, 512, 3072]
    emb.cpu(); rot.cpu(); torch.cuda.empty_cache()

    Xc = X_cal.reshape(-1, 3072).to(device)
    Yc = Y_cal.reshape(-1, 3072).to(device)
    Xt = X_tst.reshape(-1, 3072).to(device)
    Yt = Y_tst.reshape(-1, 3072).to(device)

    mlp = model.model.layers[layer_idx].mlp
    Wg = mlp.gate_proj.weight.data.float().to(device)  # [8192, 3072]
    Wu = mlp.up_proj.weight.data.float().to(device)    # [8192, 3072]
    Wd = mlp.down_proj.weight.data.float().to(device)  # [3072, 8192]

    # Exact Hessians for gate/up and for down
    H_in = (Xc.T @ Xc) / Xc.shape[0]
    act_c = F.silu(Xc @ Wg.T) * (Xc @ Wu.T)  # [N, 8192]
    H_mid = (act_c.T @ act_c) / act_c.shape[0]
    y_norm2 = Yt.pow(2).sum().item()

    def eval_mlp(wg_q, wu_q, wd_q):
        yq = (F.silu(Xt @ wg_q.T) * (Xt @ wu_q.T)) @ wd_q.T
        rel_err = math.sqrt((Yt - yq).pow(2).sum().item() / y_norm2)
        cos = F.cosine_similarity(Yt, yq, dim=-1).mean().item()
        return rel_err, cos

    cbs = {"golay": Golay24Codebook(device), "leech": Leech24Codebook(device)}

    # --- Baseline A: Independent Golay-24 (0.50 BPW) on Wg, Wu, Wd ---
    rg_g = quantize_linear_layer(Wg, H_in, method="golay", codebooks=cbs, bcd_sweeps=3, damp_frac=0.10, max_outliers=8, seed=1)
    ru_g = quantize_linear_layer(Wu, H_in, method="golay", codebooks=cbs, bcd_sweeps=3, damp_frac=0.10, max_outliers=8, seed=2)
    rd_g = quantize_linear_layer(Wd, H_mid, method="golay", codebooks=cbs, bcd_sweeps=3, damp_frac=0.10, max_outliers=8, seed=3)
    e_g, c_g = eval_mlp(rg_g.w_hat, ru_g.w_hat, rd_g.w_hat)
    bpw_g = (rg_g.bpw_total + ru_g.bpw_total + rd_g.bpw_total) / 3.0
    print(f"  [Indep] Golay-24 (0.50) x3                          | BPW={bpw_g:.3f} | Test RelErr={e_g:.4f} | Cos={c_g:.4f}")

    # --- Baseline B: Independent Leech-24 (0.75 BPW) on Wg, Wu, Wd ---
    rg_l = quantize_linear_layer(Wg, H_in, method="leech", codebooks=cbs, bcd_sweeps=3, damp_frac=0.10, max_outliers=8, seed=1)
    ru_l = quantize_linear_layer(Wu, H_in, method="leech", codebooks=cbs, bcd_sweeps=3, damp_frac=0.10, max_outliers=8, seed=2)
    rd_l = quantize_linear_layer(Wd, H_mid, method="leech", codebooks=cbs, bcd_sweeps=3, damp_frac=0.10, max_outliers=8, seed=3)
    e_l, c_l = eval_mlp(rg_l.w_hat, ru_l.w_hat, rd_l.w_hat)
    bpw_l = (rg_l.bpw_total + ru_l.bpw_total + rd_l.bpw_total) / 3.0
    print(f"  [Indep] Leech-24 (0.75) x3                          | BPW={bpw_l:.3f} | Test RelErr={e_l:.4f} | Cos={c_l:.4f}")

    # --- Method C: Coupled Hermitian Self-Adjoint Subtraction (ZERO extra weight bits!) ---
    # Write d_k = alpha_k * u_hat_k + delta_k (1 scalar alpha_k per neuron = 0.005 BPW!)
    # Quantize ONLY the residual delta_k = Wd - (Wu_hat * alpha)^T!
    # Test both at ~0.50 BPW (Golay) and ~0.75 BPW (Leech)!
    for tag, rg, ru, meth_d in [
        ("Coupled Hermitian-Tie + Golay-24 (~0.50)", rg_g, ru_g, "golay"),
        ("Coupled Hermitian-Tie + Leech-24 (~0.75)", rg_l, ru_l, "leech"),
    ]:
        Wu_h = ru.w_hat.float()  # [8192, 3072]
        # Optimal per-neuron scalar alpha_k = <d_k, u_hat_k> / ||u_hat_k||^2
        alpha = (Wd.T * Wu_h).sum(dim=-1) / Wu_h.pow(2).sum(dim=-1).clamp(min=1e-8)  # [8192]
        Wd_tie = (Wu_h * alpha.unsqueeze(-1)).T  # [3072, 8192]
        Wd_res = Wd - Wd_tie
        # Quantize ONLY the residual Wd_res under H_mid!
        rd_res = quantize_linear_layer(Wd_res, H_mid, method=meth_d, codebooks=cbs, bcd_sweeps=3, damp_frac=0.10, max_outliers=8, seed=3)
        Wd_hat = Wd_tie + rd_res.w_hat.float()
        e_c, c_c = eval_mlp(rg.w_hat, Wu_h, Wd_hat)
        bpw_c = (rg.bpw_total + ru.bpw_total + rd_res.bpw_total + 16.0 / 3072.0) / 3.0
        print(f"  [Coupl] {tag:<43s} | BPW={bpw_c:.3f} | Test RelErr={e_c:.4f} | Cos={c_c:.4f}")

    # --- Method D: Coupled Asymmetric Allocation (Wu @ Golay2 1.00, Wd_res @ Golay 0.50, Wg @ Leech 0.75 -> 0.75 BPW!) ---
    ru_g2 = quantize_linear_layer(Wu, H_in, method="golay2", codebooks=cbs, bcd_sweeps=3, damp_frac=0.10, max_outliers=8, seed=2)
    Wu_h2 = ru_g2.w_hat.float()
    alpha2 = (Wd.T * Wu_h2).sum(dim=-1) / Wu_h2.pow(2).sum(dim=-1).clamp(min=1e-8)
    Wd_tie2 = (Wu_h2 * alpha2.unsqueeze(-1)).T
    rd_res2 = quantize_linear_layer(Wd - Wd_tie2, H_mid, method="golay", codebooks=cbs, bcd_sweeps=3, damp_frac=0.10, max_outliers=8, seed=3)
    e_d, c_d = eval_mlp(rg_l.w_hat, Wu_h2, Wd_tie2 + rd_res2.w_hat.float())
    bpw_d = (rg_l.bpw_total + ru_g2.bpw_total + rd_res2.bpw_total + 16.0 / 3072.0) / 3.0
    print(f"  [Coupl] Wu(Golay2 1.0)+Wd_res(Golay 0.5)+Wg(Leech)  | BPW={bpw_d:.3f} | Test RelErr={e_d:.4f} | Cos={c_d:.4f}")

    # --- Method E: Pure Self-Adjoint Hermitian Truncation on Wd (Wd = alpha * Wu_hat^T -> 0.00 BPW for Wd!!) ---
    # Total BPW across (Wg @ Leech 0.75, Wu @ Leech 0.75, Wd @ 0.005) = 0.50 BPW!!
    e_z, c_z = eval_mlp(rg_l.w_hat, ru_l.w_hat, (ru_l.w_hat.float() * ((Wd.T * ru_l.w_hat.float()).sum(-1) / ru_l.w_hat.float().pow(2).sum(-1).clamp(min=1e-8)).unsqueeze(-1)).T)
    bpw_z = (rg_l.bpw_total + ru_l.bpw_total + 16.0 / 3072.0) / 3.0
    print(f"  [Coupl] ZERO-BIT Wd (Wd=a*Wu^T) + Wg/Wu Leech(0.75) | BPW={bpw_z:.3f} | Test RelErr={e_z:.4f} | Cos={c_z:.4f}")

    # --- Method F: Functional Replacement by D:\another_llm's 4-Algebra RON-v5 FFN (Weyl+Herm+Quat+Split) ---
    # Distill on X_cal -> Y_cal for 300 AdamW steps (~15s!) and evaluate on HELD-OUT X_tst -> Y_tst!
    print("\n  Testing Functional Replacement by D:\\another_llm's 4-Algebra Quartet (Weyl + Herm + Quat + Split)...")
    with torch.enable_grad():
        # Match ~0.50 BPW of original 75.5M-param MLP (37.75M bits = 4.72 MB):
        #   Weyl N=4 K=8 (0.198 BPW): h=4096 -> 3 * 3072 * 4096 * 0.198 = 7.48M bits
        #   Herm (0.396 BPW):         h=2048 -> 3 * 3072 * 2048 * 0.396 = 7.48M bits
        #   Quat (0.396 BPW):         h=2048 -> 3 * 3072 * 2048 * 0.396 = 7.48M bits
        #   Split-Quat (0.396 BPW):   h=2048 -> 3 * 3072 * 2048 * 0.396 = 7.48M bits
        #   TOTAL = 29.9M bits / 75.5M orig params = 0.396 BPW (even smaller than 0.50 BPW!)
        class Quartet4AlgebraMLP(nn.Module):
            def __init__(self, d=3072):
                super().__init__()
                self.e_weyl = AlgebraicExpertHead(d, 4096, spec="weyl_dft", seed=1)
                self.e_herm = AlgebraicExpertHead(d, 2048, spec="hermitian", seed=2)
                self.e_quat = AlgebraicExpertHead(d, 2048, spec="quat", seed=3)
                self.e_split = AlgebraicExpertHead(d, 2048, spec="split_quat", seed=4)
                self.scales = nn.Parameter(torch.full((4,), 0.5))

            def forward(self, x):
                return (
                    self.scales[0] * self.e_weyl(x)
                    + self.scales[1] * self.e_herm(x)
                    + self.scales[2] * self.e_quat(x)
                    + self.scales[3] * self.e_split(x)
                )

        q4 = Quartet4AlgebraMLP(3072).to(device)
        t0 = time.perf_counter()
        opt = torch.optim.AdamW(q4.parameters(), lr=3e-3, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=250, eta_min=2e-4)
        n_cal = Xc.shape[0]
        bs = 512
        for step in range(250):
            idx = torch.randint(0, n_cal, (bs,), device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = q4(Xc[idx])
                loss = F.mse_loss(pred.float(), Yc[idx].float())
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        q4.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            yq4 = q4(Xt).float()
        e_q4 = math.sqrt((Yt - yq4).pow(2).sum().item() / y_norm2)
        c_q4 = F.cosine_similarity(Yt, yq4, dim=-1).mean().item()
        bpw_q4 = (3 * 3072 * 4096 * 0.19812 + 3 * (3 * 3072 * 2048 * 0.39624)) / (3 * 3072 * 8192)
        print(f"  [RON4 ] 4-Algebra Quartet Distilled (250st, {time.perf_counter()-t0:.1f}s) | BPW={bpw_q4:.3f} | Test RelErr={e_q4:.4f} | Cos={c_q4:.4f}")


def main():
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained("NousResearch/Hermes-3-Llama-3.2-3B", local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained("NousResearch/Hermes-3-Llama-3.2-3B", dtype=torch.bfloat16, local_files_only=True)
    profile_all_28_layers(model, dev)
    test_coupled_vs_independent_mlp(model, tok, dev, layer_idx=14)


if __name__ == "__main__":
    main()
