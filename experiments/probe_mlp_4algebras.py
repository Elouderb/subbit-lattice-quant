"""Scientific Probe of the 4-Algebra MLP Decomposition Hypothesis on Pretrained LLMs.

Tests Ethan's hypothesis directly on real pretrained weights (Hermes-3-Llama-3.2-3B & GPT-2):
  1. Exact algebraic span & orthogonality of D:\\another_llm's 4 algebras:
       - Hamilton Quaternions (4x4, dim 4)
       - Split-Quaternions M_2(R) (4x4, dim 4)
       - Hermitian Pauli {I, sx, sy, sz} (4x4, dim 4)
       - Weyl N=2 (4x4, dim 4) and Weyl N=4 (8x8, dim 8)
     plus the exact orthogonal 4-subspace partition of M_4(R) = H_L (x) {1, i_R, j_R, k_R} (dim 16).
  2. Structural decomposition of REAL pretrained Llama-3.2-3B MLP weights & operators:
       - Individual matrices (gate_proj, up_proj, down_proj) in raw coords vs neuron-clustered coords
       - Effective composed MLP operator M_lin = W_down @ W_up and true activation Jacobian J_mlp = E[dMLP/dx]:
         exact Cartan split (Symmetric/Hermitian vs Skew/Rotational), singular spectrum, and
         neuron-triplet alignments cos(g_k, u_k), cos(u_k, d_k), cos(g_k, d_k).
  3. Direct compression comparison at 0.50 - 0.75 BPW on Llama-3.2-3B Layer-1 MLP:
       - Single algebra projection (Hamilton / Split-Quat / Hermitian / Weyl-N4)
       - Union-of-4-Algebras per-block selection (2-bit algebra tag + 4 quantized coeffs = ~0.40-0.65 BPW!)
       - Top-k Sparse 16-Clifford/Quaternion basis per 4x4 block
       - vs Golay-24 (0.50 BPW) & Leech-24 (0.75 BPW)
  4. Architecture-level test: Can a RON-v5-style 4-Algebra Parallel/Sequential FFN (at ~0.50-0.75 BPW)
     replace a pretrained SwiGLU MLP via fast blockwise distillation (minutes, zero pretraining)?
"""

from __future__ import annotations

import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, r"D:\another_llm")

from ron.heisenberg import build_basis_matrices
from ron.hetero_moe import build_hermitian_pauli_basis, build_split_quaternion_basis
from subbit.eval_llm import get_wikitext2_tokens, make_chunks
from subbit.lattices import Golay24Codebook, Leech24Codebook


def build_orthogonal_4algebra_partition(device: torch.device):
    """Exact partition of ALL 16 dims of M_4(R) into 4 mutually orthogonal 4D algebraic subspaces:
    A_a = span(H_L * e_a^R) for a = 0..3, where H_L = left quaternions, H_R = right quaternions!
    Every basis matrix is an exact signed permutation with ||M||_F = 2 and <M_i, M_j>_F = 4 delta_ij.
    """
    H_L = build_basis_matrices(2, 4, kind="hamilton", dtype=torch.float32).to(device)  # [4, 4, 4]
    # Right-multiplication quaternions (q -> q * e_a): commute with all of H_L!
    H_R = torch.tensor(
        [
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],      # * 1
            [[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, -1, 0]],    # * i
            [[0, 0, -1, 0], [0, 0, 0, -1], [1, 0, 0, 0], [0, 1, 0, 0]],    # * j
            [[0, 0, 0, -1], [0, 0, 1, 0], [0, -1, 0, 0], [1, 0, 0, 0]],    # * k
        ],
        dtype=torch.float32,
        device=device,
    )
    # 4 subspaces, each [4, 4, 4] -> normalized [4, 4, 16]
    subs = []
    for a in range(4):
        mats_a = torch.matmul(H_L, H_R[a].unsqueeze(0))  # [4, 4, 4]
        subs.append(mats_a.reshape(4, 16) / 2.0)         # orthonormal rows!
    all16 = torch.cat(subs, dim=0)  # [16, 16]
    orth_err = (all16 @ all16.T - torch.eye(16, device=device)).abs().max().item()
    assert orth_err < 1e-6, f"Not orthonormal: {orth_err}"
    return torch.stack(subs, dim=0), all16  # [4, 4, 16], [16, 16]


def inspect_algebra_spans(device: torch.device):
    print("=" * 88)
    print("1. EXACT LINEAR ALGEBRA SPAN OF D:\\another_llm's 4 ALGEBRAS INSIDE M_4(R) & M_8(R)")
    print("=" * 88)
    H_ham = build_basis_matrices(2, 4, kind="hamilton", dtype=torch.float32).to(device).reshape(4, 16) / 2.0
    H_sq = build_split_quaternion_basis(torch.float32).to(device).reshape(4, 16) / 2.0
    H_herm = build_hermitian_pauli_basis(torch.float32).to(device).reshape(4, 16) / 2.0
    H_weyl2 = build_basis_matrices(2, 4, kind="weyl", dtype=torch.float32).to(device).reshape(4, 16) / 2.0
    H_weyl4 = build_basis_matrices(4, 8, kind="weyl", dtype=torch.float32).to(device).reshape(8, 64) / math.sqrt(8.0)

    for name, B in [("Hamilton", H_ham), ("Split-Quat", H_sq), ("Hermitian", H_herm), ("Weyl N=2", H_weyl2)]:
        g = B @ B.T
        sym_f = sum(1 for k in range(4) if (B[k].view(4, 4) - B[k].view(4, 4).T).abs().max() < 1e-6)
        skw_f = sum(1 for k in range(4) if (B[k].view(4, 4) + B[k].view(4, 4).T).abs().max() < 1e-6)
        print(f"  {name:12s}: rank={torch.linalg.matrix_rank(B).item():2d}/16 | orth_err={(g-torch.eye(4,device=device)).abs().max().item():.1e} | sym={sym_f}, skew={skw_f}")

    U3 = torch.cat([H_ham, H_sq, H_herm], dim=0)
    U4 = torch.cat([H_ham, H_sq, H_herm, H_weyl2], dim=0)
    print(f"  Joint span rank(Hamilton + Split-Quat + Hermitian)       = {torch.linalg.matrix_rank(U3).item():2d} / 16")
    print(f"  Joint span rank(Hamilton + Split-Quat + Hermitian + W2)  = {torch.linalg.matrix_rank(U4).item():2d} / 16")
    print(f"  Weyl N=4 (8x8): rank={torch.linalg.matrix_rank(H_weyl4).item():2d} / 64")
    return {"hamilton": H_ham, "split_quat": H_sq, "hermitian": H_herm, "weyl2": H_weyl2, "weyl4": H_weyl4}


@torch.no_grad()
def analyze_pretrained_mlp(model, tokenizer, device: torch.device, bases: dict):
    print("\n" + "=" * 88)
    print("2. REAL PRETRAINED MLP STRUCTURE (Hermes-3-Llama-3.2-3B Layers 0, 1, 14, 27)")
    print("=" * 88)
    subs4, all16 = build_orthogonal_4algebra_partition(device)

    for l_idx in (0, 1, 14, 27):
        layer = model.model.layers[l_idx]
        Wg = layer.mlp.gate_proj.weight.data.float().to(device)  # [8192, 3072]
        Wu = layer.mlp.up_proj.weight.data.float().to(device)    # [8192, 3072]
        Wd = layer.mlp.down_proj.weight.data.float().to(device)  # [3072, 8192]

        # A. Neuron-triplet geometry: cos(g_k, u_k), cos(u_k, d_k), cos(g_k, d_k) across 8,192 neurons!
        gn = F.normalize(Wg, dim=-1)
        un = F.normalize(Wu, dim=-1)
        dn = F.normalize(Wd.T, dim=-1)  # [8192, 3072]
        c_gu = (gn * un).sum(dim=-1)
        c_ud = (un * dn).sum(dim=-1)
        c_gd = (gn * dn).sum(dim=-1)

        # B. Effective composed linear operator M = W_down @ W_up [3072, 3072]: Cartan Sym vs Skew split!
        M = Wd @ Wu  # [3072, 3072]
        M_sym = 0.5 * (M + M.T)
        M_skw = 0.5 * (M - M.T)
        e_sym = (M_sym.pow(2).sum() / M.pow(2).sum()).item()
        e_skw = (M_skw.pow(2).sum() / M.pow(2).sum()).item()

        # C. Fraction of weight Frobenius energy of Wg in each 4x4 algebra (isotropic baseline = 4/16 = 0.2500!)
        m, n = Wg.shape
        B4 = Wg.view(m // 4, 4, n // 4, 4).permute(0, 2, 1, 3).reshape(-1, 16)
        e_tot = B4.pow(2).sum().item()
        alg_fracs = {}
        for nm in ("hamilton", "split_quat", "hermitian", "weyl2"):
            proj = B4 @ bases[nm].T
            alg_fracs[nm] = proj.pow(2).sum().item() / e_tot

        # D. Also check M = W_down @ W_up (the actual residual-space operator!) in the 4 algebras!
        M4 = M.view(3072 // 4, 4, 3072 // 4, 4).permute(0, 2, 1, 3).reshape(-1, 16)
        m_tot = M4.pow(2).sum().item()
        m_fracs = {nm: (M4 @ bases[nm].T).pow(2).sum().item() / m_tot for nm in ("hamilton", "split_quat", "hermitian", "weyl2")}

        # E. Check singular value spectrum concentration of Wg and M!
        sv_g = torch.linalg.svdvals(Wg[:2048, :2048])
        sv_m = torch.linalg.svdvals(M)
        e_top10_g = (sv_g[:205].pow(2).sum() / sv_g.pow(2).sum()).item()
        e_top10_m = (sv_m[:307].pow(2).sum() / sv_m.pow(2).sum()).item()

        print(f"Layer {l_idx:2d}:")
        print(f"  Neuron cos(|g,u| med/p90)={c_gu.abs().median():.3f}/{c_gu.abs().quantile(0.9):.3f} | "
              f"cos(u,d mean/p10/p90)={c_ud.mean():+.3f}/{c_ud.quantile(0.1):+.3f}/{c_ud.quantile(0.9):+.3f} | "
              f"cos(g,d mean)={c_gd.mean():+.3f}")
        print(f"  M=W_down@W_up Cartan split: Sym(Herm/Split)={e_sym:.4f}, Skew(Quat)={e_skw:.4f} | "
              f"Top-10% SV energy: Wg={e_top10_g:.3f}, M={e_top10_m:.3f}")
        print(f"  W_gate 4x4 energy (iso=0.250): Ham={alg_fracs['hamilton']:.4f} Sq={alg_fracs['split_quat']:.4f} "
              f"Herm={alg_fracs['hermitian']:.4f} Weyl2={alg_fracs['weyl2']:.4f}")
        print(f"  M=WdWu 4x4 energy (iso=0.250): Ham={m_fracs['hamilton']:.4f} Sq={m_fracs['split_quat']:.4f} "
              f"Herm={m_fracs['hermitian']:.4f} Weyl2={m_fracs['weyl2']:.4f}")


@torch.no_grad()
def test_4algebra_compression_vs_leech(model, device: torch.device, bases: dict):
    print("\n" + "=" * 88)
    print("3. DIRECT COMPRESSION TEST ON LAYER-1 mlp.gate_proj (8192 x 3072) AT 0.40 - 0.75 BPW")
    print("=" * 88)
    W = model.model.layers[1].mlp.gate_proj.weight.data.float().to(device)
    m, n = W.shape
    B4 = W.view(m // 4, 4, n // 4, 4).permute(0, 2, 1, 3).reshape(-1, 16)
    e_tot = B4.pow(2).sum().item()

    subs4, all16 = build_orthogonal_4algebra_partition(device)
    # 1. Single fixed 4x4 algebra (FP32 coeffs = upper bound for 1 fixed algebra!)
    for nm in ("hamilton", "split_quat", "hermitian"):
        c = B4 @ bases[nm].T
        rec = c @ bases[nm]
        mse_rel = (B4 - rec).pow(2).sum().item() / e_tot
        # Ternary quantized coeffs (0.396 BPW)
        gam = c.abs().mean().clamp(min=1e-8)
        cq = (c / gam).round().clamp(-1, 1) * gam
        alpha = (c * cq).sum() / cq.pow(2).sum().clamp(min=1e-8)
        mse_t = (B4 - (cq * alpha) @ bases[nm]).pow(2).sum().item() / e_tot
        print(f"  Single fixed {nm:10s} (FP upper bound): relMSE={mse_rel:.4f} | Ternary (0.396 BPW): relMSE={mse_t:.4f}")

    # 2. Union-of-4-Algebras per 4x4 block (each block picks the BEST of the 4 orthogonal 4D algebras!)
    # Cost: 2-bit selector (0.125 BPW) + 4 coeffs:
    #   - 1-bit binary coeffs: (2 + 4)/16 = 0.375 BPW!
    #   - ternary coeffs:      (2 + 4*1.585)/16 = 0.521 BPW!
    #   - 2-bit coeffs:        (2 + 8)/16 = 0.625 BPW!
    #   - 2.5-bit / E4 coeffs: ~0.75 BPW!
    C_all = torch.matmul(B4, all16.T).view(-1, 4, 4)  # [N_blk, 4 algebras, 4 coeffs]
    energies = C_all.pow(2).sum(dim=-1)               # [N_blk, 4]
    best_a = energies.argmax(dim=-1)                  # [N_blk]
    idx_n = torch.arange(B4.shape[0], device=device)
    best_c = C_all[idx_n, best_a]                     # [N_blk, 4]
    best_basis = subs4[best_a]                        # [N_blk, 4, 16]

    # FP upper bound of Union-of-4-Algebras
    rec_fp = torch.bmm(best_c.unsqueeze(1), best_basis).squeeze(1)
    mse_fp = (B4 - rec_fp).pow(2).sum().item() / e_tot
    print(f"\n  Union-of-4-Algebras per-block best (FP coeffs, upper bound): relMSE={mse_fp:.4f} (SNR={-10*math.log10(mse_fp):.2f} dB)")

    # Binary coeffs (0.375 BPW!)
    s_bin = torch.where(best_c >= 0, 1.0, -1.0)
    a_bin = (best_c * s_bin).sum() / s_bin.pow(2).sum()
    rec_bin = torch.bmm((s_bin * a_bin).unsqueeze(1), best_basis).squeeze(1)
    mse_bin = (B4 - rec_bin).pow(2).sum().item() / e_tot
    print(f"  Union-of-4-Algebras + 1-bit coeffs (0.375 BPW raw):          relMSE={mse_bin:.4f} (SNR={-10*math.log10(mse_bin):.2f} dB)")

    # Ternary coeffs (0.521 BPW!)
    gam = best_c.abs().mean()
    cq = (best_c / gam).round().clamp(-1, 1)
    a_t = (best_c * cq).sum() / cq.pow(2).sum()
    rec_t = torch.bmm((cq * a_t).unsqueeze(1), best_basis).squeeze(1)
    mse_t = (B4 - rec_t).pow(2).sum().item() / e_tot
    print(f"  Union-of-4-Algebras + Ternary      (0.521 BPW raw):          relMSE={mse_t:.4f} (SNR={-10*math.log10(mse_t):.2f} dB)")

    # 3. Sparse Top-k of ALL 16 Clifford/Quaternion basis elements per 4x4 block!
    # Pick top-k largest |c_j| out of 16:
    #   k=2: log2(C(16,2)) + 2 signs = 6.91 + 2 = 8.91 bits / 16 = 0.557 BPW!
    #   k=3: log2(C(16,3)) + 3 signs = 9.13 + 3 = 12.13 bits / 16 = 0.758 BPW!
    C16 = torch.matmul(B4, all16.T)  # [N_blk, 16]
    for k in (2, 3, 4):
        vals, idxs = C16.abs().topk(k, dim=-1)
        mask = torch.zeros_like(C16)
        mask.scatter_(1, idxs, 1.0)
        # FP upper bound
        c_fp = C16 * mask
        mse_sfp = (B4 - c_fp @ all16).pow(2).sum().item() / e_tot
        # 1-bit sign only (shared scalar alpha)
        c_sgn = torch.where(C16 >= 0, 1.0, -1.0) * mask
        al = (C16 * c_sgn).sum() / c_sgn.pow(2).sum()
        mse_ss = (B4 - (c_sgn * al) @ all16).pow(2).sum().item() / e_tot
        bpw_s = (math.log2(math.comb(16, k)) + k) / 16.0
        print(f"  Top-{k}/16 Clifford/Quat basis + 1-bit signs ({bpw_s:.3f} BPW):   relMSE={mse_ss:.4f} (FP={mse_sfp:.4f}, SNR={-10*math.log10(mse_ss):.2f} dB)")

    # 4. Neuron-Permutation / Channel-Pairing Check: Can sorting/clustering the 8192 hidden neurons
    # into groups of 4 improve 4-Algebra compressibility?
    # Sort rows of W by their top-16 PCA projection angle / greedy nearest-neighbor grouping of 4!
    # Measure block correlation before vs after sorting rows by 1st principal component / cosine clustering!
    u_svd, _, _ = torch.svd_lowrank(W, q=8, niter=3)
    # Assign each row to one of 2048 clusters? Fast proxy: sort by 1D Hilbert/dominant singular vector!
    perm = torch.argsort(u_svd[:, 0])
    Wp = W[perm]
    B4p = Wp.view(m // 4, 4, n // 4, 4).permute(0, 2, 1, 3).reshape(-1, 16)
    C_p = torch.matmul(B4p, all16.T).view(-1, 4, 4)
    best_ap = C_p.pow(2).sum(dim=-1).argmax(dim=-1)
    best_cp = C_p[idx_n, best_ap]
    rec_fpp = torch.bmm(best_cp.unsqueeze(1), subs4[best_ap]).squeeze(1)
    mse_fpp = (B4p - rec_fpp).pow(2).sum().item() / e_tot
    print(f"  Union-of-4-Algebras AFTER neuron-sort (FP upper bound):      relMSE={mse_fpp:.4f} (vs {mse_fp:.4f} unsorted)")

    # 5. Reference: Golay-24 (0.500 BPW) & Leech-24 (0.750 BPW) on the EXACT SAME W!
    golay = Golay24Codebook(device)
    leech = Leech24Codebook(device)
    rg = golay.quantize(W)
    rl = leech.quantize_kissing(W)
    print(f"\n  [REF] Golay-24 Spherical (0.505 BPW):                        relMSE={rg.rel_err**2:.4f} (SNR={rg.snr_db:.2f} dB)")
    print(f"  [REF] Leech-24 Kissing   (0.755 BPW):                        relMSE={rl.rel_err**2:.4f} (SNR={rl.snr_db:.2f} dB)")


def main():
    dev = torch.device("cuda")
    bases = inspect_algebra_spans(dev)
    tok = AutoTokenizer.from_pretrained("NousResearch/Hermes-3-Llama-3.2-3B", local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained("NousResearch/Hermes-3-Llama-3.2-3B", dtype=torch.bfloat16, local_files_only=True)
    analyze_pretrained_mlp(model, tok, dev, bases)
    test_4algebra_compression_vs_leech(model, dev, bases)


if __name__ == "__main__":
    main()
