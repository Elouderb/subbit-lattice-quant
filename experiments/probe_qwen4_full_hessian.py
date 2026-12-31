"""30-second quantitative ablation of Full Off-Diagonal Hessians on Qwen4-35B-A3B (Layers 0 & 19).

Measures:
  1. Effective rank & top-k energy spectrum of H_in[l], per-expert H_probe[l,e], and H_dn[l,e].
  2. True H_err (evaluated under the EXACT per-expert full Hessian!) comparing:
       - Diagonal imatrix (previous baseline)
       - Layer-wide Full H_in[l] (allows 10x faster batched LDLQ across all 256 experts!)
       - Correlation-grafted Full H_in_graft[l,e] = D_e^{1/2} C_in[l] D_e^{1/2}
       - Exact Per-Expert Full H_in_probe[l,e] (oracle)
       - Exact Per-Expert Full H_dn[l,e] vs Diagonal h_dn!
"""

from __future__ import annotations

import math
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/home/ethos/llama.cpp-qwen4/gguf-py")
sys.path.insert(0, "/home/ethos/subbit_quant")

import gguf
from subbit.full_hessian import SBH1Reader, graft_correlation_hessian
from subbit.gguf_q8 import dequantize_ggml_to_fp32
from subbit.packed_lattice import PackedLatticeContext
from subbit.ptq import quantize_linear_layer


def eff_rank(H: torch.Tensor) -> tuple[float, float, float]:
    ev = torch.linalg.eigvalsh(0.5 * (H + H.T)).flip(0).clamp(min=0.0)
    s = ev.sum().clamp(min=1e-12)
    p = (ev / s).clamp(min=1e-12)
    er = float(torch.exp(-(p * p.log()).sum()).item())
    top64 = float((ev[:64].sum() / s).item())
    top256 = float((ev[:256].sum() / s).item())
    return er, top64, top256


def h_rel_err(W_hat: torch.Tensor, W: torch.Tensor, H_eval: torch.Tensor) -> float:
    diff = W_hat - W
    num = float((torch.matmul(diff, H_eval) * diff).sum().item())
    den = float((torch.matmul(W, H_eval) * W).sum().item())
    return math.sqrt(max(num, 0.0) / max(den, 1e-12))


@torch.no_grad()
def main():
    dev = torch.device("cuda")
    ctx = PackedLatticeContext(dev)
    codebooks = {"golay": ctx.golay, "leech": ctx.leech}

    sbh = SBH1Reader("/home/ethos/subbit_quant/results/qwen4_full_hessians.bin")
    g_path = (
        "/home/ethos/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/"
        "snapshots/b068eeccbecff93347583944ec4d42bca763b8ce/UD-Q8_K_XL/"
        "Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf"
    )
    im_path = (
        "/home/ethos/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/"
        "snapshots/b068eeccbecff93347583944ec4d42bca763b8ce/imatrix_unsloth.gguf_file"
    )
    rg = gguf.GGUFReader(g_path)
    ri = gguf.GGUFReader(im_path)
    tmap = {t.name: t for t in rg.tensors}
    imap = {}
    for t in ri.tensors:
        for suf in (".in_sum2", ".counts"):
            if t.name.endswith(suf):
                imap.setdefault(t.name[: -len(suf)], {})[suf[1:]] = np.array(t.data, dtype=np.float32).reshape(
                    tuple(int(x) for x in reversed(t.shape))
                )

    print("=== 1. HESSIAN SPECTRUM & EFFECTIVE RANK ===", flush=True)
    for l_idx in (0, 10, 19, 30, 39):
        Hl = sbh.get_H_in(l_idx, dev)
        er, t64, t256 = eff_rank(Hl)
        print(
            f"  H_in[L{l_idx:2d}] (tok={sbh.cnt_in[l_idx]:5d}): eff_rank={er:6.1f}/2048 | "
            f"top64={100*t64:5.1f}% | top256={100*t256:5.1f}%",
            flush=True,
        )

    for slot, l_idx in ((0, 0), (1, 19)):
        print(f"\n=== 2. LAYER {l_idx} QUANTIZATION ABLATION (evaluated under TRUE per-expert H!) ===", flush=True)
        gt_g = tmap[f"blk.{l_idx}.ffn_gate_exps.weight"]
        gt_u = tmap[f"blk.{l_idx}.ffn_up_exps.weight"]
        gt_d = tmap[f"blk.{l_idx}.ffn_down_exps.weight"]
        wg = dequantize_ggml_to_fp32(gt_g.data, gt_g.tensor_type.name, tuple(int(x) for x in reversed(gt_g.shape)), dev)
        wu = dequantize_ggml_to_fp32(gt_u.data, gt_u.tensor_type.name, tuple(int(x) for x in reversed(gt_u.shape)), dev)
        wd = dequantize_ggml_to_fp32(gt_d.data, gt_d.tensor_type.name, tuple(int(x) for x in reversed(gt_d.shape)), dev)

        H_layer = sbh.get_H_in(l_idx, dev)
        im_g = torch.from_numpy(imap[f"blk.{l_idx}.ffn_gate_exps.weight"]["in_sum2"]).to(dev)
        im_gc = torch.from_numpy(imap[f"blk.{l_idx}.ffn_gate_exps.weight"]["counts"]).to(dev).reshape(256, 1).clamp(min=1.0)
        im_d = torch.from_numpy(imap[f"blk.{l_idx}.ffn_down_exps.weight"]["in_sum2"]).to(dev)
        im_dc = torch.from_numpy(imap[f"blk.{l_idx}.ffn_down_exps.weight"]["counts"]).to(dev).reshape(256, 1).clamp(min=1.0)

        # Pick top-4 most active experts in probe set 0..31
        top_e = np.argsort(-sbh.cnt_probe[slot])[:4]
        for meth in ("golay", "leech", "golay2"):
            errs_in = {k: [] for k in ("diag_imat", "full_layer_d03", "full_layer_d01", "full_graft_d03", "full_oracle_d03")}
            errs_dn = {k: [] for k in ("diag_imat", "full_exp_d03", "full_exp_d01")}
            for e in top_e:
                H_true_in, cnt_p = sbh.get_H_probe(slot, int(e), dev)
                H_true_dn, cnt_d = sbh.get_H_dn(l_idx, int(e), dev)
                if meth == "leech":
                    er_p, t64_p, _ = eff_rank(H_true_in)
                    er_d, t64_d, _ = eff_rank(H_true_dn)
                    print(
                        f"    [exp {int(e):2d}] tok={cnt_p:4d} | H_in_exp eff_rank={er_p:5.1f}/2048 (top64={100*t64_p:4.1f}%) | "
                        f"H_dn_exp eff_rank={er_d:5.1f}/512 (top64={100*t64_d:4.1f}%)",
                        flush=True,
                    )
                W_gu = torch.cat([wg[e], wu[e]], dim=0)
                h_e = (im_g[e] / im_gc[e]).clamp(min=1e-8)
                h_e = h_e / h_e.mean().clamp(min=1e-12)
                H_graft = graft_correlation_hessian(H_layer, h_e)

                for tag, H_use, df in [
                    ("diag_imat", torch.diag(h_e), 0.10),
                    ("full_layer_d03", H_layer, 0.03),
                    ("full_layer_d01", H_layer, 0.01),
                    ("full_graft_d03", H_graft, 0.03),
                    ("full_oracle_d03", H_true_in, 0.03),
                ]:
                    res = quantize_linear_layer(
                        W_gu, H_use, method=meth, codebooks=codebooks,
                        use_incoherence=True, use_ldlq=True, bcd_sweeps=1,
                        damp_frac=df, outlier_thresh=100.0, max_outliers=4, seed=42 + int(e),
                    )
                    errs_in[tag].append(h_rel_err(res.w_hat, W_gu, H_true_in))

                h_dn_e = (im_d[e] / im_dc[e]).clamp(min=1e-8)
                h_dn_e = h_dn_e / h_dn_e.mean().clamp(min=1e-12)
                for tag, H_use, df in [
                    ("diag_imat", torch.diag(h_dn_e), 0.10),
                    ("full_exp_d03", H_true_dn, 0.03),
                    ("full_exp_d01", H_true_dn, 0.01),
                ]:
                    res = quantize_linear_layer(
                        wd[e], H_use, method=meth, codebooks=codebooks,
                        use_incoherence=True, use_ldlq=True, bcd_sweeps=1,
                        damp_frac=df, outlier_thresh=100.0, max_outliers=4, seed=99 + int(e),
                    )
                    errs_dn[tag].append(h_rel_err(res.w_hat, wd[e], H_true_dn))

            print(
                f"  [{meth:6s}] W_gu TRUE H_err: diag={np.mean(errs_in['diag_imat']):.4f} | "
                f"layer(d.03)={np.mean(errs_in['full_layer_d03']):.4f} | layer(d.01)={np.mean(errs_in['full_layer_d01']):.4f} | "
                f"graft(d.03)={np.mean(errs_in['full_graft_d03']):.4f} | oracle(d.03)={np.mean(errs_in['full_oracle_d03']):.4f}",
                flush=True,
            )
            print(
                f"  [{meth:6s}] W_dn TRUE H_err: diag={np.mean(errs_dn['diag_imat']):.4f} | "
                f"full_exp(d.03)={np.mean(errs_dn['full_exp_d03']):.4f} | full_exp(d.01)={np.mean(errs_dn['full_exp_d01']):.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
