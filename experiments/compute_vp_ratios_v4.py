"""Compute exact per-row H-weighted amplitude shrinkage ratios (||w_i||_H / ||q_i||_H) for qwen4_v4_075_packed.pt.

Uses strictly disjoint WikiText-2 train Hessians (`qwen4_full_hessians.bin`, SBH1) and UD-Q8_K_XL weights.
Saves a tiny 62 MB fp16 ratio sidecar (`v4_vp_ratios.pt`) so we can test zero-extra-bit Variance-Preserving
row rescaling:
    s_new = s_mmse * (||w_i||_H / ||q_i||_H) ** gamma
for any (gamma_gu, gamma_dn) in [0, 1], with 100% zero extra bits (+0.0000 BPW, absorbed into FP16 s1/s2!).
"""

from __future__ import annotations

import gc
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/ethos/llama.cpp-qwen4/gguf-py")
sys.path.insert(0, "/home/ethos/subbit_quant")

import gguf
from subbit.full_hessian import SBH1Reader
from subbit.gguf_q8 import dequantize_ggml_to_fp32
from subbit.packed_lattice import PackedLatticeContext, decode_packed_matrix


@torch.no_grad()
def row_h_norm(W: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    """Compute sqrt((W H W^T)_ii) for each row i of W [m, n]."""
    return ((W @ H) * W).sum(dim=-1).clamp(min=1e-12).sqrt()


@torch.no_grad()
def main():
    dev = torch.device("cuda")
    t0 = time.time()
    ctx = PackedLatticeContext(dev)
    sbh1 = SBH1Reader("/home/ethos/subbit_quant/results/qwen4_full_hessians.bin")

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

    packed = torch.load("/home/ethos/subbit_quant/results/qwen4_v4_075_packed.pt", map_location="cpu", weights_only=False)
    print(f"Loaded v4 checkpoint in {time.time()-t0:.1f}s. Computing per-row H-norm ratios across 40 layers...", flush=True)

    def mv(pkg):
        return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in pkg.items()}

    ratios_gu_all = []
    ratios_dn_all = []

    for l_idx in range(40):
        tl = time.time()
        gt_g = tmap[f"blk.{l_idx}.ffn_gate_exps.weight"]
        gt_u = tmap[f"blk.{l_idx}.ffn_up_exps.weight"]
        gt_d = tmap[f"blk.{l_idx}.ffn_down_exps.weight"]
        wg = dequantize_ggml_to_fp32(gt_g.data, gt_g.tensor_type.name, tuple(int(x) for x in reversed(gt_g.shape)), dev)
        wu = dequantize_ggml_to_fp32(gt_u.data, gt_u.tensor_type.name, tuple(int(x) for x in reversed(gt_u.shape)), dev)
        wd = dequantize_ggml_to_fp32(gt_d.data, gt_d.tensor_type.name, tuple(int(x) for x in reversed(gt_d.shape)), dev)

        H_in = sbh1.get_H_in(l_idx, dev, normalize=True)
        rec_d = imap[f"blk.{l_idx}.ffn_down_exps.weight"]
        d_s2 = torch.from_numpy(rec_d["in_sum2"].copy()).to(dev)
        d_cnt = torch.from_numpy(rec_d["counts"].copy()).to(dev).reshape(256, 1).clamp(min=1.0)

        exps = packed["experts"][l_idx]
        r_gu_layer = torch.empty((256, 1024), dtype=torch.float16)
        r_dn_layer = torch.empty((256, 2048), dtype=torch.float16)

        for e in range(256):
            ec = exps[e]
            W_gu_ref = torch.cat([wg[e], wu[e]], dim=0)
            W_gu_q = decode_packed_matrix(mv(ec["gu"]), ctx, out_dtype=torch.float32)
            r_gu = (row_h_norm(W_gu_ref, H_in) / row_h_norm(W_gu_q, H_in)).clamp(0.85, 2.0)
            r_gu_layer[e] = r_gu.to(torch.float16).cpu()

            _, Wu_q = W_gu_q.chunk(2, dim=0)
            W_dn_b = decode_packed_matrix(mv(ec["dn"]), ctx, out_dtype=torch.float32)
            if ec["alpha_tie"] is not None:
                W_dn_q = W_dn_b + Wu_q.T * ec["alpha_tie"].to(dev, dtype=torch.float32).unsqueeze(0)
            else:
                W_dn_q = W_dn_b

            H_dn, cnt_e = sbh1.get_H_dn(l_idx, e, dev, normalize=True)
            if cnt_e < 256:
                h_im = (d_s2[e] / d_cnt[e]).clamp(min=1e-8)
                h_im = h_im / h_im.mean().clamp(min=1e-12)
                if cnt_e > 0:
                    beta = 64.0 / (float(cnt_e) + 64.0)
                    H_dn = (1.0 - beta) * H_dn + beta * torch.diag(h_im)
                else:
                    H_dn = torch.diag(h_im)
                H_dn = H_dn / H_dn.diag().mean().clamp(min=1e-12)

            r_dn = (row_h_norm(wd[e], H_dn) / row_h_norm(W_dn_q, H_dn)).clamp(0.85, 2.0)
            r_dn_layer[e] = r_dn.to(torch.float16).cpu()

        ratios_gu_all.append(r_gu_layer)
        ratios_dn_all.append(r_dn_layer)
        if l_idx % 10 == 0 or l_idx == 39:
            print(
                f"  Layer {l_idx:2d}/40 ({time.time()-tl:.1f}s) | mean ||w||_H/||q||_H: "
                f"gu={r_gu_layer.float().mean().item():.4f} | dn={r_dn_layer.float().mean().item():.4f}",
                flush=True,
            )
        del wg, wu, wd, H_in, d_s2, d_cnt
        torch.cuda.empty_cache()

    out_p = Path("/home/ethos/subbit_quant/results/v4_vp_ratios.pt")
    torch.save({"ratios_gu": ratios_gu_all, "ratios_dn": ratios_dn_all}, out_p)
    print(f"SAVED {out_p} ({out_p.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
