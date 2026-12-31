"""Upgrade the Top-48 Hottest Routed Experts per Layer to 3-Stage Full-H Golay3 (+0.093 BPW -> 1.273 BPW).

Leaves qwen4_fullh_120_golay2_vp.pt 100% UNTOUCHED and writes a compact standalone upgrade delta
layered on top of qwen4_118_sdpv_kl_delta.pt (preserving all 434 core INT3/4 weights + 122k SD-PV
flips, all 249 control tensors, and all 208 non-upgraded experts/layer at our 11.21 PPL baseline!).

Runs in ~6-8 minutes on a single RTX 3060 12 GB by reusing qwen4_full_hessians.bin and quantizing
only 40 x 48 = 1,920 hot experts (18.75% of routed experts).
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

sys.path.insert(0, "/home/ethos/llama.cpp-qwen4/gguf-py")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gguf
from subbit.full_hessian import SBH1Reader
from subbit.gguf_q8 import dequantize_ggml_to_fp32
from subbit.packed_lattice import (
    PackedLatticeContext,
    decode_packed_matrix,
    pack_matrix_from_w_hat,
)
from subbit.ptq import block_ldlq_quantize, quantize_linear_layer

OUT_DIR = Path("/home/ethos/subbit_quant/results")
DEFAULT_GGUF_Q8 = (
    "/home/ethos/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/"
    "snapshots/b068eeccbecff93347583944ec4d42bca763b8ce/UD-Q8_K_XL/"
    "Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf"
)
DEFAULT_IMATRIX = (
    "/home/ethos/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/"
    "snapshots/b068eeccbecff93347583944ec4d42bca763b8ce/imatrix_unsloth.gguf_file"
)


def load_imatrix(imatrix_path: str) -> Dict[str, Dict[str, np.ndarray]]:
    r = gguf.GGUFReader(imatrix_path, mode="r")
    imap: Dict[str, Dict[str, np.ndarray]] = {}
    for t in r.tensors:
        for suf in (".in_sum2", ".counts"):
            if t.name.endswith(suf):
                base = t.name[: -len(suf)]
                key = suf[1:]
                shape_pt = tuple(int(x) for x in reversed(t.shape))
                imap.setdefault(base, {})[key] = np.array(t.data, dtype=np.float32).reshape(shape_pt)
                break
    return imap


@torch.no_grad()
def _row_h_norm(W: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    return ((W @ H) * W).sum(dim=-1).clamp(min=1e-12).sqrt()


@torch.no_grad()
def batched_fullh_golay3_wgu(
    wg_all: torch.Tensor,
    wu_all: torch.Tensor,
    e_ids: List[int],
    H_in: torch.Tensor,
    seed: int,
    ctx: PackedLatticeContext,
    *,
    damp_frac: float = 0.03,
    bcd_sweeps: int = 2,
    outlier_thresh: float = 100.0,
    max_outliers: int = 2,
    chunk_experts: int = 24,
):
    m = 2 * wg_all.shape[1]  # 1024
    n = wg_all.shape[2]      # 2048
    dev = H_in.device
    codebooks = {"golay": ctx.golay, "leech": ctx.leech}

    h_diag = H_in.diag().clamp(min=0.0)
    h_med = h_diag.median().clamp(min=1e-12)
    cand = torch.where(h_diag > outlier_thresh * h_med)[0]
    outlier_cols = None
    if cand.numel() > 0 and max_outliers > 0:
        if cand.numel() > max_outliers:
            cand = cand[torch.topk(h_diag[cand], k=max_outliers).indices]
        outlier_cols = cand.sort().values

    qL = ctx.get_hadamard(m, seed)
    qR = ctx.get_hadamard(n, seed + 17)
    H_bulk = H_in.clone()
    if outlier_cols is not None:
        H_bulk[outlier_cols, :] = 0.0
        H_bulk[:, outlier_cols] = 0.0
    H_rot_n = qR.transform_matrix(H_bulk, qR)
    H_rot_n = 0.5 * (H_rot_n + H_rot_n.T)
    h_mean = H_rot_n.diag().mean().clamp(min=1e-6)
    H_rot_n = H_rot_n + (damp_frac * h_mean) * torch.eye(n, device=dev)

    n_pad = n + ((24 - (n % 24)) % 24)
    H_pad = torch.zeros((n_pad, n_pad), device=dev, dtype=torch.float32)
    H_pad[:n, :n] = H_rot_n
    if n_pad > n:
        H_pad[n:, n:] = h_mean * torch.eye(n_pad - n, device=dev)

    pkgs_cpu: List[dict] = []
    wu_hats_fp16: List[torch.Tensor] = []
    vp_ratios_gu: List[float] = []

    bpw_lat = 1.50 * (n_pad / n)
    bpw_scale = (m * 3.0 * 16.0) / (m * n)
    n_out = int(outlier_cols.numel()) if outlier_cols is not None else 0
    bpw_out = (n_out * (m * 16.0 + 16.0)) / (m * n)
    bpw_each = bpw_lat + bpw_scale + bpw_out

    for s in range(0, len(e_ids), chunk_experts):
        sub_ids = e_ids[s : min(s + chunk_experts, len(e_ids))]
        B_exp = len(sub_ids)
        out_vals_list: List[torch.Tensor | None] = []
        ref_norms_list: List[torch.Tensor] = []
        W_pad_batch = torch.zeros((B_exp * m, n_pad), device=dev, dtype=torch.float32)
        for idx_b, eid in enumerate(sub_ids):
            W = torch.cat([wg_all[eid], wu_all[eid]], dim=0)
            ref_norms_list.append(_row_h_norm(W, H_in))
            if outlier_cols is not None:
                ov = W[:, outlier_cols].half().float()
                W[:, outlier_cols] = 0.0
            else:
                ov = None
            out_vals_list.append(ov)
            W_pad_batch[idx_b * m : (idx_b + 1) * m, :n] = qR.transform_matrix(W, qL)
            del W

        W_q_batch, idx_meta, rs_batch = block_ldlq_quantize(
            W_pad_batch,
            H_pad,
            method="golay3",
            codebooks=codebooks,
            n_radii=1,
            use_ldlq=True,
            hessian_rescale=True,
            bcd_sweeps=bcd_sweeps,
            return_scale=True,
        )
        del W_pad_batch

        dummy_w = torch.empty((m, n), device=dev, dtype=torch.float32)
        for idx_b in range(B_exp):
            r0, r1 = idx_b * m, (idx_b + 1) * m
            w_q_e = W_q_batch[r0:r1]
            rs_e = rs_batch[r0:r1]
            pkg = pack_matrix_from_w_hat(
                dummy_w,
                method="golay3",
                seed=seed,
                ctx=ctx,
                outlier_cols=outlier_cols,
                outlier_vals_fp16=out_vals_list[idx_b],
                row_scale_1=rs_e[:, 0],
                row_scale_2=rs_e[:, 1],
                row_scale_3=rs_e[:, 2],
                w_q_pad=w_q_e,
                idx_packed=idx_meta["idx12"][r0:r1],
                idx3_packed=idx_meta["idx3"][r0:r1],
            )
            W_dec = decode_packed_matrix(pkg, ctx, out_dtype=torch.float32)
            r_gu = (ref_norms_list[idx_b] / _row_h_norm(W_dec, H_in)).clamp(0.85, 2.0).mean().item()
            vp_ratios_gu.append(float(r_gu))
            _, wu_h = W_dec.to(torch.float16).chunk(2, dim=0)
            pkgs_cpu.append({k: (v.cpu() if torch.is_tensor(v) else v) for k, v in pkg.items()})
            wu_hats_fp16.append(wu_h.clone())
            del pkg, W_dec

        del W_q_batch, rs_batch, dummy_w, ref_norms_list
        torch.cuda.empty_cache()

    return pkgs_cpu, wu_hats_fp16, vp_ratios_gu, bpw_each


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gguf-shard1", type=str, default=DEFAULT_GGUF_Q8)
    parser.add_argument("--imatrix", type=str, default=DEFAULT_IMATRIX)
    parser.add_argument("--full-hessians", type=str, default=str(OUT_DIR / "qwen4_full_hessians.bin"))
    parser.add_argument("--top48-file", type=str, default=str(OUT_DIR / "top48_experts.bin"))
    parser.add_argument("--base-delta", type=str, default=str(OUT_DIR / "qwen4_118_sdpv_kl_delta.pt"))
    parser.add_argument("--out-delta", type=str, default=str(OUT_DIR / "qwen4_127_hot48_golay3_init.pt"))
    parser.add_argument("--damp", type=float, default=0.03)
    parser.add_argument("--bcd", type=int, default=2)
    parser.add_argument("--vp-gamma-gu", type=float, default=1.15)
    parser.add_argument("--vp-gamma-dn", type=float, default=1.35)
    args = parser.parse_args()

    device = torch.device("cuda")
    t0 = time.time()
    print("==================================================================", flush=True)
    print("Building Top-48 Hot-Expert Full-H Golay3 Standalone Upgrade Delta", flush=True)
    print(f"  Warm-start delta : {args.base_delta}", flush=True)
    print(f"  Output delta     : {args.out_delta}", flush=True)
    print(f"  damp={args.damp}, bcd={args.bcd}, vp=({args.vp_gamma_gu},{args.vp_gamma_dn})", flush=True)
    print("==================================================================", flush=True)

    sbh = SBH1Reader(args.full_hessians)
    imap = load_imatrix(args.imatrix)
    reader = gguf.GGUFReader(args.gguf_shard1, mode="r")
    tmap = {t.name: t for t in reader.tensors}
    top48 = np.fromfile(args.top48_file, dtype=np.int32).reshape(40, 48)

    delta = torch.load(args.base_delta, map_location="cpu", weights_only=False)
    delta_exps = delta.setdefault("experts", {})

    ctx = PackedLatticeContext(device=device)
    codebooks = {"golay": ctx.golay, "leech": ctx.leech}

    extra_bits_total = 0.0
    dn_errs_all = []
    herm_total = 0

    for l_idx in range(40):
        tl = time.time()
        hot_ids = [int(x) for x in top48[l_idx]]

        g_t = tmap[f"blk.{l_idx}.ffn_gate_exps.weight"]
        u_t = tmap[f"blk.{l_idx}.ffn_up_exps.weight"]
        d_t = tmap[f"blk.{l_idx}.ffn_down_exps.weight"]
        wg_all = dequantize_ggml_to_fp32(g_t.data, g_t.tensor_type.name, tuple(int(x) for x in reversed(g_t.shape)), device)
        wu_all = dequantize_ggml_to_fp32(u_t.data, u_t.tensor_type.name, tuple(int(x) for x in reversed(u_t.shape)), device)
        wd_all = dequantize_ggml_to_fp32(d_t.data, d_t.tensor_type.name, tuple(int(x) for x in reversed(d_t.shape)), device)
        E, H_dim, D_dim = wg_all.shape  # 256, 512, 2048

        H_in_l = sbh.get_H_in(l_idx, device, normalize=True)
        # Keep exact same W_gu Hadamard seed as Golay2 base so layer-wide x_rot is shared!
        seed_gu = 200000 + l_idx * 100 + 1
        gu_pkgs, wu_hats, vpg_list, bpw_gu = batched_fullh_golay3_wgu(
            wg_all,
            wu_all,
            hot_ids,
            H_in_l,
            seed=seed_gu,
            ctx=ctx,
            damp_frac=args.damp,
            bcd_sweeps=args.bcd,
            outlier_thresh=100.0,
            max_outliers=2,
            chunk_experts=24,
        )
        del wg_all, wu_all, H_in_l
        torch.cuda.empty_cache()

        rec_d = imap[f"blk.{l_idx}.ffn_down_exps.weight"]
        d_s2 = torch.from_numpy(rec_d["in_sum2"].copy()).to(device)
        d_cnt = torch.from_numpy(rec_d["counts"].copy()).to(device).reshape(E, 1).clamp(min=1.0)

        ld = delta_exps.setdefault(l_idx, {})
        layer_dn_errs = []

        # Golay2 exact BPW reference for W_gu (1.0390625 with 2 outliers) & W_dn (1.15625 with 2 outliers)
        bpw_gu_g2 = 1.0 * (2064.0 / 2048.0) + (2.0 * 16.0) / 2048.0 + (2.0 * (1024.0 * 16.0 + 16.0)) / (1024.0 * 2048.0)

        for idx_k, e in enumerate(hot_ids):
            Wd_e = wd_all[e]
            Wu_hat = wu_hats[idx_k].float()

            alpha_tie = None
            u_cols = Wu_hat.T  # [2048, 512]
            u_norm2 = (u_cols * u_cols).sum(dim=0).clamp(min=1e-12)
            alpha_q = ((Wd_e * u_cols).sum(dim=0) / u_norm2).half().float()
            diff_h = Wd_e - u_cols * alpha_q.unsqueeze(0)
            gain = 1.0 - float((diff_h * diff_h).sum().item()) / max(float((Wd_e * Wd_e).sum().item()), 1e-12)
            if gain >= 0.03:
                alpha_tie = alpha_q.to(torch.float16)
                Wd_to_q = diff_h
                herm_total += 1
            else:
                Wd_to_q = Wd_e

            H_dn_full, cnt_e = sbh.get_H_dn(l_idx, e, device, normalize=True)
            h_dn_im = (d_s2[e] / d_cnt[e]).clamp(min=1e-8)
            h_dn_im = h_dn_im / h_dn_im.mean().clamp(min=1e-12)
            if cnt_e >= 256:
                H_dn_use = H_dn_full
            elif cnt_e > 0:
                beta = 64.0 / (float(cnt_e) + 64.0)
                H_dn_use = (1.0 - beta) * H_dn_full + beta * torch.diag(h_dn_im)
            else:
                H_dn_use = torch.diag(h_dn_im)

            seed_dn = 200000 + l_idx * 4000 + e * 10 + 3
            res_dn = quantize_linear_layer(
                Wd_to_q,
                H_dn_use,
                method="golay3",
                codebooks=codebooks,
                use_incoherence=True,
                use_ldlq=True,
                bcd_sweeps=args.bcd,
                damp_frac=args.damp,
                outlier_thresh=100.0,
                max_outliers=2,
                seed=seed_dn,
                return_extras=True,
            )
            rs = res_dn.row_scale
            pkg_dn = pack_matrix_from_w_hat(
                res_dn.w_hat,
                method="golay3",
                seed=seed_dn,
                ctx=ctx,
                outlier_cols=res_dn.outlier_cols,
                outlier_vals_fp16=res_dn.outlier_vals,
                row_scale_1=rs[:, 0],
                row_scale_2=rs[:, 1],
                row_scale_3=rs[:, 2],
                w_q_pad=res_dn.w_q_pad,
                idx_packed=res_dn.idx_packed,
                idx3_packed=res_dn.idx3_packed,
            )
            layer_dn_errs.append(res_dn.hessian_rel_err)

            Wd_dec_b = decode_packed_matrix(pkg_dn, ctx, out_dtype=torch.float32)
            Wd_dec_tot = (Wd_dec_b + u_cols * alpha_tie.float().unsqueeze(0)) if alpha_tie is not None else Wd_dec_b
            r_dn = (_row_h_norm(Wd_e, H_dn_use) / _row_h_norm(Wd_dec_tot, H_dn_use)).clamp(0.85, 2.0).mean().item()
            del Wd_dec_b, Wd_dec_tot

            pkg_gu_c = gu_pkgs[idx_k]
            pkg_dn_c = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in pkg_dn.items()}
            alpha_c = alpha_tie.cpu() if alpha_tie is not None else None

            sg = float(vpg_list[idx_k] ** args.vp_gamma_gu) if args.vp_gamma_gu != 0.0 else 1.0
            sd = float(r_dn ** args.vp_gamma_dn) if args.vp_gamma_dn != 0.0 else 1.0
            for p_c, sc in ((pkg_gu_c, sg), (pkg_dn_c, sd)):
                if sc != 1.0:
                    p_c["s1"] = (p_c["s1"].float() * sc).to(torch.float16)
                    p_c["s2"] = (p_c["s2"].float() * sc).to(torch.float16)
                    p_c["s3"] = (p_c["s3"].float() * sc).to(torch.float16)
                    if p_c["out_vals"] is not None:
                        p_c["out_vals"] = (p_c["out_vals"].float() * sc).to(torch.float16)
            if alpha_c is not None and (sd != 1.0 or sg != 1.0):
                alpha_c = (alpha_c.float() * (sd / sg)).to(torch.float16)

            def _to_delta_sub(p_c: dict) -> dict:
                return {
                    "method": "golay3",
                    "seed": p_c["seed"],
                    "idx_full": p_c["idx"],
                    "idx3_full": p_c["idx3"],
                    "s1": p_c["s1"],
                    "s2": p_c["s2"],
                    "s3": p_c["s3"],
                    "out_cols": p_c["out_cols"],
                    "out_vals": p_c["out_vals"],
                }

            ld[e] = {
                "gu": _to_delta_sub(pkg_gu_c),
                "dn": _to_delta_sub(pkg_dn_c),
                "alpha_tie": alpha_c,
            }

            # Honest extra bits added over Golay2 (3rd Golay stage 12 bits/24 padded wts + 1 extra fp16 scale/row)
            extra_gu = (bpw_gu - bpw_gu_g2) * (2 * H_dim * D_dim)
            extra_dn = (0.50 * (528.0 / 512.0) + 16.0 / 512.0) * (H_dim * D_dim)
            extra_bits_total += extra_gu + extra_dn

        dn_errs_all.extend(layer_dn_errs)
        del wd_all, gu_pkgs, wu_hats, d_s2, d_cnt
        torch.cuda.empty_cache()
        if (l_idx + 1) % 4 == 0 or l_idx == 0:
            print(
                f"  [L{l_idx:02d}/39] 48 hot experts -> Golay3 | mean W_dn H-err={np.mean(layer_dn_errs):.4f} | "
                f"{time.time()-tl:.1f}s (elap {(time.time()-t0)/60:.1f}m)",
                flush=True,
            )

    extra_bpw = extra_bits_total / 34.00e9
    total_bpw = 1.1803 + extra_bpw
    delta["meta"] = {
        "desc": "Top-48 hot experts/layer upgraded to Full-H Golay3 (+VP) on top of 1.18 SD-PV baseline",
        "extra_bpw_over_118": round(extra_bpw, 5),
        "honest_global_bpw": round(total_bpw, 5),
        "mean_dn_h_err": round(float(np.mean(dn_errs_all)), 5),
        "herm_tied": herm_total,
    }
    torch.save(delta, args.out_delta)
    sz_mb = Path(args.out_delta).stat().st_size / (1024 * 1024)
    print("==================================================================", flush=True)
    print(f"[DONE] Saved {args.out_delta} ({sz_mb:.1f} MB) in {(time.time()-t0)/60:.1f}m!", flush=True)
    print(f"  Honest extra BPW : +{extra_bpw:.4f} BPW -> {total_bpw:.4f} BPW global ({total_bpw*34.00/8:.2f} GB packed)", flush=True)
    print(f"  Mean W_dn H-err  : {np.mean(dn_errs_all):.4f} | Herm-tied: {herm_total}/1920", flush=True)
    print("==================================================================", flush=True)


if __name__ == "__main__":
    main()
