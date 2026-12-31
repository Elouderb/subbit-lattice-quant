"""Compare Tier-0 (Pure Zero-Backprop PTQ) vs Tier-1a (Blockwise Calibration) vs Tier-1b (Micro-KL) on GPT-2.

Strictly honest total BPW accounting (including all scales & quantized low-rank factors).
Discrete Golay-24 (0.50 BPW) and Leech-24 (0.75 BPW) lattice weights are 100% FROZEN in Tier-1!
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from subbit.eval_llm import eval_perplexity, get_wikitext2_tokens, make_chunks
from subbit.lattices import E8Codebook, Golay24Codebook, Leech24Codebook
from subbit.ptq import (
    _quantize_lowrank_factor,
    fit_hessian_weighted_lowrank,
    quantize_linear_layer,
)


LNAMES = ["attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj"]


def _int4_ste(x: torch.Tensor, dim: int, bits: int = 4) -> torch.Tensor:
    if bits >= 16:
        return x
    qmax = float((1 << (bits - 1)) - 1)
    s = x.detach().abs().amax(dim=dim, keepdim=True).clamp(min=1e-8) / qmax
    xq = (x / s).round().clamp(-qmax, qmax) * s
    return x + (xq - x).detach()


class FrozenLatticeAdapter(nn.Module):
    """Wraps a frozen sub-bit lattice matrix W_lat [m, n] with tunable row scale & optional quantized low-rank U@V."""

    def __init__(
        self,
        w_lat: torch.Tensor,          # [m, n] frozen discrete lattice weights
        bias: Optional[torch.Tensor],
        u_init: Optional[torch.Tensor] = None,
        v_init: Optional[torch.Tensor] = None,
        lr_bits: int = 4,
    ) -> None:
        super().__init__()
        self.register_buffer("w_lat", w_lat.float().detach())
        self.row_scale = nn.Parameter(torch.ones(w_lat.shape[0], 1, device=w_lat.device))
        self.bias = nn.Parameter(bias.float().detach().clone()) if bias is not None else None
        self.lr_bits = lr_bits
        if u_init is not None and v_init is not None:
            self.U = nn.Parameter(u_init.float().detach().clone())
            self.V = nn.Parameter(v_init.float().detach().clone())
        else:
            self.U = None
            self.V = None

    def effective_weight(self, hard: bool = False) -> torch.Tensor:
        w = self.w_lat * self.row_scale
        if self.U is not None and self.V is not None:
            if hard:
                uq, vq = _quantize_lowrank_factor(self.U.detach(), self.V.detach(), bits=self.lr_bits)
                w = w + uq @ vq
            else:
                uq = _int4_ste(self.U, dim=0, bits=self.lr_bits)
                vq = _int4_ste(self.V, dim=1, bits=self.lr_bits)
                w = w + uq @ vq
        return w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.effective_weight(hard=not self.training), self.bias)


def run_experiment(
    name: str,
    base_state: Dict[str, torch.Tensor],
    model: nn.Module,
    cal_chunks: torch.Tensor,
    tst_chunks: torch.Tensor,
    fp_h0: List[torch.Tensor],
    fp_cal_logits: List[torch.Tensor],
    device: torch.device,
    cbs: dict,
    method: str,
    lr_rank: int = 0,
    lr_bits: int = 4,
    tier1a_steps: int = 0,
    tier1b_steps: int = 0,
    drift_absorb: bool = True,
) -> dict:
    t0 = time.perf_counter()
    model.load_state_dict(base_state)
    model.to(device).eval()

    cur_fp = [h.clone() for h in fp_h0]
    cur_q = [h.clone() for h in fp_h0]
    tot_p, tot_b = 0, 0.0

    # Keep adapters if Tier-1b is requested
    adapters: Dict[Tuple[int, str], FrozenLatticeAdapter] = {}
    orig_forwards: Dict[Tuple[int, str], object] = {}

    for b_idx, blk in enumerate(model.transformer.h):
        named = dict(blk.named_modules())

        # 1. Capture FP sublayer inputs + FP block target outputs
        fp_sub = {nm: [] for nm in LNAMES}
        fp_out = []
        hs = []
        for nm in LNAMES:
            def _mk(n):
                return lambda m, inp, o: fp_sub[n].append(inp[0].detach().cpu())
            hs.append(named[nm].register_forward_hook(_mk(nm)))
        with torch.no_grad():
            for h in cur_fp:
                o = blk(h.to(device))
                fp_out.append((o[0] if isinstance(o, tuple) else o).detach().cpu())
        for h in hs:
            h.remove()

        # 2. Capture Quantized-Prefix Hessians + cross-cov + means
        H_q, C_fq, mean_xf, mean_xq, cnt = {}, {}, {}, {}, {nm: 0 for nm in LNAMES}
        bi = [0]
        hs = []
        for nm in LNAMES:
            def _mkq(n):
                def _hk(m, inp, o):
                    xq = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                    xf = fp_sub[n][bi[0]].to(device).float().reshape(-1, xq.shape[-1])
                    d = xq.shape[-1]
                    if n not in H_q:
                        H_q[n] = torch.zeros((d, d), device=device)
                        C_fq[n] = torch.zeros((d, d), device=device)
                        mean_xf[n] = torch.zeros(d, device=device)
                        mean_xq[n] = torch.zeros(d, device=device)
                    H_q[n].addmm_(xq.T, xq)
                    C_fq[n].addmm_(xf.T, xq)
                    mean_xf[n] += xf.sum(dim=0)
                    mean_xq[n] += xq.sum(dim=0)
                    cnt[n] += xq.shape[0]
                return _hk
            hs.append(named[nm].register_forward_hook(_mkq(nm)))
        with torch.no_grad():
            for idx_b, h in enumerate(cur_q):
                bi[0] = idx_b
                blk(h.to(device))
        for h in hs:
            h.remove()
        for nm in LNAMES:
            H_q[nm] /= cnt[nm]
            C_fq[nm] /= cnt[nm]
            mean_xf[nm] /= cnt[nm]
            mean_xq[nm] /= cnt[nm]

        # 3. Tier-0 Quantization (Block-24 LDLQ + BCD3 + DriftAbs + BiasAbs)
        blk_adapters: Dict[str, FrozenLatticeAdapter] = {}
        for l_i, nm in enumerate(LNAMES):
            mod = named[nm]
            W_orig = mod.weight.data.T.contiguous()
            m_out, n_in = W_orig.shape
            H = H_q[nm]

            if drift_absorb and b_idx > 0:
                lam = 0.15 * H.diag().mean().clamp(min=1e-6)
                H_reg = H + torch.eye(n_in, device=device) * lam
                W_tgt = torch.linalg.solve(H_reg, (W_orig.float() @ C_fq[nm]).T).T
            else:
                W_tgt = W_orig.float()

            # Quantize lattice + low-rank
            res = quantize_linear_layer(
                W_orig,
                H,
                method=method,
                codebooks=cbs,
                bcd_sweeps=3,
                lowrank_rank=lr_rank,
                lowrank_bits=lr_bits,
                alt_iters=2,
                damp_frac=0.10,
                damp_lr=2.0,
                seed=42 + b_idx * 100 + l_i * 7,
                W_target_override=W_tgt,
            )
            tot_p += W_orig.numel()
            tot_b += res.bpw_total * W_orig.numel()

            # Zero-bit bias absorption
            new_bias = None
            if mod.bias is not None:
                new_bias = mod.bias.data.float() + (W_orig.float() @ mean_xf[nm] - res.w_hat.float() @ mean_xq[nm])
                mod.bias.data.copy_(new_bias.to(mod.bias.dtype))

            if tier1a_steps > 0 or tier1b_steps > 0:
                # Build frozen lattice + low-rank adapter matching exact Tier-0 bit budget
                if lr_rank > 0:
                    # Extract exact lattice-only part by subtracting LR SVD fit of residual
                    H_lr = H + 2.0 * H.diag().mean().clamp(min=1e-6) * torch.eye(n_in, device=device)
                    L_lr = torch.linalg.cholesky(H_lr)
                    # Note: quantize_linear_layer already ran alt_iters; get lattice by subtracting final LR
                    # Cleanest: re-run 1 lattice pass on W_tgt - W_lr0 so W_lat is 100% pure discrete lattice!
                    w_lr0, _, _ = fit_hessian_weighted_lowrank(W_tgt, L_lr, rank=lr_rank, lr_bits=lr_bits)
                    res_lat = quantize_linear_layer(
                        W_orig,
                        H,
                        method=method,
                        codebooks=cbs,
                        bcd_sweeps=3,
                        lowrank_rank=0,
                        damp_frac=0.10,
                        seed=42 + b_idx * 100 + l_i * 7,
                        W_target_override=W_tgt - w_lr0,
                    )
                    w_lat = res_lat.w_hat.float()
                    _, U0, V0 = fit_hessian_weighted_lowrank(W_tgt - w_lat, L_lr, rank=lr_rank, lr_bits=16)
                    ad = FrozenLatticeAdapter(w_lat, new_bias, U0, V0, lr_bits=lr_bits).to(device)
                else:
                    ad = FrozenLatticeAdapter(res.w_hat.float(), new_bias, None, None, lr_bits=lr_bits).to(device)
                blk_adapters[nm] = ad
                adapters[(b_idx, nm)] = ad
                orig_forwards[(b_idx, nm)] = mod.forward
                mod.forward = ad.forward
            else:
                mod.weight.data.copy_(res.w_hat.T)

        # 4. Tier-1a: Ultra-lightweight blockwise output matching (frozen discrete lattice!)
        if tier1a_steps > 0:
            opt_params = []
            for p in blk.parameters():
                p.requires_grad_(False)
            for nm in LNAMES:
                ad = blk_adapters[nm]
                ad.train()
                opt_params.extend([p for p in ad.parameters() if p.requires_grad])
            for ln in (blk.ln_1, blk.ln_2):
                for p in ln.parameters():
                    p.requires_grad_(True)
                    opt_params.append(p)
            opt = torch.optim.Adam(opt_params, lr=5e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tier1a_steps, eta_min=5e-4)
            for step in range(tier1a_steps):
                idx_b = step % len(cur_q)
                hq = cur_q[idx_b].to(device)
                yf = fp_out[idx_b].to(device)
                o = blk(hq)
                yq = o[0] if isinstance(o, tuple) else o
                loss = F.mse_loss(yq, yf)
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
            for nm in LNAMES:
                blk_adapters[nm].eval()

        # Bake weights back if not doing Tier-1b
        if tier1a_steps > 0 and tier1b_steps == 0:
            with torch.no_grad():
                for nm in LNAMES:
                    mod = named[nm]
                    ad = blk_adapters[nm]
                    mod.forward = orig_forwards[(b_idx, nm)]
                    mod.weight.data.copy_(ad.effective_weight(hard=True).T)
                    if mod.bias is not None and ad.bias is not None:
                        mod.bias.data.copy_(ad.bias.data)

        # Propagate quantized hidden states
        with torch.no_grad():
            q_next = []
            for h in cur_q:
                o = blk(h.to(device))
                q_next.append((o[0] if isinstance(o, tuple) else o).detach().cpu())
            cur_q = q_next
            cur_fp = fp_out

    # 5. Tier-1b: Micro End-to-End Logit-KL Calibration (100% FROZEN discrete lattice, same 64 calib chunks!)
    if tier1b_steps > 0:
        for p in model.parameters():
            p.requires_grad_(False)
        opt_params = []
        for ad in adapters.values():
            ad.train()
            opt_params.extend([p for p in ad.parameters() if p.requires_grad])
        for blk in model.transformer.h:
            for ln in (blk.ln_1, blk.ln_2):
                for p in ln.parameters():
                    p.requires_grad_(True)
                    opt_params.append(p)
        for p in model.transformer.ln_f.parameters():
            p.requires_grad_(True)
            opt_params.append(p)

        opt = torch.optim.Adam(opt_params, lr=3e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tier1b_steps, eta_min=2e-4)
        n_batches = len(fp_cal_logits)
        bs = 4
        for step in range(tier1b_steps):
            b_i = step % n_batches
            ids = cal_chunks[b_i * bs : (b_i + 1) * bs].to(device)
            ref_l = fp_cal_logits[b_i].to(device).float()
            q_l = model(ids).logits[:, :-1, :].float()
            # Forward KL(p_fp || p_q)
            p_ref = F.softmax(ref_l, dim=-1)
            loss = (p_ref * (F.log_softmax(ref_l, dim=-1) - F.log_softmax(q_l, dim=-1))).sum(dim=-1).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(opt_params, 1.0)
            opt.step()
            sched.step()

        # Bake hard-quantized weights back into model
        with torch.no_grad():
            for (b_idx, nm), ad in adapters.items():
                mod = dict(model.transformer.h[b_idx].named_modules())[nm]
                mod.forward = orig_forwards[(b_idx, nm)]
                mod.weight.data.copy_(ad.effective_weight(hard=True).T)
                if mod.bias is not None and ad.bias is not None:
                    mod.bias.data.copy_(ad.bias.data)

    ev = eval_perplexity(model, tst_chunks, device, batch_size=4)
    dt = time.perf_counter() - t0
    bpw = tot_b / tot_p
    print(f"{name:<48s} | BPW={bpw:.3f} | PPL={ev['ppl']:8.2f} | NLL={ev['nll']:.4f} | Time={dt:5.1f}s", flush=True)
    return {"name": name, "bpw": bpw, "ppl": ev["ppl"], "nll": ev["nll"], "time_s": dt}


def main():
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained("gpt2", dtype=torch.float32)
    base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_ids = get_wikitext2_tokens(tok, split="train", max_tokens=100_000)
    test_ids = get_wikitext2_tokens(tok, split="test")
    cal = make_chunks(train_ids, 512, 64)
    tst = make_chunks(test_ids, 512, 64)
    cbs = {"golay": Golay24Codebook(dev), "leech": Leech24Codebook(dev), "e8": E8Codebook(dev)}

    model.to(dev).eval()
    fp_ev = eval_perplexity(model, tst, dev, batch_size=4)
    print(f"FP32 Reference: WikiText-2 PPL = {fp_ev['ppl']:.3f} (NLL = {fp_ev['nll']:.4f})\n")

    # Precompute FP block-0 inputs & calibration teacher logits (for Tier-1b)
    fp_h0 = []
    fp_cal_logits = []
    with torch.no_grad():
        for s in range(0, 64, 4):
            ids = cal[s : s + 4].to(dev)
            pos = torch.arange(512, device=dev).unsqueeze(0)
            fp_h0.append((model.transformer.wte(ids) + model.transformer.wpe(pos)).cpu())
            fp_cal_logits.append(model(ids).logits[:, :-1, :].half().cpu())

    results = []
    # Tier-0 (Pure Zero-Backprop PTQ)
    results.append(run_experiment("T0: Leech(0.75) + BCD3 + Drift + Bias", base_state, model, cal, tst, fp_h0, fp_cal_logits, dev, cbs, "leech", 0, 4, 0, 0))
    results.append(run_experiment("T0: Golay(0.50) + LR32(INT4) + Drift + Bias", base_state, model, cal, tst, fp_h0, fp_cal_logits, dev, cbs, "golay", 32, 4, 0, 0))
    results.append(run_experiment("T0: Golay(0.50) Pure + BCD3 + Drift + Bias", base_state, model, cal, tst, fp_h0, fp_cal_logits, dev, cbs, "golay", 0, 4, 0, 0))

    # Tier-1a (Blockwise Output Matching — 80 steps/block, ~15s, frozen lattice!)
    results.append(run_experiment("T1a(blk): Leech(0.75) [scales+LN only]", base_state, model, cal, tst, fp_h0, fp_cal_logits, dev, cbs, "leech", 0, 4, 80, 0))
    results.append(run_experiment("T1a(blk): Golay(0.50) + LR32(INT4) [~0.74]", base_state, model, cal, tst, fp_h0, fp_cal_logits, dev, cbs, "golay", 32, 4, 80, 0))
    results.append(run_experiment("T1a(blk): Golay(0.50) [scales+LN only]", base_state, model, cal, tst, fp_h0, fp_cal_logits, dev, cbs, "golay", 0, 4, 80, 0))

    # Tier-1b (Blockwise + Micro End-to-End Logit-KL — 160 steps on 64 chunks, frozen lattice!)
    results.append(run_experiment("T1b(KL): Leech(0.75) [scales+LN only]", base_state, model, cal, tst, fp_h0, fp_cal_logits, dev, cbs, "leech", 0, 4, 40, 160))
    results.append(run_experiment("T1b(KL): Golay(0.50) + LR32(INT4) [~0.74]", base_state, model, cal, tst, fp_h0, fp_cal_logits, dev, cbs, "golay", 32, 4, 40, 160))
    results.append(run_experiment("T1b(KL): Golay(0.50) [scales+LN only]", base_state, model, cal, tst, fp_h0, fp_cal_logits, dev, cbs, "golay", 0, 4, 40, 160))
    results.append(run_experiment("T1b(KL): Golay(0.50) + LR16(INT2) [~0.56]", base_state, model, cal, tst, fp_h0, fp_cal_logits, dev, cbs, "golay", 16, 2, 40, 160))

    os.makedirs("D:/quantization/results", exist_ok=True)
    with open("D:/quantization/results/gpt2_t0_t1.json", "w") as f:
        json.dump({"fp32": fp_ev, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
