"""Evaluation & Calibration Harness for Sub-Bit LLM PTQ (WikiText-2 PPL, Logit KL, Layerwise Hessians).

Supports GPT-2 (Conv1D) and modern Llama / Qwen / Phi (nn.Linear) models cleanly on an 8 GB GPU.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def get_wikitext2_tokens(tokenizer, split: str = "test", max_tokens: Optional[int] = None) -> torch.Tensor:
    """Load WikiText-2 raw text and return a 1D LongTensor of token IDs."""
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    text = "\n\n".join(x for x in ds["text"] if len(x) > 0)
    ids = tokenizer(text, return_tensors="pt").input_ids[0]
    if max_tokens is not None and ids.numel() > max_tokens:
        ids = ids[:max_tokens]
    return ids


def make_chunks(token_ids: torch.Tensor, seq_len: int, n_chunks: Optional[int] = None) -> torch.Tensor:
    """Slice 1D token_ids into [N, seq_len] non-overlapping chunks."""
    n = token_ids.numel() // seq_len
    if n_chunks is not None:
        n = min(n, n_chunks)
    return token_ids[: n * seq_len].view(n, seq_len)


@torch.no_grad()
def eval_perplexity(
    model: nn.Module,
    chunks: torch.Tensor,
    device: torch.device,
    batch_size: int = 4,
    ref_logits: Optional[List[torch.Tensor]] = None,
) -> Dict[str, float]:
    """Evaluate exact causal LM perplexity (and optional mean KL divergence vs FP reference)."""
    model.eval()
    total_nll = 0.0
    total_tok = 0
    total_kl = 0.0
    kl_tok = 0
    captured_logits: Optional[List[torch.Tensor]] = [] if ref_logits is None else None

    for b_idx, s in enumerate(range(0, chunks.shape[0], batch_size)):
        batch = chunks[s : s + batch_size].to(device)
        out = model(batch)
        logits = out.logits[:, :-1, :].float()  # [B, T-1, V]
        targets = batch[:, 1:]
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum")
        total_nll += float(nll.item())
        total_tok += targets.numel()

        if ref_logits is not None:
            ref_l = ref_logits[b_idx].to(device).float()
            p_ref = F.softmax(ref_l, dim=-1)
            log_p_ref = F.log_softmax(ref_l, dim=-1)
            log_p_q = F.log_softmax(logits, dim=-1)
            kl = (p_ref * (log_p_ref - log_p_q)).sum(dim=-1).sum()
            total_kl += float(kl.item())
            kl_tok += targets.numel()

    mean_nll = total_nll / max(total_tok, 1)
    res = {"nll": mean_nll, "ppl": math.exp(min(mean_nll, 50.0))}
    if ref_logits is not None:
        res["kl"] = total_kl / max(kl_tok, 1)
    return res


@torch.no_grad()
def collect_hessians_for_block(
    block: nn.Module,
    layer_names: List[str],
    inputs_list: List[Tuple[tuple, dict]],
    device: torch.device,
) -> Tuple[Dict[str, torch.Tensor], List[torch.Tensor]]:
    """Run calibration batches through a single transformer block and collect exact H = (1/N) X^T X."""
    hessians: Dict[str, torch.Tensor] = {}
    counts: Dict[str, int] = {}
    handles = []

    named_mods = dict(block.named_modules())

    def make_hook(name: str):
        def hook(_mod, inp, _out):
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])  # [N, in_features]
            if name not in hessians:
                d = x.shape[-1]
                hessians[name] = torch.zeros((d, d), device=device, dtype=torch.float32)
                counts[name] = 0
            hessians[name].addmm_(x.T, x)
            counts[name] += x.shape[0]
        return hook

    for name in layer_names:
        handles.append(named_mods[name].register_forward_hook(make_hook(name)))

    outs = []
    for args, kwargs in inputs_list:
        args_d = tuple(a.to(device) if torch.is_tensor(a) else a for a in args)
        kw_d = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in kwargs.items()}
        out = block(*args_d, **kw_d)
        h_out = out[0] if isinstance(out, tuple) else out
        outs.append(h_out.detach().cpu())

    for h in handles:
        h.remove()

    for name in list(hessians.keys()):
        hessians[name] /= max(counts[name], 1)

    return hessians, outs
