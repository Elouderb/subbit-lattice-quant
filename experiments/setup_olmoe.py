"""Step 1: Download allenai/OLMoE-1B-7B-0924, inspect module layout, and measure FP BF16 baseline."""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from subbit.eval_llm import get_wikitext2_tokens, make_chunks

MODEL_ID = "allenai/OLMoE-1B-7B-0924"
OUT_JSON = Path(__file__).resolve().parents[1] / "results" / "olmoe_fp_baseline.json"


@torch.no_grad()
def eval_streaming_olmoe(model, chunks: torch.Tensor, device: torch.device, batch_size: int = 4):
    """Stream OLMoE layer-by-layer through a single 8 GB GPU for exact FP BF16 evaluation."""
    model.eval()
    backbone = model.model
    layers = backbone.layers
    n_layers = len(layers)
    n_chunks, seq_len = chunks.shape

    # 1. Embed all chunks on GPU -> store hidden states on CPU in BF16
    backbone.embed_tokens.to(device)
    backbone.rotary_emb.to(device)
    hidden_cpu = []
    pos_ids = torch.arange(seq_len, device=device).unsqueeze(0)
    cos_sin_cache = None

    for s in range(0, n_chunks, batch_size):
        b = chunks[s : s + batch_size].to(device)
        h = backbone.embed_tokens(b)
        if cos_sin_cache is None:
            cos_sin_cache = backbone.rotary_emb(h, pos_ids.expand(b.shape[0], -1))
        hidden_cpu.append(h.cpu())

    backbone.embed_tokens.to("cpu")
    torch.cuda.empty_cache()

    # Build causal mask once (for SDPA/eager attention if needed)
    # In transformers 5.x, passing position_embeddings=(cos, sin) and attention_mask=None with sdpa uses is_causal=True!
    # Verify on layer 0 by passing standard position_ids & position_embeddings.
    router_counts = []

    for l_idx, layer in enumerate(layers):
        t0 = time.time()
        layer.to(device)

        # Hook router if present to record routing frequencies on test set
        # Check router module name dynamically
        gate_mod = getattr(layer.mlp, "gate", None)
        n_exp = getattr(model.config, "num_experts", 64)
        top_k = getattr(model.config, "num_experts_per_tok", 8)
        exp_hits = torch.zeros(n_exp, dtype=torch.long)

        def _gate_hook(_m, _inp, out):
            logits = out[0] if isinstance(out, tuple) else out
            # logits: [N_tok, n_exp] or [B, T, n_exp]
            flat = logits.detach().float().reshape(-1, logits.shape[-1])
            _, topk_idx = torch.topk(flat, k=top_k, dim=-1)
            bc = torch.bincount(topk_idx.reshape(-1).cpu(), minlength=n_exp)
            exp_hits.add_(bc)

        h_hook = gate_mod.register_forward_hook(_gate_hook) if gate_mod is not None else None

        new_hidden_cpu = []
        for h_c in hidden_cpu:
            h_g = h_c.to(device)
            bs = h_g.shape[0]
            p_ids = pos_ids.expand(bs, -1)
            pe = (cos_sin_cache[0][:bs], cos_sin_cache[1][:bs])
            out = layer(
                h_g,
                position_ids=p_ids,
                position_embeddings=pe,
                use_cache=False,
            )
            h_out = out[0] if isinstance(out, tuple) else out
            new_hidden_cpu.append(h_out.cpu())

        if h_hook is not None:
            h_hook.remove()
        layer.to("cpu")
        hidden_cpu = new_hidden_cpu
        torch.cuda.empty_cache()

        router_counts.append(exp_hits.tolist())
        if l_idx in (0, n_layers // 2, n_layers - 1):
            p = exp_hits.float() / max(exp_hits.sum().item(), 1)
            print(
                f"  Layer {l_idx:2d}/{n_layers} ({time.time()-t0:.1f}s) | "
                f"router share min={p.min()*100:.2f}% med={p.median()*100:.2f}% max={p.max()*100:.2f}%",
                flush=True,
            )

    # Final norm + lm_head
    backbone.norm.to(device)
    model.lm_head.to(device)
    total_nll = 0.0
    total_tok = 0
    for idx, s in enumerate(range(0, n_chunks, batch_size)):
        h_g = hidden_cpu[idx].to(device)
        b = chunks[s : s + batch_size].to(device)
        logits = model.lm_head(backbone.norm(h_g))[:, :-1, :].float()
        targets = b[:, 1:]
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum")
        total_nll += float(nll.item())
        total_tok += targets.numel()

    backbone.norm.to("cpu")
    model.lm_head.to("cpu")
    backbone.rotary_emb.to("cpu")
    torch.cuda.empty_cache()

    mean_nll = total_nll / max(total_tok, 1)
    return {
        "nll": mean_nll,
        "ppl": math.exp(min(mean_nll, 50.0)),
        "tokens": total_tok,
        "router_counts": router_counts,
    }


def main():
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    t_start = time.time()
    print(f"[1/4] Downloading / verifying snapshot: {MODEL_ID}", flush=True)
    snap_dir = snapshot_download(
        repo_id=MODEL_ID,
        ignore_patterns=["*.bin", "*.pt", "*.pth", "original/*"],
    )
    print(f"  Snapshot ready at: {snap_dir} ({time.time()-t_start:.1f}s)", flush=True)

    print("[2/4] Loading config, tokenizer, and BF16 model on CPU...", flush=True)
    t_load = time.time()
    cfg = AutoConfig.from_pretrained(snap_dir)
    tok = AutoTokenizer.from_pretrained(snap_dir)
    model = AutoModelForCausalLM.from_pretrained(
        snap_dir,
        dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    print(f"  Loaded in {time.time()-t_load:.1f}s", flush=True)
    print(f"  Model class: {type(model).__name__}", flush=True)
    print(
        f"  Config: layers={cfg.num_hidden_layers}, hidden={cfg.hidden_size}, "
        f"interm={cfg.intermediate_size}, heads={cfg.num_attention_heads}, "
        f"kv_heads={cfg.num_key_value_heads}, experts={cfg.num_experts}, "
        f"top_k={cfg.num_experts_per_tok}, vocab={cfg.vocab_size}",
        flush=True,
    )

    # Inspect layer 0 exact structure
    print("\n[3/4] Inspecting Layer 0 module & parameter structure...", flush=True)
    l0 = model.model.layers[0]
    print(l0, flush=True)
    print("\nLayer 0 named parameters (first 25):", flush=True)
    l0_params = list(l0.named_parameters())
    for nm, p in l0_params[:25]:
        print(f"  {nm:55s} shape={tuple(p.shape)} dtype={p.dtype}", flush=True)
    if len(l0_params) > 25:
        print(f"  ... ({len(l0_params)} total parameters in Layer 0)", flush=True)

    # Categorize ALL parameters in the model
    buckets = {
        "embed_tokens": 0,
        "lm_head": 0,
        "attn": 0,
        "router_gate": 0,
        "experts": 0,
        "norms": 0,
        "other": 0,
    }
    for nm, p in model.named_parameters():
        n = p.numel()
        if "embed_tokens" in nm:
            buckets["embed_tokens"] += n
        elif "lm_head" in nm:
            buckets["lm_head"] += n
        elif "self_attn" in nm:
            if "norm" in nm:
                buckets["norms"] += n
            else:
                buckets["attn"] += n
        elif ".mlp.gate." in nm or nm.endswith(".mlp.gate.weight"):
            buckets["router_gate"] += n
        elif ".mlp.experts" in nm:
            buckets["experts"] += n
        elif "norm" in nm:
            buckets["norms"] += n
        else:
            buckets["other"] += n

    total_p = sum(buckets.values())
    non_emb_p = total_p - buckets["embed_tokens"] - buckets["lm_head"]
    print("\nParameter Breakdown:", flush=True)
    for k, v in buckets.items():
        print(
            f"  {k:15s}: {v:13,d} ({100.0*v/total_p:6.2f}% total | "
            f"{100.0*v/max(non_emb_p,1):6.2f}% non-embed)",
            flush=True,
        )
    print(f"  {'TOTAL':15s}: {total_p:13,d} | non-embed linear+norm: {non_emb_p:13,d}", flush=True)

    # Check WikiText-2 test PPL
    print("\n[4/4] Evaluating Streaming FP BF16 WikiText-2 Test PPL (32x512 = 16,384 tok)...", flush=True)
    device = torch.device("cuda")
    test_ids = get_wikitext2_tokens(tok, split="test")
    test_chunks = make_chunks(test_ids, seq_len=512, n_chunks=32)
    t_eval = time.time()
    res = eval_streaming_olmoe(model, test_chunks, device=device, batch_size=4)
    print(
        f"\n  >>> FP BF16 OLMoE-1B-7B-0924 WikiText-2 Test PPL = {res['ppl']:.4f} "
        f"(NLL = {res['nll']:.4f}, {res['tokens']} tok, {time.time()-t_eval:.1f}s)",
        flush=True,
    )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "model_id": MODEL_ID,
        "snapshot_dir": snap_dir,
        "config": {
            "num_hidden_layers": cfg.num_hidden_layers,
            "hidden_size": cfg.hidden_size,
            "intermediate_size": cfg.intermediate_size,
            "num_attention_heads": cfg.num_attention_heads,
            "num_key_value_heads": cfg.num_key_value_heads,
            "num_experts": cfg.num_experts,
            "num_experts_per_tok": cfg.num_experts_per_tok,
            "vocab_size": cfg.vocab_size,
        },
        "param_buckets": buckets,
        "total_params": total_p,
        "non_embed_params": non_emb_p,
        "fp_bf16_wikitext2_32x512": {
            "ppl": res["ppl"],
            "nll": res["nll"],
            "tokens": res["tokens"],
        },
        "test_router_counts": res["router_counts"],
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"  Saved baseline summary to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
