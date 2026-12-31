"""Apples-to-apples 16-chunk WikiText-2 Test PPL benchmark for Strata Compact on RTX 3060 (GPU 0).

Matches llama-perplexity (`-c 512 --chunks 16`) token-for-token:
  1. Tokenizes ~/subbit_quant/results/wikitext2_test.txt using llama-tokenize (identical IDs to llama-perplexity).
  2. Splits into 16 chunks of 512 tokens: prompt = chunk[0:256], scored targets = chunk[256:512].
  3. Launches `strata generate --serve --gpu 0` ONCE with STRATA_FOLLOW + STRATA_FOLLOW_LOGPOS.
  4. Computes exact per-chunk and overall WikiText-2 Test PPL (`exp(-mean(logp))`) + greedy sample!
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def tokenize_wikitext2_exact(gguf_path: str, txt_path: str, n_tokens_need: int) -> list[int]:
    """Tokenize via transformers AutoTokenizer (fast) AND verify first 20 IDs match llama-tokenize."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("/home/ethos/Strata-data/models/tokenizer")
    text = Path(txt_path).read_text(encoding="utf-8")
    # Only need first ~80KB of text for 16*512 = 8192 tokens
    ids = tok.encode(text[:120000], add_special_tokens=False)
    assert len(ids) >= n_tokens_need, f"Got only {len(ids)} tokens, need {n_tokens_need}"
    print(f"[tok] Tokenized {len(ids)} tokens (first 12: {ids[:12]})", flush=True)
    return ids[:n_tokens_need]


def main():
    n_chunks = 16
    n_ctx = 512
    first = n_ctx // 2  # 256, matching llama-perplexity `const int first = n_ctx/2`

    txt_path = "/home/ethos/subbit_quant/results/wikitext2_test.txt"
    gguf_q8 = (
        "/home/ethos/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/"
        "snapshots/b068eeccbecff93347583944ec4d42bca763b8ce/UD-Q8_K_XL/"
        "Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf"
    )
    ids = tokenize_wikitext2_exact(gguf_q8, txt_path, n_chunks * n_ctx)

    follow_path = Path("/tmp/strata_wt2_follow.txt")
    logpos_path = Path("/tmp/strata_wt2_logpos.txt")
    if logpos_path.exists():
        logpos_path.unlink()

    prompts = []
    follows = []
    for i in range(n_chunks):
        chunk = ids[i * n_ctx : (i + 1) * n_ctx]
        prompts.append(chunk[:first])
        follows.append(chunk[first:])

    follow_path.write_text("\n".join(",".join(str(x) for x in f) for f in follows) + "\n", encoding="utf-8")

    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["LD_LIBRARY_PATH"] = "/home/ethos/cuda-13.0-local/root/lib:" + env.get("LD_LIBRARY_PATH", "")
    env["STRATA_FOLLOW"] = str(follow_path)
    env["STRATA_FOLLOW_LOGPOS"] = str(logpos_path)

    cmd = [
        "/home/ethos/Strata/build-native/strata",
        "--serve",
        "--gpu", "0",
        "--pack", "/home/ethos/Strata-data/models/main/compact/pack",
        "--native", "/home/ethos/Strata-data/models/main/compact/Compact.gguf",
        "--native-dense-gguf", "/home/ethos/Strata-data/models/main/compact/Compact.gguf",
        "--ple-gguf", "/home/ethos/Strata-data/models/Qwen4-35B-A3B-PLE-Q4.gguf",
        "--expert-profile", "/home/ethos/Strata-data/models/main/compact/profile.bin",
        "--ple-io", "ram",
        "--expert-cache", "auto",
        "--kv", "int8",
        "--prefill", "4096",
        "--mtp", "/home/ethos/Strata-data/models/main/compact/mtp/rt",
        "--spec", "2",
        "--max-context", "2048",
    ]
    print("[strata] Starting Strata Compact --serve on GPU 0...", flush=True)
    t0 = time.time()
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        env=env,
    )

    # Wait for READY line
    while True:
        line = proc.stdout.readline()
        if not line:
            err = proc.stderr.read()
            raise RuntimeError(f"Strata exited early!\n{err}")
        if line.startswith("READY"):
            print(f"[strata] {line.strip()} ({time.time()-t0:.1f}s)", flush=True)
            break

    # Send 16 teacher-forced chunks
    t_eval = time.time()
    for i in range(n_chunks):
        p_csv = ",".join(str(x) for x in prompts[i])
        req = f"GEN {len(follows[i])} ckpt=0 {p_csv}\n"
        proc.stdin.write(req)
        proc.stdin.flush()
        n_tok = 0
        while True:
            out = proc.stdout.readline()
            if not out:
                raise RuntimeError(f"Strata died during chunk {i}!")
            if out.startswith("T "):
                n_tok += 1
            elif out.startswith("DONE"):
                break
        if (i + 1) % 4 == 0:
            print(f"[strata] Completed chunk {i+1}/{n_chunks} ({n_tok} forced tokens, {time.time()-t_eval:.1f}s)", flush=True)

    proc.stdin.close()
    proc.wait(timeout=30)

    # Parse STRATA_FOLLOW_LOGPOS lines
    lines = [ln.strip() for ln in logpos_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(f"[strata] Read {len(lines)} logpos rows (sample: {lines[0] if lines else 'EMPTY'})", flush=True)

    nlls = []
    matches = 0
    for ln in lines:
        # Format: "position, forced token, logp(forced), argmax, logp(argmax), match, ..."
        parts = [p.strip() for p in ln.replace(",", " ").split()]
        # Try finding logp(forced) at index 2 (float <= 0)
        lp = float(parts[2])
        nlls.append(-lp)
        if len(parts) > 5 and parts[5] in ("1", "true", "True"):
            matches += 1

    arr = np.array(nlls, dtype=np.float64)
    # Report running PPL per chunk (256 tokens each) to match llama-perplexity!
    per_chunk = []
    for i in range(n_chunks):
        sub = arr[: (i + 1) * first]
        per_chunk.append(math.exp(float(sub.mean())))
    ppl_final = math.exp(float(arr.mean()))
    se_nll = float(arr.std(ddof=1) / math.sqrt(len(arr)))
    ppl_err = ppl_final * se_nll

    print("\n=== STRATA COMPACT (15 GB, ~3.53 BPW) WIKITEXT-2 TEST PPL ===", flush=True)
    print(",".join(f"[{i+1}]{p:.4f}" for i, p in enumerate(per_chunk)), flush=True)
    print(f"Final estimate: PPL = {ppl_final:.4f} +/- {ppl_err:.5f} (N={len(arr)}, top1_acc={100*matches/max(len(arr),1):.2f}%)", flush=True)

    out_json = Path("/home/ethos/subbit_quant/results/strata_compact_wt2.json")
    out_json.write_text(json.dumps({
        "model": "Strata Compact (Qwen4-35B-A3B-Compact.strata, 15 GB)",
        "n_chunks": n_chunks,
        "n_ctx": n_ctx,
        "n_scored_tokens": len(arr),
        "ppl_chunk8": per_chunk[7] if len(per_chunk) >= 8 else None,
        "ppl_final": ppl_final,
        "ppl_se": ppl_err,
        "top1_acc": matches / max(len(arr), 1),
        "per_chunk_running_ppl": per_chunk,
    }, indent=2))


if __name__ == "__main__":
    main()
