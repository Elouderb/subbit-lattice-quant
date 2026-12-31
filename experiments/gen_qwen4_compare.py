"""Multi-prompt deterministic greedy generation benchmark for Qwen4-35B-A3B.

Runs the exact same 5 diverse prompts (identical Qwen4 token IDs, temperature=0,
repeat_penalty=1.0, max_new_tokens=128) across:
  - llama-server with unmodified UD-Q8_K_XL (8-bit reference)
  - llama-server with SUBBIT_OVERRIDE_SOCK (our 1.18 / 0.93 / 0.75 BPW checkpoints)
  - Strata Compact (--serve --gpu 0, 15 GB ~3.53 BPW)

Strictly pins GPU 0 (RTX 3060) — NEVER touches GPU 1 (RTX 2070, broken fan).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

TOKENIZER_DIR = "/home/ethos/Strata-data/models/tokenizer"
DEFAULT_GGUF_Q8 = (
    "/home/ethos/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/"
    "snapshots/b068eeccbecff93347583944ec4d42bca763b8ce/UD-Q8_K_XL/"
    "Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf"
)
STOP_STRINGS = ["<|im_end|>", "<|endoftext|>"]
STOP_IDS = {248044, 248046}


def build_prompts(tok) -> list[dict]:
    def chat_no_think(user_msg: str) -> str:
        return tok.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    raw_specs = [
        (
            "relativity_raw",
            "raw_science",
            "The theory of general relativity describes gravity as",
        ),
        (
            "apollo_raw",
            "raw_history",
            "In July 1969, the Apollo 11 mission successfully landed humans on the Moon. The three astronauts aboard were",
        ),
        (
            "python_code_raw",
            "raw_code",
            'def binary_search(arr, target):\n    """Return the index of target in sorted list arr, or -1 if not found."""\n',
        ),
        (
            "math_chat",
            "chat_math",
            chat_no_think(
                "A train travels at 60 miles per hour for 2.5 hours, then slows to 40 miles per hour for 1.5 hours. "
                "What is the total distance traveled? Show the calculation briefly."
            ),
        ),
        (
            "hashtable_chat",
            "chat_explain",
            chat_no_think("Explain how a hash table works in 3 concise sentences."),
        ),
    ]
    out = []
    for pid, category, text in raw_specs:
        ids = tok.encode(text, add_special_tokens=False)
        out.append({"id": pid, "category": category, "text": text, "token_ids": ids})
    return out


def _http_json(url: str, payload: dict | None = None, timeout: float = 300.0) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_llama_server(
    label: str,
    prompts: list[dict],
    tok,
    *,
    gguf_shard1: str,
    packed_pt: str | None,
    delta_pt: str | None = None,
    n_predict: int,
    port: int,
    moe_cache_mib: int,
) -> dict:
    sock_path = None
    stop_event = None
    bridge_thread = None

    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = "0"

    if packed_pt is not None:
        from eval_qwen4_subbit import serve_overrides_loop

        sock_path = f"/tmp/subbit_gen_{os.getpid()}_{port}.sock"
        stop_event = threading.Event()
        bridge_thread = threading.Thread(
            target=serve_overrides_loop,
            args=(sock_path, packed_pt, stop_event, True, None, 0.0, 0.0, 1.0, 1.0, delta_pt),
            daemon=True,
        )
        bridge_thread.start()
        for _ in range(50):
            if os.path.exists(sock_path):
                break
            time.sleep(0.1)

        env["LD_LIBRARY_PATH"] = (
            "/home/ethos/subbit_quant/lib:/home/ethos/llama.cpp-qwen4/build-avx2/bin:"
            + env.get("LD_LIBRARY_PATH", "")
        )
        env["SUBBIT_OVERRIDE_SOCK"] = sock_path
        load_flags = ["-lm", "dio", "--lazy-mode", "auto"]
    else:
        env["LD_LIBRARY_PATH"] = (
            "/home/ethos/llama.cpp-qwen4/build-avx2/bin:"
            + env.get("LD_LIBRARY_PATH", "")
        )
        load_flags = ["-lm", "auto"]

    cmd = [
        "/home/ethos/llama.cpp-qwen4/build-avx2/bin/llama-server",
        "-m", gguf_shard1,
        "--host", "127.0.0.1",
        "--port", str(port),
        "-c", "1024",
        "-cmoe",
        "--moe-cache-mib", str(moe_cache_mib),
        "-fa", "on",
        "-t", "8",
        *load_flags,
    ]
    print(f"[{label}] Starting llama-server on port {port}...", flush=True)
    t_start = time.time()
    log_path = Path(f"/tmp/llama_server_{label.replace(' ', '_')}_{port}.log")
    log_f = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)

    try:
        # Wait up to 25 minutes for model load + override streaming
        health_url = f"http://127.0.0.1:{port}/health"
        ready = False
        while time.time() - t_start < 1500:
            if proc.poll() is not None:
                log_f.flush()
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
                raise RuntimeError(f"llama-server exited early (rc={proc.returncode}):\n{tail}")
            try:
                h = _http_json(health_url, timeout=5.0)
                if h.get("status") == "ok":
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(2.0)

        if not ready:
            raise TimeoutError(f"llama-server did not become ready within 25 min (log: {log_path})")

        load_sec = time.time() - t_start
        print(f"[{label}] READY in {load_sec:.1f}s! Running {len(prompts)} greedy prompts...", flush=True)

        results = []
        comp_url = f"http://127.0.0.1:{port}/completion"
        for p in prompts:
            tp0 = time.time()
            resp = _http_json(
                comp_url,
                {
                    "prompt": p["token_ids"],
                    "n_predict": n_predict,
                    "temperature": 0.0,
                    "top_k": 1,
                    "top_p": 1.0,
                    "repeat_penalty": 1.0,
                    "cache_prompt": False,
                    "stop": STOP_STRINGS,
                },
                timeout=300.0,
            )
            dt = time.time() - tp0
            content = resp.get("content", "")
            n_tok = resp.get("tokens_predicted", None)
            tok_s = (n_tok / dt) if (n_tok and dt > 0) else None
            print(f"\n[{label}] --- {p['id']} ({n_tok} tok, {dt:.1f}s, {tok_s:.1f} tok/s) ---", flush=True)
            print(content, flush=True)
            results.append({
                "id": p["id"],
                "category": p["category"],
                "prompt": p["text"],
                "completion": content,
                "tokens_predicted": n_tok,
                "elapsed_sec": round(dt, 2),
                "tok_per_sec": round(tok_s, 2) if tok_s is not None else None,
                "stop_type": resp.get("stop_type"),
            })

        return {
            "label": label,
            "backend": "llama-server",
            "packed_pt": packed_pt,
            "load_sec": round(load_sec, 1),
            "n_predict": n_predict,
            "outputs": results,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
        log_f.close()
        if stop_event is not None:
            stop_event.set()
        if bridge_thread is not None:
            bridge_thread.join(timeout=10)


def run_strata_serve(label: str, prompts: list[dict], tok, *, n_predict: int) -> dict:
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["LD_LIBRARY_PATH"] = "/home/ethos/cuda-13.0-local/root/lib:" + env.get("LD_LIBRARY_PATH", "")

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
    print(f"[{label}] Starting Strata Compact --serve on GPU 0...", flush=True)
    t_start = time.time()
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        env=env,
    )
    try:
        while True:
            line = proc.stdout.readline()
            if not line:
                err = proc.stderr.read()
                raise RuntimeError(f"Strata exited early:\n{err}")
            if line.startswith("READY"):
                load_sec = time.time() - t_start
                print(f"[{label}] {line.strip()} ({load_sec:.1f}s)", flush=True)
                break

        results = []
        for p in prompts:
            tp0 = time.time()
            p_csv = ",".join(str(x) for x in p["token_ids"])
            proc.stdin.write(f"GEN {n_predict} ckpt=0 {p_csv}\n")
            proc.stdin.flush()
            gen_ids: list[int] = []
            while True:
                out = proc.stdout.readline()
                if not out:
                    raise RuntimeError(f"Strata died during prompt {p['id']}!")
                if out.startswith("T "):
                    tok_id = int(out.split()[1])
                    if tok_id in STOP_IDS:
                        continue
                    gen_ids.append(tok_id)
                elif out.startswith("DONE"):
                    break
                elif out.startswith("ERR"):
                    raise RuntimeError(f"Strata returned error: {out.strip()}")
            dt = time.time() - tp0
            text = tok.decode(gen_ids, skip_special_tokens=False)
            for s in STOP_STRINGS:
                if s in text:
                    text = text.split(s)[0]
            tok_s = (len(gen_ids) / dt) if dt > 0 else None
            print(f"\n[{label}] --- {p['id']} ({len(gen_ids)} tok, {dt:.1f}s, {tok_s:.1f} tok/s) ---", flush=True)
            print(text, flush=True)
            results.append({
                "id": p["id"],
                "category": p["category"],
                "prompt": p["text"],
                "completion": text,
                "tokens_predicted": len(gen_ids),
                "elapsed_sec": round(dt, 2),
                "tok_per_sec": round(tok_s, 2) if tok_s is not None else None,
                "stop_type": "eos_or_limit",
            })

        return {
            "label": label,
            "backend": "strata-serve",
            "packed_pt": None,
            "load_sec": round(load_sec, 1),
            "n_predict": n_predict,
            "outputs": results,
        }
    finally:
        try:
            proc.stdin.close()
        except Exception:
            pass
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", type=str, required=True)
    parser.add_argument("--n-predict", type=int, default=128)
    parser.add_argument("--port", type=int, default=18089)
    parser.add_argument("--moe-cache-mib", type=int, default=5500)
    parser.add_argument("--gguf-shard1", type=str, default=DEFAULT_GGUF_Q8)
    parser.add_argument("--delta-pt", type=str, default=None, help="Optional zero-bit recovery delta for *_rec entries")
    parser.add_argument(
        "--models",
        type=str,
        default="strata,q8,golay118,leech093,v4_075",
        help="Comma-separated subset of: strata,q8,golay118,leech093,v4_075,golay118_rec,leech093_rec",
    )
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TOKENIZER_DIR)
    prompts = build_prompts(tok)

    out_path = Path(args.out_json)
    if out_path.exists():
        all_data = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        all_data = {"n_predict": args.n_predict, "prompts": [{"id": p["id"], "category": p["category"], "text": p["text"], "n_prompt_tokens": len(p["token_ids"])} for p in prompts], "models": {}}

    model_specs = {
        "strata": ("Strata Compact (~3.53 BPW, 8.62 PPL)", "strata", None, None),
        "q8": ("UD-Q8_K_XL (~8.94 BPW, 8.07 PPL)", "llama", None, None),
        "golay118": (
            "Ours 1.18 BPW All-Golay2+VP (18.72 PPL)",
            "llama",
            "/home/ethos/subbit_quant/results/qwen4_fullh_120_golay2_vp.pt",
            None,
        ),
        "golay118_rec": (
            "Ours 1.18 BPW All-Golay2+KL24 (11.80 PPL)",
            "llama",
            "/home/ethos/subbit_quant/results/qwen4_fullh_120_golay2_vp.pt",
            args.delta_pt or "/home/ethos/subbit_quant/results/qwen4_118_e2e_kl_delta.pt",
        ),
        "golay118_sdpv": (
            "Ours 1.18 BPW All-Golay2+SDPV+DivKL (11.21 PPL)",
            "llama",
            "/home/ethos/subbit_quant/results/qwen4_fullh_120_golay2_vp.pt",
            args.delta_pt or "/home/ethos/subbit_quant/results/qwen4_118_sdpv_kl_delta.pt",
        ),
        "golay121_lora": (
            "Ours 1.21 BPW All-Golay2+CoreLoRA+KL (9.94 ch8)",
            "llama",
            "/home/ethos/subbit_quant/results/qwen4_fullh_120_golay2_vp.pt",
            args.delta_pt or "/home/ethos/subbit_quant/results/qwen4_121_core_lora_kl_delta.pt",
        ),
        "golay127_hot48": (
            "Ours 1.27 BPW Hot48-Golay3+SDPV+DivKL",
            "llama",
            "/home/ethos/subbit_quant/results/qwen4_fullh_120_golay2_vp.pt",
            args.delta_pt or "/home/ethos/subbit_quant/results/qwen4_127_hot48_golay3_kl_delta.pt",
        ),
        "leech093": (
            "Ours 0.93 BPW All-Leech+VP (28.70 PPL)",
            "llama",
            "/home/ethos/subbit_quant/results/qwen4_fullh_094_leech_vp.pt",
            None,
        ),
        "leech093_sdpv": (
            "Ours 0.93 BPW All-Leech+SDPV+DivKL (Sub-1-Bit)",
            "llama",
            "/home/ethos/subbit_quant/results/qwen4_fullh_094_leech_vp.pt",
            args.delta_pt or "/home/ethos/subbit_quant/results/qwen4_093_sdpv_kl_delta.pt",
        ),
        "leech093_rec": (
            "Ours 0.93 BPW All-Leech+SwiGLU-Rec (+0.000 BPW)",
            "llama",
            "/home/ethos/subbit_quant/results/qwen4_fullh_094_leech_vp.pt",
            args.delta_pt or "/home/ethos/subbit_quant/results/qwen4_093_swiglu_delta.pt",
        ),
        "v4_075": (
            "Ours 0.75 BPW v4+ScalarVP (41.73 PPL)",
            "llama",
            "/home/ethos/subbit_quant/results/qwen4_v4_075_vp_baked.pt",
            None,
        ),
    }

    keys = [k.strip() for k in args.models.split(",") if k.strip()]
    for k in keys:
        if k not in model_specs:
            raise ValueError(f"Unknown model key {k}; choose from {list(model_specs)}")
        label, backend, pt_path, dp_path = model_specs[k]
        print(f"\n================ RUNNING: {k} ({label}) ================", flush=True)
        if backend == "strata":
            res = run_strata_serve(label, prompts, tok, n_predict=args.n_predict)
        else:
            res = run_llama_server(
                label,
                prompts,
                tok,
                gguf_shard1=args.gguf_shard1,
                packed_pt=pt_path,
                delta_pt=dp_path,
                n_predict=args.n_predict,
                port=args.port,
                moe_cache_mib=args.moe_cache_mib,
            )
        all_data["models"][k] = res
        out_path.write_text(json.dumps(all_data, indent=2), encoding="utf-8")
        print(f"[saved] Updated {out_path} with '{k}'", flush=True)


if __name__ == "__main__":
    main()
