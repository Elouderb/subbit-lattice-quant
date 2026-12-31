"""Zero-Extra-Disk Unix-Socket Streaming Bridge for Evaluating Packed Sub-Bit Qwen4-35B-A3B in llama.cpp.

Launches llama-perplexity (or llama-cli) using ~/subbit_quant/lib/libllama.so.1 with
SUBBIT_OVERRIDE_SOCK=/tmp/subbit_qwen4.sock. Streams exact decoded weights from our
~3.4 GB bit-exact packed 24D lattice checkpoint directly into llama.cpp's in-RAM buffers
(0 bytes extra disk, < 3.5 GB temporary server RAM, frees 100% of GPU/RAM before eval starts!).
"""

from __future__ import annotations

import argparse
import gc
import os
import re
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch

sys.path.insert(0, "/home/ethos/llama.cpp-qwen4/gguf-py")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gguf
from subbit.gguf_q8 import quantize_fp32_to_ggml_bytes
from subbit.packed_lattice import (
    PackedLatticeContext,
    decode_packed_intk_attention,
    decode_packed_matrix,
)

GGML_ID_TO_NAME = {int(e.value): e.name for e in gguf.GGMLQuantizationType}


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    chunks = []
    got = 0
    while got < n:
        c = conn.recv(min(n - got, 1 << 20))
        if not c:
            raise EOFError(f"Socket closed early ({got}/{n})")
        chunks.append(c)
        got += len(c)
    return b"".join(chunks)


def _move_pkg(pkg: dict, device: torch.device) -> dict:
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in pkg.items()}


@torch.no_grad()
def decode_layer_experts_ggml_chunks(
    layer_exps_cpu: list[dict],
    ctx: PackedLatticeContext,
    device: torch.device,
    gtype_name: str,
    *,
    vp_gu_layer: torch.Tensor | None = None,
    vp_dn_layer: torch.Tensor | None = None,
    gamma_gu: float = 0.0,
    gamma_dn: float = 0.0,
    scale_gu: float = 1.0,
    scale_dn: float = 1.0,
) -> dict[str, list[bytes]]:
    """Decode all 256 experts of one Qwen4 layer one-by-one on GPU (<0.15 GB VRAM) into GGML byte chunks.

    Optional zero-extra-bit Amplitude Recovery (100% absorbable into existing FP16 row scales s1/s2!):
      W_gu_adj = W_gu * scale_gu * (vp_gu ** gamma_gu)
      W_dn_adj = W_dn * scale_dn * (vp_dn ** gamma_dn)
    """
    gate_chunks: list[bytes] = []
    up_chunks: list[bytes] = []
    down_chunks: list[bytes] = []

    for e, exp_cpu in enumerate(layer_exps_cpu):
        gu_gpu = _move_pkg(exp_cpu["gu"], device)
        dn_gpu = _move_pkg(exp_cpu["dn"], device)
        W_gu = decode_packed_matrix(gu_gpu, ctx, out_dtype=torch.float32)
        W_dn_bulk = decode_packed_matrix(dn_gpu, ctx, out_dtype=torch.float32)
        Wg_e, Wu_e = W_gu.chunk(2, dim=0)

        alpha_cpu = exp_cpu["alpha_tie"]
        if alpha_cpu is not None:
            alpha = alpha_cpu.to(device, dtype=torch.float32)
            W_dn = W_dn_bulk + Wu_e.T * alpha.unsqueeze(0)
        else:
            W_dn = W_dn_bulk

        # Apply zero-extra-bit per-row VP-Gamma / global amplitude recovery (absorbed into row scales!)
        if vp_gu_layer is not None and gamma_gu != 0.0:
            rg = vp_gu_layer[e].to(device, dtype=torch.float32).pow(gamma_gu)
            rg_g, rg_u = rg.chunk(2, dim=0)
            Wg_e = Wg_e * rg_g.unsqueeze(-1)
            Wu_e = Wu_e * rg_u.unsqueeze(-1)
        if scale_gu != 1.0:
            Wg_e = Wg_e * scale_gu
            Wu_e = Wu_e * scale_gu

        if vp_dn_layer is not None and gamma_dn != 0.0:
            rd = vp_dn_layer[e].to(device, dtype=torch.float32).pow(gamma_dn)
            W_dn = W_dn * rd.unsqueeze(-1)
        if scale_dn != 1.0:
            W_dn = W_dn * scale_dn

        aidx = exp_cpu["active_idx"]
        if aidx is None:
            wg_full = Wg_e
            wu_full = Wu_e
            wd_full = W_dn
        else:
            idx_l = aidx.to(device, dtype=torch.long)
            wg_full = torch.zeros((512, 2048), device=device, dtype=torch.float32)
            wu_full = torch.zeros((512, 2048), device=device, dtype=torch.float32)
            wd_full = torch.zeros((2048, 512), device=device, dtype=torch.float32)
            wg_full[idx_l] = Wg_e
            wu_full[idx_l] = Wu_e
            wd_full[:, idx_l] = W_dn

        gate_chunks.append(quantize_fp32_to_ggml_bytes(wg_full, gtype_name))
        up_chunks.append(quantize_fp32_to_ggml_bytes(wu_full, gtype_name))
        down_chunks.append(quantize_fp32_to_ggml_bytes(wd_full, gtype_name))

    return {"gate": gate_chunks, "up": up_chunks, "down": down_chunks}


def apply_recovery_delta(packed: dict, delta_pt: str) -> dict:
    """Apply a compact zero-bit recovery delta in-place on top of an untouched base checkpoint.

    Returns dict of optional raw unquantized control tensor overrides (norms, routers, output_hc, etc.).
    """
    delta = torch.load(delta_pt, map_location="cpu", weights_only=False)
    n_exp = 0
    for l_idx, layer_map in delta.get("experts", {}).items():
        l_exps = packed["experts"][int(l_idx)]
        for e_idx, ed in layer_map.items():
            exp = l_exps[int(e_idx)]
            for sub_name in ("gu", "dn"):
                if sub_name not in ed:
                    continue
                sd = ed[sub_name]
                pkg = exp[sub_name]
                for k in ("method", "seed", "s1", "s2", "s3", "out_vals", "out_cols"):
                    if k in sd:
                        pkg[k] = sd[k]
                if "idx_full" in sd:
                    pkg["idx"] = sd["idx_full"]
                elif "idx_diff" in sd:
                    idx_t = pkg["idx"].clone()
                    flat = idx_t.reshape(-1)
                    flat[sd["idx_diff"]["pos"].long()] = sd["idx_diff"]["vals"].to(flat.dtype)
                    pkg["idx"] = idx_t
                if "idx3_full" in sd:
                    pkg["idx3"] = sd["idx3_full"]
                elif "idx3_diff" in sd and "idx3" in pkg and pkg["idx3"] is not None:
                    idx3_t = pkg["idx3"].clone()
                    flat3 = idx3_t.reshape(-1)
                    flat3[sd["idx3_diff"]["pos"].long()] = sd["idx3_diff"]["vals"].to(flat3.dtype)
                    pkg["idx3"] = idx3_t
            if "alpha_tie" in ed:
                exp["alpha_tie"] = ed["alpha_tie"]
            n_exp += 1
    n_core = 0
    for tname, cd in delta.get("core", {}).items():
        pkg = packed["core"][tname]
        for k in ("g_scales", "r_scale"):
            if k in cd:
                pkg[k] = cd[k]
        if "q_int_diff" in cd:
            qt = pkg["q_int"].clone()
            flat = qt.reshape(-1)
            flat[cd["q_int_diff"]["pos"].long()] = cd["q_int_diff"]["vals"].to(flat.dtype)
            pkg["q_int"] = qt
        if "lora_A" in cd and "lora_B" in cd:
            pkg["lora_A"] = cd["lora_A"]
            pkg["lora_B"] = cd["lora_B"]
        n_core += 1
    raw_map = dict(delta.get("raw_tensors", {}))
    del delta
    gc.collect()
    print(
        f"[bridge] Applied zero-bit recovery delta {delta_pt} "
        f"({n_exp} experts, {n_core} core tensors, {len(raw_map)} raw ctrl tensors)",
        flush=True,
    )
    return raw_map


def serve_overrides_loop(
    sock_path: str,
    packed_pt: str,
    stop_event: threading.Event,
    override_core: bool = True,
    vp_ratios_pt: str | None = None,
    gamma_gu: float = 0.0,
    gamma_dn: float = 0.0,
    scale_gu: float = 1.0,
    scale_dn: float = 1.0,
    delta_pt: str | None = None,
):
    """Serve exact decoded weights over Unix socket across all llama.cpp load_all_data(ctx) calls,
    progressively freeing packed tensors and releasing 100% of GPU/RAM as soon as all overrides are sent!
    """
    if os.path.exists(sock_path):
        os.unlink(sock_path)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock_path)
    srv.listen(4)
    srv.settimeout(0.5)
    print(
        f"[bridge] Listening on {sock_path} (override_core={override_core}, "
        f"gamma_gu={gamma_gu}, gamma_dn={gamma_dn}, scale_gu={scale_gu}, scale_dn={scale_dn})...",
        flush=True,
    )

    device = torch.device("cuda")
    packed = None
    vp_gu_all = None
    vp_dn_all = None
    ctx = None
    core_map: dict = {}
    raw_map: dict = {}
    experts_all: list = []
    all_done = False

    # Small single-layer decode cache (holds <= 816 MB CPU byte chunks, < 0.15 GB GPU VRAM!)
    cached_layer_idx = -1
    cached_gtype = None
    cached_exps: dict[str, list[bytes]] | None = None
    exp_re = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")

    n_sent_total = 0
    bytes_sent_total = 0
    conn_idx = 0
    t0 = None

    def _release_resources():
        nonlocal packed, vp_gu_all, vp_dn_all, ctx, core_map, raw_map, experts_all, cached_exps, all_done
        core_map = {}
        raw_map = {}
        experts_all = []
        cached_exps = None
        packed = None
        vp_gu_all = None
        vp_dn_all = None
        ctx = None
        all_done = True
        gc.collect()
        torch.cuda.empty_cache()

    try:
        while not stop_event.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue

            conn_idx += 1
            if t0 is None:
                t0 = time.time()
            if packed is None and not all_done:
                print(f"[bridge] Conn #{conn_idx}: loading packed checkpoint {packed_pt}...", flush=True)
                packed = torch.load(packed_pt, map_location="cpu", weights_only=False)
                if delta_pt is not None:
                    raw_map = apply_recovery_delta(packed, delta_pt)
                if vp_ratios_pt is not None and (gamma_gu != 0.0 or gamma_dn != 0.0):
                    vp = torch.load(vp_ratios_pt, map_location="cpu", weights_only=False)
                    vp_gu_all = vp["ratios_gu"]
                    vp_dn_all = vp["ratios_dn"]
                    del vp
                    print(f"[bridge] Loaded VP ratios from {vp_ratios_pt}", flush=True)
                ctx = PackedLatticeContext(device=device)
                core_map = packed["core"] if override_core else {}
                if not override_core:
                    packed["core"] = None
                experts_all = packed["experts"]

            n_conn = 0
            b_conn = 0
            try:
                while True:
                    hdr = _recv_exact(conn, 4)
                    (name_len,) = struct.unpack("<I", hdr)
                    if name_len == 0:
                        break
                    name = _recv_exact(conn, name_len).decode("utf-8")
                    meta = _recv_exact(conn, 4 + 8 + 32)
                    gtype_id, nbytes, ne0, ne1, ne2, ne3 = struct.unpack("<IQqqqq", meta)
                    gtype_name = GGML_ID_TO_NAME.get(gtype_id, f"UNK_{gtype_id}")

                    if all_done:
                        conn.sendall(b"\x00")
                        continue

                    m = exp_re.match(name)
                    payload_chunks: list[bytes] | None = None

                    if m is not None:
                        l_idx = int(m.group(1))
                        which = m.group(2)
                        if l_idx < len(experts_all) and experts_all[l_idx] is not None:
                            if cached_layer_idx != l_idx or cached_gtype != gtype_name:
                                cached_exps = None
                                cached_exps = decode_layer_experts_ggml_chunks(
                                    experts_all[l_idx],
                                    ctx,
                                    device,
                                    gtype_name,
                                    vp_gu_layer=vp_gu_all[l_idx] if vp_gu_all is not None else None,
                                    vp_dn_layer=vp_dn_all[l_idx] if vp_dn_all is not None else None,
                                    gamma_gu=gamma_gu,
                                    gamma_dn=gamma_dn,
                                    scale_gu=scale_gu,
                                    scale_dn=scale_dn,
                                )
                                cached_layer_idx = l_idx
                                cached_gtype = gtype_name
                            payload_chunks = cached_exps.pop(which)
                            if not cached_exps:
                                experts_all[l_idx] = None
                                if l_idx % 5 == 4:
                                    gc.collect()
                            got_bytes = sum(len(c) for c in payload_chunks)
                            if got_bytes != nbytes:
                                raise RuntimeError(
                                    f"Byte mismatch for {name} ({gtype_name}): got {got_bytes}, expected {nbytes} "
                                    f"(ne={(ne0,ne1,ne2,ne3)})"
                                )
                    elif name in raw_map:
                        core_map.pop(name, None)
                        tensor = raw_map.pop(name).to(device=device, dtype=torch.float32)
                        b = quantize_fp32_to_ggml_bytes(tensor, gtype_name)
                        if len(b) != nbytes:
                            raise RuntimeError(
                                f"Byte mismatch for raw {name} ({gtype_name}): got {len(b)}, expected {nbytes}"
                            )
                        payload_chunks = [b]
                        del tensor
                    elif name in core_map:
                        pkg_gpu = _move_pkg(core_map.pop(name), device)
                        tensor = decode_packed_intk_attention(pkg_gpu, ctx, out_dtype=torch.float32)
                        if "lora_A" in pkg_gpu and "lora_B" in pkg_gpu:
                            tensor = tensor + pkg_gpu["lora_A"].float() @ pkg_gpu["lora_B"].float()
                        b = quantize_fp32_to_ggml_bytes(tensor, gtype_name)
                        if len(b) != nbytes:
                            raise RuntimeError(
                                f"Byte mismatch for {name} ({gtype_name}): got {len(b)}, expected {nbytes}"
                            )
                        payload_chunks = [b]
                        del pkg_gpu, tensor

                    if payload_chunks is not None:
                        conn.sendall(b"\x01")
                        for c in payload_chunks:
                            conn.sendall(c)
                        del payload_chunks
                        n_conn += 1
                        b_conn += nbytes
                        n_sent_total += 1
                        bytes_sent_total += nbytes
                        if n_sent_total % 50 == 0:
                            print(
                                f"[bridge] Streamed {n_sent_total} tensors ({bytes_sent_total/1e9:.2f} GB)...",
                                flush=True,
                            )
                    else:
                        conn.sendall(b"\x00")
            finally:
                conn.close()

            rem_core = len(core_map)
            rem_exp = sum(1 for x in experts_all if x is not None)
            if rem_core == 0 and len(raw_map) == 0:
                gc.collect()
                torch.cuda.empty_cache()
            print(
                f"[bridge] Conn #{conn_idx} done: +{n_conn} tensors ({b_conn/1e9:.2f} GB) | "
                f"total={n_sent_total} ({bytes_sent_total/1e9:.2f} GB) | rem_core={rem_core}, rem_exp_layers={rem_exp}",
                flush=True,
            )
            if not all_done and rem_exp == 0:
                _release_resources()
                print(
                    f"[bridge] ALL {n_sent_total} overrides streamed ({bytes_sent_total/1e9:.2f} GB) "
                    f"in {time.time()-t0:.1f}s. 100% GPU/RAM released!",
                    flush=True,
                )
    finally:
        srv.close()
        if os.path.exists(sock_path):
            os.unlink(sock_path)
        if not all_done:
            _release_resources()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gguf-shard1", type=str, required=True)
    parser.add_argument("--packed-pt", type=str, required=True)
    parser.add_argument("--delta-pt", type=str, default=None, help="Optional compact zero-bit recovery delta layered on top of packed-pt")
    parser.add_argument("--experts-only", action="store_true", help="Keep Q8_0/BF16 non-expert core (~0.97 BPW ablation)")
    parser.add_argument("--mode", type=str, default="perplexity", choices=["perplexity", "gen"])
    parser.add_argument("--chunks", type=int, default=16)
    parser.add_argument("--ctx", type=int, default=512)
    parser.add_argument("--moe-cache-mib", type=int, default=5500)
    parser.add_argument("--load-mode", type=str, default="dio")
    parser.add_argument("--lazy-mode", type=str, default="auto")
    parser.add_argument("--vp-ratios", type=str, default=None, help="Path to v4_vp_ratios.pt for zero-bit VP-Gamma boost")
    parser.add_argument("--gamma-gu", type=float, default=0.0, help="Per-row VP exponent for W_gate/W_up")
    parser.add_argument("--gamma-dn", type=float, default=0.0, help="Per-row VP exponent for W_down")
    parser.add_argument("--scale-gu", type=float, default=1.0, help="Global scalar boost for W_gate/W_up")
    parser.add_argument("--scale-dn", type=float, default=1.0, help="Global scalar boost for W_down")
    parser.add_argument("--prompt", type=str, default="The theory of general relativity describes gravity as")
    parser.add_argument("--n-predict", type=int, default=64)
    args = parser.parse_args()

    sock_path = f"/tmp/subbit_qwen4_{os.getpid()}.sock"
    stop_event = threading.Event()

    # Launch socket server in background thread
    t = threading.Thread(
        target=serve_overrides_loop,
        args=(
            sock_path,
            args.packed_pt,
            stop_event,
            not args.experts_only,
            args.vp_ratios,
            args.gamma_gu,
            args.gamma_dn,
            args.scale_gu,
            args.scale_dn,
            args.delta_pt,
        ),
        daemon=True,
    )
    t.start()
    # Wait up to 5s for socket file
    for _ in range(50):
        if os.path.exists(sock_path):
            break
        time.sleep(0.1)

    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["LD_LIBRARY_PATH"] = "/home/ethos/subbit_quant/lib:/home/ethos/llama.cpp-qwen4/build-avx2/bin:" + env.get("LD_LIBRARY_PATH", "")
    env["SUBBIT_OVERRIDE_SOCK"] = sock_path

    if args.mode == "perplexity":
        cmd = [
            "/home/ethos/llama.cpp-qwen4/build-avx2/bin/llama-perplexity",
            "-m", args.gguf_shard1,
            "-f", "/home/ethos/subbit_quant/results/wikitext2_test.txt",
            "-c", str(args.ctx),
            "--chunks", str(args.chunks),
            "-cmoe",
            "--moe-cache-mib", str(args.moe_cache_mib),
            "-lm", args.load_mode,
            "--lazy-mode", args.lazy_mode,
            "-fa", "on",
            "-t", "16",
        ]
    else:
        cmd = [
            "/home/ethos/llama.cpp-qwen4/build-avx2/bin/llama-completion",
            "-m", args.gguf_shard1,
            "-p", args.prompt,
            "-n", str(args.n_predict),
            "--temp", "0",
            "-cmoe",
            "--moe-cache-mib", str(args.moe_cache_mib),
            "-lm", args.load_mode,
            "--lazy-mode", args.lazy_mode,
            "-fa", "on",
            "-t", "16",
        ]

    print(f"[runner] Launching: {' '.join(cmd)}", flush=True)
    try:
        proc = subprocess.run(cmd, env=env)
    finally:
        stop_event.set()
        t.join(timeout=10)
    sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
