"""Fast GPU-vectorized GGUF Q8_0 / Q8_K / F16 / BF16 / F32 dequantizer & re-quantizer.

Allows streaming individual layers directly from Unsloth UD-Q8_K_XL GGUF shards into PyTorch
on GPU (< 2 GB RAM peak) and re-packing reconstructed sub-bit quantized weights into exact
GGML Q8_0 / Q8_K / F16 / BF16 / F32 byte streams for zero-extra-disk llama.cpp verification!

Exact GGML block layouts (verified against ggml-common.h):
  - Q8_0 (type 8):  32 elems / block = 34 bytes: [fp16 d (2B), int8 qs[32] (32B)]
  - Q8_K (type 15): 256 elems / block = 292 bytes: [fp32 d (4B), int8 qs[256] (256B), int16 bsums[16] (32B)]
  - F32  (type 0):  4 bytes/elem
  - F16  (type 1):  2 bytes/elem
  - BF16 (type 30): 2 bytes/elem
"""

from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def dequantize_ggml_to_fp32(
    raw_u8: np.ndarray,
    ggml_type_name: str,
    shape_pytorch: tuple[int, ...],
    device: torch.device,
) -> torch.Tensor:
    """Dequantize raw GGML bytes into an exact float32 tensor of shape `shape_pytorch` on `device`.

    Note on GGUF vs PyTorch shape order:
      gguf-py reports `t.shape` in GGML column-major order `(ne0, ne1, [ne2])`.
      The C-contiguous PyTorch tensor order is reversed: `(ne2, ne1, ne0)` (so `ne0` is last dim!).
    """
    n_elems = 1
    for s in shape_pytorch:
        n_elems *= int(s)

    if ggml_type_name == "F32":
        arr = np.frombuffer(raw_u8.tobytes() if not raw_u8.flags["C_CONTIGUOUS"] else raw_u8, dtype=np.float32)
        return torch.from_numpy(arr.copy()).to(device=device, dtype=torch.float32).view(*shape_pytorch)

    if ggml_type_name == "F16":
        arr = np.frombuffer(raw_u8.tobytes() if not raw_u8.flags["C_CONTIGUOUS"] else raw_u8, dtype=np.float16)
        return torch.from_numpy(arr.copy()).to(device=device, dtype=torch.float32).view(*shape_pytorch)

    if ggml_type_name == "BF16":
        arr = np.frombuffer(raw_u8.tobytes() if not raw_u8.flags["C_CONTIGUOUS"] else raw_u8, dtype=np.uint16)
        t = torch.from_numpy(arr.copy()).view(torch.bfloat16).to(device=device, dtype=torch.float32)
        return t.view(*shape_pytorch)

    if ggml_type_name == "Q8_0":
        assert n_elems % 32 == 0
        n_blk = n_elems // 32
        u8 = torch.from_numpy(np.ascontiguousarray(raw_u8.reshape(n_blk, 34))).to(device)
        d = u8[:, :2].contiguous().view(torch.float16).to(torch.float32)  # [n_blk, 1]
        qs = u8[:, 2:].contiguous().view(torch.int8).to(torch.float32)    # [n_blk, 32]
        return (qs * d).reshape(*shape_pytorch)

    if ggml_type_name == "Q8_K":
        assert n_elems % 256 == 0
        n_blk = n_elems // 256
        u8 = torch.from_numpy(np.ascontiguousarray(raw_u8.reshape(n_blk, 292))).to(device)
        d = u8[:, :4].contiguous().view(torch.float32)                     # [n_blk, 1]
        qs = u8[:, 4:260].contiguous().view(torch.int8).to(torch.float32)  # [n_blk, 256]
        return (qs * d).reshape(*shape_pytorch)

    raise NotImplementedError(f"Unsupported GGML type for fast GPU dequant: {ggml_type_name}")


@torch.no_grad()
def quantize_fp32_to_ggml_bytes(
    tensor: torch.Tensor,
    ggml_type_name: str,
) -> bytes:
    """Pack a float32 tensor (on GPU or CPU) into exact GGML byte representation (`Q8_0`, `Q8_K`, `F16`, `BF16`, `F32`)."""
    t = tensor.detach().float().contiguous()
    n_elems = t.numel()

    if ggml_type_name == "F32":
        return t.cpu().numpy().astype(np.float32).tobytes()

    if ggml_type_name == "F16":
        return t.to(torch.float16).cpu().numpy().tobytes()

    if ggml_type_name == "BF16":
        return t.to(torch.bfloat16).view(torch.uint16).cpu().numpy().tobytes()

    if ggml_type_name == "Q8_0":
        assert n_elems % 32 == 0
        x = t.view(-1, 32)  # [n_blk, 32]
        amax = x.abs().amax(dim=-1, keepdim=True)
        d = amax / 127.0
        inv_d = torch.where(d > 0, 1.0 / d, torch.zeros_like(d))
        qs = (x * inv_d).round().clamp(-127.0, 127.0).to(torch.int8)
        d_u8 = d.to(torch.float16).view(torch.uint8)       # [n_blk, 2]
        qs_u8 = qs.view(torch.uint8)                       # [n_blk, 32]
        out = torch.cat([d_u8, qs_u8], dim=-1).contiguous()
        return out.cpu().numpy().tobytes()

    if ggml_type_name == "Q8_K":
        assert n_elems % 256 == 0
        x = t.view(-1, 256)  # [n_blk, 256]
        amax = x.abs().amax(dim=-1, keepdim=True)
        # GGML quantize_row_q8_K uses max abs / 127.0 (signed max)
        d = amax / 127.0
        inv_d = torch.where(d > 0, 1.0 / d, torch.zeros_like(d))
        qs = (x * inv_d).round().clamp(-127.0, 127.0).to(torch.int8)
        # bsums[16]: sum of each 16-element sub-block in int16!
        bsums = qs.view(-1, 16, 16).to(torch.int32).sum(dim=-1).to(torch.int16)  # [n_blk, 16]
        d_u8 = d.to(torch.float32).view(torch.uint8)       # [n_blk, 4]
        qs_u8 = qs.view(torch.uint8)                       # [n_blk, 256]
        bs_u8 = bsums.view(torch.uint8)                    # [n_blk, 32]
        out = torch.cat([d_u8, qs_u8, bs_u8], dim=-1).contiguous()
        return out.cpu().numpy().tobytes()

    raise NotImplementedError(f"Unsupported GGML type for fast pack: {ggml_type_name}")


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.randn(256, 512, device=dev) * 0.05
    for ty in ("F32", "F16", "BF16", "Q8_0", "Q8_K"):
        b = quantize_fp32_to_ggml_bytes(x, ty)
        y = dequantize_ggml_to_fp32(np.frombuffer(b, dtype=np.uint8), ty, tuple(x.shape), dev)
        rel = (x - y).norm().item() / x.norm().item()
        print(f"GGML {ty:4s}: bytes={len(b):7d} | roundtrip rel_err={rel:.2e}")
        assert rel < 0.01
    print("ALL GGML Q8_0 / Q8_K ROUND-TRIP TESTS PASSED!")
