"""Reader & GPU symmetric unpacker for SBH1 Full Off-Diagonal Hessian files (`qwen4_full_hessians.bin`).

Binary layout (written by libllama.so SUBBIT_HESSIAN_OUT hook):
  - magic[4]          = b"SBH1"
  - uint32 hdr[5]     = (L=40, E=256, D=2048, H=512, PROBE_E=32)
  - int64  cnt_in[L]
  - float32 H_in[L, D_UT]                (upper triangle i <= j, row-major)
  - int64  cnt_dn[L, E]
  - float32 H_dn[L, E, H_UT]             (upper triangle i <= j, row-major)
  - int64  cnt_probe[2, PROBE_E]         (Layers 0 and 19, experts 0..PROBE_E-1)
  - float32 H_probe[2, PROBE_E, D_UT]
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch


class SBH1Reader:
    """Memory-mapped zero-copy reader for SBH1 full off-diagonal Hessians."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        with open(self.path, "rb") as fp:
            magic = fp.read(4)
            assert magic == b"SBH1", f"Bad SBH1 magic: {magic!r}"
            self.L, self.E, self.D, self.H, self.PROBE_E = struct.unpack("<5I", fp.read(20))

        self.D_UT = self.D * (self.D + 1) // 2
        self.H_UT = self.H * (self.H + 1) // 2

        off = 24
        self.off_cnt_in = off
        off += self.L * 8
        self.off_H_in = off
        off += self.L * self.D_UT * 4
        self.off_cnt_dn = off
        off += self.L * self.E * 8
        self.off_H_dn = off
        off += self.L * self.E * self.H_UT * 4
        self.off_cnt_probe = off
        off += 2 * self.PROBE_E * 8
        self.off_H_probe = off
        off += 2 * self.PROBE_E * self.D_UT * 4
        self.expected_size = off
        actual_size = self.path.stat().st_size
        assert actual_size == self.expected_size, f"Size mismatch: {actual_size} != {self.expected_size}"

        self._mm = np.memmap(self.path, dtype=np.uint8, mode="r")
        self.cnt_in = np.frombuffer(self._mm, dtype=np.int64, count=self.L, offset=self.off_cnt_in).copy()
        self.cnt_dn = np.frombuffer(self._mm, dtype=np.int64, count=self.L * self.E, offset=self.off_cnt_dn).reshape(self.L, self.E).copy()
        self.cnt_probe = np.frombuffer(self._mm, dtype=np.int64, count=2 * self.PROBE_E, offset=self.off_cnt_probe).reshape(2, self.PROBE_E).copy()

        self._triu_cache: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_triu(self, dim: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (dim, str(device))
        if key not in self._triu_cache:
            r, c = torch.triu_indices(dim, dim, device=device)
            self._triu_cache[key] = (r, c)
        return self._triu_cache[key]

    @torch.no_grad()
    def unpack_ut(self, ut_np: np.ndarray, dim: int, device: torch.device, scale: float = 1.0) -> torch.Tensor:
        """Unpack 1D float32 upper-triangle vector [dim*(dim+1)/2] -> symmetric [dim, dim] fp32 on device."""
        v = torch.from_numpy(np.array(ut_np, dtype=np.float32, copy=True)).to(device)
        if scale != 1.0:
            v.mul_(scale)
        r, c = self._get_triu(dim, device)
        M = torch.empty((dim, dim), device=device, dtype=torch.float32)
        M[r, c] = v
        M[c, r] = v
        return M

    @torch.no_grad()
    def get_H_in(self, layer: int, device: torch.device, normalize: bool = True) -> torch.Tensor:
        off = self.off_H_in + layer * self.D_UT * 4
        ut = np.frombuffer(self._mm, dtype=np.float32, count=self.D_UT, offset=off)
        denom = float(max(int(self.cnt_in[layer]), 1))
        H = self.unpack_ut(ut, self.D, device, scale=1.0 / denom)
        if normalize:
            m = H.diag().mean().clamp(min=1e-12)
            H.div_(m)
        return H

    @torch.no_grad()
    def get_H_dn(self, layer: int, expert: int, device: torch.device, normalize: bool = True) -> Tuple[torch.Tensor, int]:
        cnt = int(self.cnt_dn[layer, expert])
        off = self.off_H_dn + (layer * self.E + expert) * self.H_UT * 4
        ut = np.frombuffer(self._mm, dtype=np.float32, count=self.H_UT, offset=off)
        denom = float(max(cnt, 1))
        H = self.unpack_ut(ut, self.H, device, scale=1.0 / denom)
        if normalize and cnt > 0:
            m = H.diag().mean().clamp(min=1e-12)
            H.div_(m)
        return H, cnt

    @torch.no_grad()
    def get_H_probe(self, slot: int, expert: int, device: torch.device, normalize: bool = True) -> Tuple[torch.Tensor, int]:
        cnt = int(self.cnt_probe[slot, expert])
        off = self.off_H_probe + (slot * self.PROBE_E + expert) * self.D_UT * 4
        ut = np.frombuffer(self._mm, dtype=np.float32, count=self.D_UT, offset=off)
        denom = float(max(cnt, 1))
        H = self.unpack_ut(ut, self.D, device, scale=1.0 / denom)
        if normalize and cnt > 0:
            m = H.diag().mean().clamp(min=1e-12)
            H.div_(m)
        return H, cnt


@torch.no_grad()
def graft_correlation_hessian(H_layer: torch.Tensor, h_diag_expert: torch.Tensor) -> torch.Tensor:
    """Build exact PSD per-expert Hessian D_e^{1/2} C_layer D_e^{1/2} matching imatrix diagonal h_diag_expert
    while preserving the full off-diagonal correlation structure C_layer of H_layer!
    """
    d_l = H_layer.diag().clamp(min=1e-12).sqrt()
    inv_dl = 1.0 / d_l
    C = H_layer * (inv_dl.unsqueeze(1) * inv_dl.unsqueeze(0))
    d_e = h_diag_expert.clamp(min=1e-12).sqrt()
    H_graft = C * (d_e.unsqueeze(1) * d_e.unsqueeze(0))
    H_graft = 0.5 * (H_graft + H_graft.T)
    m = H_graft.diag().mean().clamp(min=1e-12)
    return H_graft / m


class SBH3Reader:
    """Memory-mapped zero-copy reader for SBH3 (Top-48 per-expert H_in + Full H_core in fp32-diag + fp16-corr)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        with open(self.path, "rb") as fp:
            magic = fp.read(4)
            assert magic == b"SBH3", f"Bad SBH3 magic: {magic!r}"
            self.L, self.E, self.K, self.D, self.D4, self.H = struct.unpack("<6I", fp.read(24))

        self.D_UT = self.D * (self.D + 1) // 2
        self.D4_UT = self.D4 * (self.D4 + 1) // 2
        self.H_UT = self.H * (self.H + 1) // 2

        self.rec_D_bytes = self.D * 4 + self.D_UT * 2
        self.rec_D4_bytes = self.D4 * 4 + self.D4_UT * 2
        self.rec_H_bytes = self.H * 4 + self.H_UT * 2

        off = 28
        self.off_top_ids = off
        off += self.L * self.K * 4
        self.off_cnt_top = off
        off += self.L * self.K * 8
        self.off_cnt_attn = off
        off += self.L * 8
        self.off_cnt_out = off
        off += self.L * 8
        self.off_cnt_shdn = off
        off += self.L * 8

        self.off_H_top = off
        off += self.L * self.K * self.rec_D_bytes
        self.off_H_attn = off
        off += self.L * self.rec_D_bytes
        self.off_H_out = off
        off += self.L * self.rec_D4_bytes
        self.off_H_shdn = off
        off += self.L * self.rec_H_bytes

        actual = self.path.stat().st_size
        assert actual == off, f"SBH3 size mismatch: {actual} != {off}"

        self._mm = np.memmap(self.path, dtype=np.uint8, mode="r")
        self.top_ids = np.frombuffer(self._mm, dtype=np.int32, count=self.L * self.K, offset=self.off_top_ids).reshape(self.L, self.K).copy()
        self.cnt_top = np.frombuffer(self._mm, dtype=np.int64, count=self.L * self.K, offset=self.off_cnt_top).reshape(self.L, self.K).copy()
        self.cnt_attn = np.frombuffer(self._mm, dtype=np.int64, count=self.L, offset=self.off_cnt_attn).copy()
        self.cnt_out = np.frombuffer(self._mm, dtype=np.int64, count=self.L, offset=self.off_cnt_out).copy()
        self.cnt_shdn = np.frombuffer(self._mm, dtype=np.int64, count=self.L, offset=self.off_cnt_shdn).copy()

        # Build fast lookup (layer, expert_id) -> slot k in [0..K-1]
        self.rank_lookup: Dict[Tuple[int, int], int] = {}
        for l in range(self.L):
            for k in range(self.K):
                self.rank_lookup[(l, int(self.top_ids[l, k]))] = k

        self._triu_cache: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_triu(self, dim: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (dim, str(device))
        if key not in self._triu_cache:
            self._triu_cache[key] = torch.triu_indices(dim, dim, device=device)
        return self._triu_cache[key]

    @torch.no_grad()
    def _unpack_rec(self, offset: int, dim: int, device: torch.device, normalize: bool = True) -> torch.Tensor:
        ut_len = dim * (dim + 1) // 2
        diag_np = np.frombuffer(self._mm, dtype=np.float32, count=dim, offset=offset)
        corr_np = np.frombuffer(self._mm, dtype=np.float16, count=ut_len, offset=offset + dim * 4)
        diag = torch.from_numpy(np.array(diag_np, dtype=np.float32, copy=True)).to(device).clamp(min=0.0)
        corr = torch.from_numpy(np.array(corr_np, dtype=np.float16, copy=True)).to(device).float()
        r, c = self._get_triu(dim, device)
        C = torch.empty((dim, dim), device=device, dtype=torch.float32)
        C[r, c] = corr
        C[c, r] = corr
        sd = diag.sqrt()
        H = C * (sd.unsqueeze(1) * sd.unsqueeze(0))
        H = 0.5 * (H + H.T)
        if normalize:
            m = H.diag().mean().clamp(min=1e-12)
            H.div_(m)
        # Guard against tiny negative eigenvalues introduced by fp16 correlation rounding (e.g. 4096x4096 H_out)
        # Fast Gershgorin/Cholesky check: only run eigendecomp if H + 0.01*I fails Cholesky!
        eye = torch.eye(dim, device=device, dtype=torch.float32)
        try:
            torch.linalg.cholesky(H + 0.01 * eye)
        except RuntimeError:
            evals, evecs = torch.linalg.eigh(H)
            evals = evals.clamp(min=0.0)
            H = (evecs * evals.unsqueeze(0)) @ evecs.T
            H = 0.5 * (H + H.T)
            if normalize:
                H.div_(H.diag().mean().clamp(min=1e-12))
        return H

    @torch.no_grad()
    def get_H_top(self, layer: int, expert: int, device: torch.device, normalize: bool = True) -> Tuple[torch.Tensor | None, int]:
        k = self.rank_lookup.get((layer, expert))
        if k is None:
            return None, 0
        cnt = int(self.cnt_top[layer, k])
        off = self.off_H_top + (layer * self.K + k) * self.rec_D_bytes
        return self._unpack_rec(off, self.D, device, normalize=normalize), cnt

    @torch.no_grad()
    def get_H_attn(self, layer: int, device: torch.device, normalize: bool = True) -> Tuple[torch.Tensor, int]:
        off = self.off_H_attn + layer * self.rec_D_bytes
        return self._unpack_rec(off, self.D, device, normalize=normalize), int(self.cnt_attn[layer])

    @torch.no_grad()
    def get_H_out(self, layer: int, device: torch.device, normalize: bool = True) -> Tuple[torch.Tensor, int]:
        off = self.off_H_out + layer * self.rec_D4_bytes
        return self._unpack_rec(off, self.D4, device, normalize=normalize), int(self.cnt_out[layer])

    @torch.no_grad()
    def get_H_shdn(self, layer: int, device: torch.device, normalize: bool = True) -> Tuple[torch.Tensor, int]:
        off = self.off_H_shdn + layer * self.rec_H_bytes
        return self._unpack_rec(off, self.H, device, normalize=normalize), int(self.cnt_shdn[layer])
