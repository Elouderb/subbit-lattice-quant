import re
import sys

import numpy as np

sys.path.insert(0, "/home/ethos/llama.cpp-qwen4/gguf-py")
import gguf

p = "/home/ethos/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/b068eeccbecff93347583944ec4d42bca763b8ce/imatrix_unsloth.gguf_file"
r = gguf.GGUFReader(p, mode="r")
print("imatrix tensors:", len(r.tensors))
seen = {}
for t in r.tensors:
    pat = re.sub(r"blk\.\d+\.", "blk.X.", t.name)
    if pat not in seen:
        seen[pat] = (tuple(int(x) for x in t.shape), t.tensor_type.name, 1)
    else:
        s0, ty0, c0 = seen[pat]
        seen[pat] = (s0, ty0, c0 + 1)
for pat, (s0, ty0, c0) in seen.items():
    print(f"  {pat:52s} x{c0:3d} | shape={str(s0):18s} | {ty0}")

for l in (0, 20, 40):
    for suffix in ("ffn_gate_exps.weight", "ffn_down_exps.weight"):
        c_t = next((t for t in r.tensors if t.name == f"blk.{l}.{suffix}.in_counts"), None)
        s_t = next((t for t in r.tensors if t.name == f"blk.{l}.{suffix}.in_sum2"), None)
        if c_t is not None:
            c = np.array(c_t.data, dtype=np.float64)
            print(f"  L{l:2d} {suffix}.in_counts shape={c.shape} min={c.min():.0f} p25={np.percentile(c,25):.0f} med={np.median(c):.0f} p75={np.percentile(c,75):.0f} max={c.max():.0f}")
        if s_t is not None:
            d = np.array(s_t.data, dtype=np.float64)
            # Check per-expert total energy if 2D [256, D]
            if d.ndim == 2:
                e_tot = d.sum(axis=-1)
                e_sort = np.sort(e_tot)
                top64 = e_sort[-64:].sum() / max(e_tot.sum(), 1e-12) * 100
                bot96 = e_sort[:96].sum() / max(e_tot.sum(), 1e-12) * 100
                print(f"  L{l:2d} {suffix}.in_sum2 shape={d.shape} | exp_energy top64={top64:.1f}% bot96={bot96:.1f}% max/min={e_sort[-1]/max(e_sort[0],1e-12):.1f}x")
            else:
                print(f"  L{l:2d} {suffix}.in_sum2 shape={d.shape} max/med={d.max()/max(np.median(d),1e-12):.1f}x")
