import glob
import re
import sys

import torch

print(
    "Py:", sys.version.split()[0],
    "Torch:", torch.__version__,
    "CUDA:", torch.cuda.is_available(),
    torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
)
for m in ("triton", "scipy", "numpy", "datasets", "transformers", "gguf", "huggingface_hub", "safetensors"):
    try:
        mod = __import__(m)
        print(f"  {m:16s}: {getattr(mod, '__version__', 'ok')}")
    except Exception:
        print(f"  {m:16s}: MISSING")

sys.path.insert(0, "/home/ethos/llama.cpp-qwen4/gguf-py")
import gguf

shards = sorted(
    glob.glob("/home/ethos/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-Q4_K_M/*.gguf")
)
for shard in shards:
    r = gguf.GGUFReader(shard, mode="r")
    print("\n=== SHARD:", shard.split("/")[-1], "tensors:", len(r.tensors), "===")
    if "00001" in shard:
        for k, f in r.fields.items():
            if any(
                x in k
                for x in (
                    "architecture", "block_count", "embedding_length", "feed_forward",
                    "expert", "head_count", "ssm", "engram", "ple", "rope", "vocab",
                    "full_attention", "swa", "key_length", "value_length", "norm",
                )
            ):
                try:
                    val = f.parts[f.data[0]]
                    if hasattr(val, "dtype") and str(val.dtype) == "uint8":
                        val = bytes(val).decode("utf-8", errors="replace")
                    elif hasattr(val, "tolist"):
                        lst = val.tolist()
                        val = lst[0] if len(lst) == 1 else (lst if len(lst) <= 8 else f"array(len={len(lst)})")
                    print(f"  KV {k:48s} = {val}")
                except Exception as e:
                    print(f"  KV {k:48s} = <err {e}>")
    seen = {}
    for t in r.tensors:
        pat = re.sub(r"blk\.\d+\.", "blk.X.", t.name)
        if pat not in seen:
            seen[pat] = (tuple(int(x) for x in t.shape), t.tensor_type.name, 1)
        else:
            s0, ty0, c0 = seen[pat]
            seen[pat] = (s0, ty0, c0 + 1)
    for pat, (s0, ty0, c0) in seen.items():
        print(f"  T {pat:48s} x{c0:2d} | shape={str(s0):24s} | type={ty0}")
