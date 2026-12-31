import sys

sys.path.insert(0, "/home/ethos/llama.cpp-qwen4/gguf-py")
import gguf

p = "/home/ethos/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/b068eeccbecff93347583944ec4d42bca763b8ce/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf"
r = gguf.GGUFReader(p, mode="r")
h = {}
for t in r.tensors:
    h[t.tensor_type.name] = h.get(t.tensor_type.name, 0) + 1
print("UD-Q8_K_XL tensor types:", h)
for t in r.tensors:
    if t.name.startswith("blk.0.") or t.name.startswith("blk.3."):
        print(f"  {t.name:40s} {t.tensor_type.name:6s} {tuple(int(x) for x in t.shape)}")
