"""Build a strictly test-disjoint 96-chunk (49,152-token) diverse calibration set for Qwen4-35B-A3B.

Composition (zero overlap with WikiText-2 test OR any of our 5 greedy test prompts!):
  - 80 chunks (40,960 tokens): WikiText-2 train (from cal_wt2_train.txt)
  - 10 chunks ( 5,120 tokens): Idiomatic Python 3.12 stdlib modules (heapq, difflib, pathlib, functools, json/encoder)
  -  6 chunks ( 3,072 tokens): Qwen4 chat-formatted (enable_thinking=False) math, science, CS, and concise Q&A

Saves tokenized [1, 512] chunk list to /dev/shm/qwen4_diverse_96ch_ids.pt (~0.4 MB).
"""

from __future__ import annotations

import random
from pathlib import Path

import torch
from transformers import AutoTokenizer

TOKENIZER_DIR = "/home/ethos/Strata-data/models/tokenizer"
WT2_TRAIN_TXT = "/home/ethos/subbit_quant/results/cal_wt2_train.txt"
OUT_PT = "/home/ethos/subbit_quant/results/qwen4_diverse_96ch_ids.pt"

STDLIB_DIR = Path("/home/ethos/.pyenv/versions/3.12.9/lib/python3.12")
STDLIB_FILES = [
    "heapq.py",
    "functools.py",
    "difflib.py",
    "pathlib.py",
    "json/encoder.py",
    "collections/__init__.py",
]

# Strictly disjoint from our 5 eval prompts (no relativity, no Apollo 11, no binary_search, no 60/40 train, no hash table!)
CHAT_PAIRS = [
    (
        "A cyclist rides at 18 km/h for 2 hours, then climbs a hill at 10 km/h for 1.5 hours. What is the total distance? Show the steps briefly.",
        "## Total Distance\n\n**Segment 1:** 18 km/h × 2 hours = **36 km**\n\n**Segment 2:** 10 km/h × 1.5 hours = **15 km**\n\n**Total distance:** 36 + 15 = **51 km**",
    ),
    (
        "A rectangular garden is 14 meters long and 9 meters wide. What are its area and perimeter?",
        "**Area:** 14 × 9 = **126 square meters**\n\n**Perimeter:** 2 × (14 + 9) = 2 × 23 = **46 meters**",
    ),
    (
        "A store sells notebooks for $3.50 each and pens for $1.25 each. If you buy 4 notebooks and 6 pens, what is the total cost?",
        "- Notebooks: 4 × $3.50 = **$14.00**\n- Pens: 6 × $1.25 = **$7.50**\n- Total cost: $14.00 + $7.50 = **$21.50**",
    ),
    (
        "A water tank fills at 12 liters per minute for 15 minutes and then drains at 5 liters per minute for 8 minutes. How many liters remain?",
        "- Added: 12 × 15 = **180 liters**\n- Drained: 5 × 8 = **40 liters**\n- Remaining: 180 − 40 = **140 liters**",
    ),
    (
        "Compute 175 + 85 and 240 - 65, showing each step.",
        "- 175 + 85 = 175 + 25 + 60 = **260**\n- 240 − 65 = 240 − 40 − 25 = **175**",
    ),
    (
        "If a bakery bakes 36 loaves per hour for 3.5 hours and sells 95 loaves, how many loaves are left?",
        "- Baked: 36 × 3.5 = **126 loaves**\n- Sold: 95 loaves\n- Remaining: 126 − 95 = **31 loaves**",
    ),
    (
        "Explain how a binary search tree works in 3 concise sentences.",
        "A binary search tree organizes nodes so that every key in a node's left subtree is smaller and every key in its right subtree is larger. This ordering lets lookups, insertions, and deletions discard half of the remaining tree at each step when the tree is balanced, achieving O(log n) time. If keys are inserted in sorted order without rebalancing, the tree can degenerate into a linked list with O(n) operations.",
    ),
    (
        "Explain how TCP ensures reliable delivery in 3 concise sentences.",
        "TCP divides data into numbered segments and requires the receiver to send acknowledgments confirming which bytes have arrived intact. If an acknowledgment is not received before a timeout, the sender retransmits the missing segments and adjusts its sending rate to avoid network congestion. Sequence numbers also allow the receiver to reassemble out-of-order packets into an exact, ordered byte stream.",
    ),
    (
        "Explain photosynthesis in 3 concise sentences.",
        "Photosynthesis is the process by which plants, algae, and some bacteria convert sunlight, water, and carbon dioxide into chemical energy stored as glucose. Chlorophyll pigments inside chloroplasts absorb light energy to drive electron transport and split water molecules, releasing oxygen as a byproduct. The resulting ATP and NADPH then power the Calvin cycle to fix atmospheric carbon into organic sugars.",
    ),
    (
        "Write a concise Python function `merge_sorted(a, b)` that merges two sorted lists into one sorted list.",
        "```python\ndef merge_sorted(a, b):\n    out = []\n    i = j = 0\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            out.append(a[i])\n            i += 1\n        else:\n            out.append(b[j])\n            j += 1\n    out.extend(a[i:])\n    out.extend(b[j:])\n    return out\n```",
    ),
    (
        "Write a Python function `is_palindrome(s)` that ignores case and non-alphanumeric characters.",
        "```python\ndef is_palindrome(s):\n    cleaned = [ch.lower() for ch in s if ch.isalnum()]\n    return cleaned == cleaned[::-1]\n```",
    ),
    (
        "Write a Python function `flatten(nested)` that recursively flattens nested lists.",
        "```python\ndef flatten(nested):\n    result = []\n    for item in nested:\n        if isinstance(item, list):\n            result.extend(flatten(item))\n        else:\n            result.append(item)\n    return result\n```",
    ),
    (
        "What is the difference between a process and a thread in 3 concise sentences?",
        "A process is an independent execution unit with its own isolated virtual address space, file descriptors, and operating system resources. Threads live inside a process and share its heap memory and open files while maintaining separate execution stacks and registers. Because they share memory, threads are cheaper to create and switch between, though they require synchronization to avoid race conditions.",
    ),
    (
        "Explain gradient descent in 3 concise sentences.",
        "Gradient descent is an iterative optimization algorithm that minimizes a differentiable loss function by moving parameters in the direction opposite to the gradient. At each step, the gradient vector points toward the steepest local increase, so subtracting a learning-rate-scaled gradient reduces the objective. Choosing an appropriate learning rate and schedule balances fast convergence against instability or overshooting.",
    ),
    (
        "A car uses 8 liters of fuel per 100 km. How many liters are needed for a 350 km trip, and what does it cost at $1.60 per liter?",
        "- Fuel needed: (350 / 100) × 8 = 3.5 × 8 = **28 liters**\n- Total cost: 28 × $1.60 = **$44.80**",
    ),
    (
        "A factory produces 45 widgets per hour on Line A and 35 widgets per hour on Line B. How many widgets do both lines produce together in 4 hours?",
        "- Combined rate: 45 + 35 = 80 widgets/hour\n- Total in 4 hours: 80 × 4 = **320 widgets**",
    ),
    (
        "Explain how virtual memory works in 3 concise sentences.",
        "Virtual memory gives each process the illusion of a large, contiguous private address space independent of physical RAM layout. The CPU's memory management unit translates virtual addresses into physical frames using page tables cached in the TLB. Pages that are not currently resident in RAM can be loaded on demand from disk via page faults, enabling isolation and safe multitasking.",
    ),
    (
        "Write a Python function `count_words(text)` returning a dictionary of lowercase word frequencies.",
        "```python\nimport re\nfrom collections import Counter\n\ndef count_words(text):\n    words = re.findall(r\"[a-zA-Z0-9']+\", text.lower())\n    return dict(Counter(words))\n```",
    ),
]


def main():
    tok = AutoTokenizer.from_pretrained(TOKENIZER_DIR)

    # 1. 80 chunks of WikiText-2 train
    wt2_text = Path(WT2_TRAIN_TXT).read_text(encoding="utf-8")
    wt2_ids = tok.encode(wt2_text, add_special_tokens=False)
    assert len(wt2_ids) >= 80 * 512
    wt2_chunks = [torch.tensor(wt2_ids[i * 512 : (i + 1) * 512], dtype=torch.long).unsqueeze(0) for i in range(80)]

    # 2. 10 chunks of idiomatic Python stdlib code
    code_blobs = []
    for rel in STDLIB_FILES:
        p = STDLIB_DIR / rel
        if p.exists():
            code_blobs.append(p.read_text(encoding="utf-8", errors="ignore"))
    code_ids = tok.encode("\n\n".join(code_blobs), add_special_tokens=False)
    assert len(code_ids) >= 10 * 512
    # Stride across modules for diversity
    stride = max(512, (len(code_ids) - 512) // 10)
    code_chunks = [
        torch.tensor(code_ids[i * stride : i * stride + 512], dtype=torch.long).unsqueeze(0)
        for i in range(10)
    ]

    # 3. 6 chunks of Qwen4 chat-formatted math / CS / code / EOS examples
    chat_ids = []
    for u, a in CHAT_PAIRS * 3:
        s = tok.apply_chat_template(
            [{"role": "user", "content": u}, {"role": "assistant", "content": a}],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        chat_ids.extend(tok.encode(s, add_special_tokens=False))
    assert len(chat_ids) >= 6 * 512
    chat_chunks = [torch.tensor(chat_ids[i * 512 : (i + 1) * 512], dtype=torch.long).unsqueeze(0) for i in range(6)]

    # Interleave deterministically so every 24-chunk block has ~20 WT2 + ~2.5 code + ~1.5 chat!
    rng = random.Random(2026)
    tagged = [("wt2", c) for c in wt2_chunks] + [("code", c) for c in code_chunks] + [("chat", c) for c in chat_chunks]
    rng.shuffle(tagged)
    chunks = [c for _, c in tagged]
    kinds = [k for k, _ in tagged]

    torch.save({"chunks": chunks, "kinds": kinds}, OUT_PT)
    print(f"[cal] Saved {len(chunks)} diverse chunks ({len(chunks)*512:,} tokens) -> {OUT_PT}", flush=True)
    print(f"      Breakdown: wt2={kinds.count('wt2')}, code={kinds.count('code')}, chat={kinds.count('chat')}", flush=True)


if __name__ == "__main__":
    main()
