# Sub-Bit and Near-1-Bit Quantization of 35B Mixture-of-Experts Language Models on a Single Consumer GPU

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25819128.svg)](https://doi.org/10.5281/zenodo.25819128)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Checkpoints-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/Elouderb/Qwen4-35B-A3B-SubBit-Lattice-24D)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0003--2902--7856-A6CE39?logo=orcid)](https://orcid.org/0009-0003-2902-7856)
[![Paper](https://img.shields.io/badge/Manuscript-PDF-red.svg)](paper/main.pdf)
[![Paper License: CC BY 4.0](https://img.shields.io/badge/Paper-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

**Author:** Ethan Louderback ([ORCID: 0009-0003-2902-7856](https://orcid.org/0009-0003-2902-7856))  
**Zenodo DOI:** [10.5281/zenodo.25819128](https://doi.org/10.5281/zenodo.25819128) ([Zenodo Record](https://zenodo.org/records/25819128))  
**Hugging Face Checkpoints:** [`Elouderb/Qwen4-35B-A3B-SubBit-Lattice-24D`](https://huggingface.co/Elouderb/Qwen4-35B-A3B-SubBit-Lattice-24D)  
**Manuscript PDF:** [`paper/main.pdf`](paper/main.pdf)

---

## Abstract

We present a bit-exact 24-dimensional algebraic lattice quantization and recovery framework that compresses **Qwen4-35B-A3B** (40 layers, 256 routed experts/layer, 34.00B non-embedding parameters) from **38.0 GB** (8-bit reference) down to **3.19–5.40 GB** entirely on a **single consumer NVIDIA RTX 3060 (12 GB VRAM)**.

Our framework combines:
1. **Unified 24D Algebraic Lattice Hierarchy:** Extended Binary Golay $\mathcal{G}_{24}$ (`0.50 BPW`), the complete 196,560-vector Leech lattice kissing shell $\Lambda_{24}$ (`0.75 BPW`) via custom fused Triton Shape-B/C argmax kernels and a 4.72 MB $O(1)$ GPU gather table, and bit-exact 2-stage and 3-stage residual Golay codebooks (`Golay2`, `1.00 BPW`; `Golay3`, `1.50 BPW`, 43.4% lower Gaussian MSE than `Golay2`).
2. **Full Off-Diagonal Hessian Block-24 LDLQ + Monotonic BCD:** Exact layer-wide $2048\times 2048$ input Hessians and per-expert $512\times 512$ intermediate Hessians with Empirical-Bayes shrinkage and gated intra-expert Hermitian weight tying.
3. **Zero-Extra-Bit Commuting Variance-Preserving Rescaling (`VP-Gamma`):** Analytically corrects MMSE output norm shrinkage across 40 stacked layers by absorbing $r^\gamma$ directly into existing FP16 row scales (`+0.0000 BPW`), slashing `0.75 BPW` zero-backprop WikiText-2 PPL from `52.36` to `41.73`.
4. **Consumer-GPU Layer-Streamed E2E KL + Trust-Region Discrete `SD-PV`:** Exact 40-layer Qwen4-Exp PyTorch engine (`< 4 GB` peak VRAM via manual reverse-mode layer checkpointing and zero-RAM mmap Layer-1 PLE table) paired with rotated-basis Trust-Region Line-Search Steepest-Descent Discrete Lattice PV-Tuning (`SD-PV`), accepting `343k–937k` guaranteed-descent discrete lattice flips at `+0.0000 BPW`.

---

## Headline Results (`Qwen4-35B-A3B`)

*(WikiText-2 Test, exact `llama-perplexity` protocol, $n_{\text{ctx}}=512$, 16 chunks = 4,096 scored tokens & 8 chunks = 2,048 scored tokens, zero test leakage, 100% honest global non-embedding BPW)*

| Variant | Packed Size | Honest Global BPW | Recovery (1× RTX 3060) | WT2 8-ch PPL | **WT2 16-ch PPL** | vs. 8-Bit |
|---|---:|---:|---|---:|---:|---:|
| `UD-Q8_K_XL` (8-bit ref) | ~38.0 GB | ~8.94 | 0 | 7.27 | **8.07** | 1.00× |
| `Strata Compact` (3.5-bit) | ~15.0 GB | ~3.53 | 0 | 7.71 | **8.62** | 1.07× |
| **Ours `0.75 BPW` v4 + `VP-Gamma` (Zero-Backprop)** | **3.19 GB** | **0.7503** | 0 | 35.51 | **41.73** | 5.17× |
| **Ours `0.93 BPW` All-Leech (Zero-Backprop)** | **3.95 GB** | **0.9298** | 0 | 24.66 | **28.70** | 3.55× |
| **Ours `1.18 BPW` All-Golay2 (Zero-Backprop)** | **5.01 GB** | **1.1788** | 0 | 16.36 | **18.72** | 2.32× |
| **Ours `0.93 BPW` All-Leech + `SD-PV` (Sub-1-Bit)** | **3.96 GB** | **0.9313** | 40 st + 419k Leech flips | **12.01** | **13.36** | **1.65×** |
| **Ours `1.18 BPW` All-Golay2 + `SD-PV`** | **5.02 GB** | **1.1803** | +37k tok + 465k flips | **10.13** | **11.21** | **1.39×** |
| **Ours `1.27 BPW` Hot-48 `Golay3` + `SD-PV`** | **5.40 GB** | **1.2715** | 36 st + 937k Golay3 flips | **9.13** | **10.31** | **1.28×** |

---

## Repository Structure

```text
├── paper/
│   ├── main.pdf                  # Compiled 17-page Zenodo manuscript
│   ├── main.tex                  # LaTeX source
│   ├── references.bib            # BibTeX bibliography
│   ├── generate_figures.py       # Reproduces all 4 vector PDF figures from results/*.json
│   └── figures/                  # Vector PDF figures
├── subbit/
│   ├── lattices.py               # Golay-24, Leech-24, E8 codebooks
│   ├── triton_leech.py           # Custom fused Triton Shape-B & Shape-C Leech argmax kernels
│   ├── transforms.py             # Exact 2-matmul Kronecker-Sylvester Randomized Hadamard (FWHT)
│   ├── ptq.py                    # Block-24 LDLQ + Monotonic BCD + Bit-Exact Golay3 capture
│   ├── packed_lattice.py         # Packed 24D lattice codec, 4.72 MB Leech table & SD-PV
│   ├── full_hessian.py           # Binary SBH1 reader/writer for full off-diagonal Hessians
│   └── gguf_q8.py                # Fast GPU GGML Q8_0 / BF16 / F32 dequantizer & encoder
├── experiments/
│   ├── quantize_qwen4_fullh.py   # Zero-backprop Full-H + VP-Gamma Qwen4-35B-A3B quantizer
│   ├── build_hot48_golay3_delta.py # Top-48 hot-expert bit-exact Golay3 standalone upgrade
│   ├── qwen4_e2e_recover.py      # Layer-streamed <4 GB VRAM E2E KL + Trust-Region SD-PV engine
│   ├── build_diverse_cal.py      # Disjoint 96-chunk diverse calibration builder
│   ├── eval_qwen4_subbit.py      # Zero-extra-disk Unix-socket bridge into llama.cpp
│   ├── gen_qwen4_compare.py      # 5-prompt deterministic pure-greedy generation harness
│   └── bench_* / run_olmoe_*     # GPT-2 124M, Llama-3.2-3B, and OLMoE-1B-7B benchmarks
└── results/
    ├── qwen4_35b_rd_curve.json   # Complete Qwen4-35B-A3B zero-backprop & recovery ledger
    ├── qwen4_greedy_gen_compare.json # Verbatim 5-prompt pure-greedy transcripts across models
    └── olmoe_* / llama3b_* / gpt2_*  # Cross-scale JSON measurements
```

## Reproducing the Figures & Manuscript

```bash
python paper/generate_figures.py
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

## Citation

```bibtex
@misc{louderback2026subbit,
  author       = {Louderback, Ethan},
  title        = {{Sub-Bit and Near-1-Bit Quantization of 35B Mixture-of-Experts Language Models on a Single Consumer GPU via 24-Dimensional Algebraic Lattices, Variance-Preserving Rescaling, and Trust-Region Discrete PV-Tuning}},
  month        = dec,
  year         = 2026,
  publisher    = {Zenodo},
  version      = {1.0.0},
  doi          = {10.5281/zenodo.25819128},
  url          = {https://doi.org/10.5281/zenodo.25819128}
}
```
