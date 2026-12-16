---
name: wxray
description: >-
  Profile neural network checkpoints (.safetensors, MLX quantized directories, .gguf) for
  GPU/SIMD-viable lossless weight compression, run high-compression quantization suitability
  diagnostics (STQ Hadamard+Trellis, GSQ non-uniform scalar, AWQ/GPTQ channel scaling, SVDQuant
  low-rank) and RCO target-RAM mixed-precision planning (wxray advise), benchmark multi-chunk
  SIMD pre-filters and codecs, simulate bit-exact pipeline framing, and verify ARM64 NEON and
  Metal unpack kernels. Use this skill whenever asked to inspect weight entropy, dead codepoints,
  ternary/2-bit packing, quantization suitability, target-RAM fitting, or lossless codecs.
---

# `wxray` Skill & Runbook

Always invoke the native `wxray` CLI (`.venv/bin/wxray` inside the repository or `wxray` on `PATH`) rather
than loading checkpoint shards into Python/NumPy/PyTorch. `wxray` uses zero-copy `mmap` with
`POSIX_MADV_DONTNEED` 16 KB page eviction so multi-hundred-GB checkpoints scan rapidly under `< 2 GB` RAM.

### Global CLI & Reporting Conventions
* **Always report Whole-Model Required RAM (`BEFORE -> AFTER`):** Users care about how much total RAM/VRAM or SSD capacity the entire model requires (e.g., `55.56 GB -> 38.72 GB, -16.84 GB / -30.3% RAM`), never just a compression ratio or percentage on a small sub-slice of weights (like `7x` on a `5%` scale tensor). Every `wxray scan`, `advise`, `sim`, and `verify-kernel` output includes whole-model `BEFORE -> AFTER` RAM; always lead your summary with whole-model `BEFORE -> AFTER` bytes/GB!
* **Full-Resolution (`BF16` / `FP32`) vs. Quantized (`MXFP4` / `Q4` / `FP8` / `2-bit Ternary`):**
  * On **full-resolution `BF16` / `FP32` checkpoints**, mantissa bits are near-uniform noise while the **8-bit exponent (`bits[14:7]` in `BF16`, `bits[30:23]` in `FP32`)** carries only `~2.55–2.67 bits` of entropy (within `0.09 bpw` of the Gaussian dyadic Shannon floor). Separating the 8-bit exponent (`field_split` in `P7`, or `bf16_exponent_split` / `fp32_exponent_split` + `lut_oob(3b)` in `wxray sim`) shrinks whole-model `BF16` RAM by **`~30–35%` losslessly (`16.0 -> ~10.6–11.3 bpw`)**!
  * On **2-bit ternary checkpoints (`uint2` in MLX/BitNet safetensors or `TQ2_0` in GGUF)** where `<= 3` of `4` 2-bit codepoints are active, base-243 5-trits-per-byte packing (`trit_pack5` / `trit_huf0`) shrinks ternary weights by **`20.0%` to `25%+` losslessly (`2.00 -> 1.60 bpw`)**!
  * On **quantized `MXFP4` / `NVFP4` / `Q4` checkpoints**, `E8M0` / `FP8` / `BF16` scales and unquantized `BF16` embeddings/unembeds yield **`~9–22%` additional whole-model lossless RAM reduction** on top of quantization (and up to `~20–25%` when 4-bit `E2M1` blocks are scale-crushed via `bimodal_fp4_block32`).
* **Common flags on `scan`, `advise`, `inspect`, `codecs`, and `sim`:** `--full` (exact sweep across all shards instead of stratified `--sample`), `--format xray|json` (`-f`), and `--output <file>` (`-o`).
* **Pattern matching (`--match` / `-m` and `target_match`):** `wxray` automatically strips `model.`, `model.llm.`, `model.language_model.`, `language_model.model.`, and `transformer.` prefixes for canonical group patterns while matching raw tensor names too. Both `--match "layers.*.experts.*.{gate,up,down}_proj.scales"` and `--match "model.layers.0.*.w1.scales"` work out of the box.

---

## 5-Step Workflow (`scan` -> `advise` -> `inspect` & `codecs` -> `sim` -> `verify-kernel`)

### Step 1: Global Checkpoint Triage
Run `wxray scan` (or [triage_checkpoint.sh](./scripts/triage_checkpoint.sh)) to compute whole-model `BEFORE -> AFTER` RAM, rank equivalence groups by lossless byte savings, inspect `128B` / `16KB` page alignment slack, and spot `ANOMALY_LAYERS`:

```bash
wxray scan <checkpoint_path> --sample -f xray -o scan.xray.md
```

* For small checkpoints (`< 2 GB`) or final accounting, pass `--full` directly (`wxray scan <ckpt> --full -f json -o scan.json`).

### Step 2: High-Compression Quantization Suitability & RCO Target-RAM Planner (`wxray advise`)
When a user asks which quantization family (`STQ` Hadamard+Trellis, `GSQ` non-uniform scalar, `AWQ`/`GPTQ` channel scaling, `SVDQuant` low-rank, or `Q6`/`Q8`) fits a checkpoint's weights—or how to fit a model into a specific device RAM budget (`16 GB`, `24 GB`, `32 GB`, `48 GB`) with KV-cache headroom—run `wxray advise`:

```bash
wxray advise <checkpoint_path> --target-ram-gb 16 --kv-reserve-gb 2.5 -f xray -o advise.xray.md
```

* Splits boundary layers (`L0`, `L_max`), recurrent/looped layers, and interior FFN sponges automatically, runs Probe `P8`, and solves the Pareto-optimal RCO mixed-precision + lossless plan.

### Step 3: Deep Probe & Off-the-Shelf Codec Tomography
Drill into the highest-savings equivalence groups:

```bash
# Statistical probes P1-P6 & P8 (add P8 on floating-point groups for STQ/GSQ/AWQ/SVDQuant diagnostics;
# pass --allow-permutations to measure zero-cost scale column permutation savings in P5):
wxray inspect <checkpoint_path> \
  -m "layers.*.experts.*.scales" \
  --probes P1,P2,P3,P4,P5,P6 \
  --couple-weights "layers.*.experts.*.weight" --allow-permutations --full

# 4D Chunk x SIMD Pre-Filter x Codec x Shared Dictionary benchmark (P7, reports both 1T and 4T NetIO;
# defaults to --sample; add --full on small < 2 GB checkpoints; auto-includes trit_pack5/trit_huf0 on uint2/TQ2_0):
wxray codecs <checkpoint_path> \
  -m "layers.*.experts.*.scales" \
  --chunks 4k,16k,expert,layer \
  --filters raw,field_split,byte_shuffle,bitshuffle,col_xor \
  --codecs lz4,lzbitmap,lzfse,huf0,turbopfor,zstd3,zstd19 \
  --with-dict none,layer_zdict,consensus_prefix,layer_shared_table \
  --disk-bw-gbps 7.5 --threads 1,4
```

**Outlier / Depth Anomaly Playbook (`ANOMALY_LAYERS: [...]`):**
* If `scan` or `inspect` flags `ANOMALY_LAYERS: [0]` (e.g., Layer 0 or final layer has 10–100x higher escape rate than interior layers), inspect them separately (`-m "layers.0.*.scales"` vs `-m "layers.[1-5].*.scales"`).
* Size static `sim` sidecar limits (`max_static_escape_buffer_bytes_per_expert`, `max_escape_rate_p99`) to the worst outlier expert, and include a per-tensor 1-byte header fallback mode (e.g., raw passthrough or 2-bit/4-bit fallback) in custom kernels so interior layers stay maximally compressed while outlier layers stay fast and bit-exact.

**Finished-Quant Bitstream Audit & Sparse Lookup Table (`Engram` / Embedding) Latency Playbook:**
* **Entropy saturation check on custom quantized bitstreams (e.g., `U16` STQ `.trellis` / `.trellis_pm`):** An optimal fixed-rate trellis/lattice stream exhibits `H0 >= 15.99 / 16.00 bits`, `65,536 / 65,536` active `U16` codes, flat bitplanes $P(b_k=1) \approx 0.50$, and `1.000x` across all `P7` codecs. Look instead for untouched companion tables (`FP8`/`E8M0` `engram.embed`, `BF16` vision/MTP/routers, or `FP16`/`BF16` scales).
* **Dense GEMM vs. Sparse Row-Gather Read Amplification:** Multi-KB (`16 KB` / `expert`) `Zstd` or `HUF0` chunks are ideal for dense GEMM weights/experts (streamed end-to-end per token), **but never put `16 KB+` multi-row LZ/Zstd chunks on sparse hash/token lookup tables** (`engram.embed`, `embed_tokens`, `per_layer_embed`): random row gathers suffer `64x+` read/decompress amplification during prompt prefill! Instead, use **per-row (`256 B`) coding** (fixed-slot bit-stripping + `3-bit` scale LUT, or per-row global-shared-table `4-way rANS`/`Huffman`—`< 0.08%` decode latency hit; see [engram_fp8_per_row_latency_bench.cpp](./examples/engram_fp8_per_row_latency_bench.cpp)).

### Step 4: Bit-Exact Framing & Tail Simulation (`wxray sim`)
Validate exact compressed byte counts, alignment padding, worst-expert sidecar high-water marks, and full round-trip hardware SHA-256 parity before writing C++/NEON or Metal code:

```bash
wxray sim <checkpoint_path> candidate_pipeline.json --full --verify-sha256
```

Starter templates (full schema in [dsl_and_abi_reference.md](./references/dsl_and_abi_reference.md)):
* **Full-Resolution `BF16` (8-bit Exponent Split + 3-bit OOB LUT -> `~11.1–11.4 bpw`, `-30%` whole-model RAM)**: [bf16_full_res_exponent_lut3.json](./examples/bf16_full_res_exponent_lut3.json) & [bf16_exp_lut3_neon.cpp](./examples/bf16_exp_lut3_neon.cpp)
* **2-Bit Ternary `trit_pack5` (5 trits/byte base-243 LUT -> `1.60 bpw`, `-20%` lossless on ternary weights)**: [ternary_2bit_trit_pack5.json](./examples/ternary_2bit_trit_pack5.json)
* **1-bit OOB LUT + `ColMode`** (when post-`ColMode` `k=2` `eps_mean < 1%` -> `~1.05–1.25 bpw`!): [e8m0_col_consensus_lut1.json](./examples/e8m0_col_consensus_lut1.json)
* **2-bit OOB LUT + `ColMode`** (`~2.01 bpw`): [e8m0_col_consensus_lut2.json](./examples/e8m0_col_consensus_lut2.json)
* **Bimodal 3b/4b `FP4 E2M1` Block-32** (`max_top_outliers: 0..3`): [mxfp4_bimodal_fp4_weights.json](./examples/mxfp4_bimodal_fp4_weights.json)
* **Tiled Patched FoR (`PFOR`)**: [tiled_pfor128.json](./examples/tiled_pfor128.json)

### Step 5: Verify Custom ARM64 NEON / Metal Kernels (`wxray verify-kernel`)
When authoring custom C++20/NEON (`.cpp`) or Metal (`.metal`) pack/unpack kernels directly (exact C & Metal ABI contracts + NEON micro-architecture tips in [dsl_and_abi_reference.md](./references/dsl_and_abi_reference.md)), run **`wxray verify-kernel`** to execute all 4 gated stages in one command (Stage 1 Clang/Metal compile & ASM/AIR X-Ray $\rightarrow$ Stage 2 fork-isolated `PROT_NONE` guard-page outlier parity $\rightarrow$ Stage 3 warm/cold microbench $\rightarrow$ Stage 4 full-checkpoint SHA-256 gate):

```bash
# Verify a custom ARM64 NEON C++ pack+unpack kernel directly (no external LLM server or manifest required):
wxray verify-kernel <checkpoint_path> \
  -m "layers.*.experts.*.scales" \
  --cpp my_neon_codec.cpp \
  --shared-col-mode \
  --target-max-bpw 1.50 --min-gbps 15.0 \
  -o eval_neon

# Optional: also verify a paired .metal GPU compute unpack shader on Apple Silicon Metal:
wxray verify-kernel <checkpoint_path> \
  -m "layers.*.experts.*.scales" \
  --cpp my_neon_codec.cpp --metal my_metal_codec.metal \
  --shared-col-mode -o eval_metal
```

*(If running an automated multi-turn synthesis campaign against an external OpenAI-compatible LLM endpoint, use `wxray optimize-engine optimizer.json -o runs/r1`; see [optimizer_v2.json](./examples/optimizer_v2.json).)*
