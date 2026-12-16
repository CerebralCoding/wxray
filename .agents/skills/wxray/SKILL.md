---
name: wxray
description: >-
  Profile neural network checkpoints (.safetensors, MLX quantized directories, .gguf) for
  GPU/SIMD-viable lossless weight compression, benchmark multi-chunk SIMD pre-filters and codecs,
  simulate bit-exact pipeline framing and worst-case tail bounds, and synthesize or verify ARM64 NEON
  and Metal unpack kernels with wxray. Use this skill whenever asked to inspect weight entropy,
  dead codepoints, scale/weight coupling, SSD expert-streaming compression, or lossless codecs.
---

# `wxray` Skill & Runbook

Always invoke the native `wxray` CLI (`.venv/bin/wxray` inside the repository or `wxray` on `PATH`) rather
than loading checkpoint shards into Python/NumPy/PyTorch. `wxray` uses zero-copy `mmap` with
`POSIX_MADV_DONTNEED` 16 KB page eviction so multi-hundred-GB checkpoints scan rapidly under `< 2 GB` RAM.

### Global CLI & Reporting Conventions
* **Always report Whole-Model Required RAM (`BEFORE -> AFTER`):** Users care about how much total RAM/VRAM or SSD capacity the entire model requires (e.g., `55.56 GB -> 38.72 GB, -16.84 GB / -30.3% RAM`), never just a compression ratio or percentage on a small sub-slice of weights (like `7x` on a `5%` scale tensor). Every `wxray scan`, `sim`, and `verify-kernel` output includes `[WHOLE-MODEL REQUIRED RAM SUMMARY (BEFORE -> AFTER)]`; always lead your summary with whole-model `BEFORE -> AFTER` bytes/GB!
* **Full-Resolution (`BF16` / `FP32`) vs. Quantized (`MXFP4` / `Q4` / `FP8`):**
  * On **full-resolution `BF16` / `FP32` checkpoints**, mantissa bits are near-uniform noise while the **8-bit exponent (`bits[14:7]` in `BF16`, `bits[30:23]` in `FP32`)** carries only `~2.2–2.8 bits` of entropy. Separating the 8-bit exponent (`field_split` in `P7`, or `bf16_exponent_split` / `fp32_exponent_split` + `lut_oob(3b)` in `wxray sim`) shrinks whole-model `BF16` RAM by **`~30–35%` losslessly (`16.0 -> ~10.6–11.3 bpw`)**!
  * On **quantized `MXFP4` / `NVFP4` / `Q4` checkpoints**, `E8M0` / `FP8` / `BF16` scales and unquantized `BF16` embeddings/unembeds yield **`~9–22%` additional whole-model lossless RAM reduction** on top of quantization (and up to `~20–25%` when 4-bit `E2M1` blocks are scale-crushed via `bimodal_fp4_block32`).
* **Common flags on `scan`, `inspect`, `codecs`, and `sim`:** `--full` (exact sweep across all shards instead of stratified `--sample`), `--format xray|json` (`-f`), and `--output <file>` (`-o`).
* **Pattern matching (`--match` / `-m` and `target_match`):** `wxray` automatically strips `model.`, `model.llm.`, `model.language_model.`, `language_model.model.`, and `transformer.` prefixes for canonical group patterns while matching raw tensor names too. Both `--match "layers.*.experts.*.{gate,up,down}_proj.scales"` and `--match "model.layers.0.*.w1.scales"` work out of the box.

---

## 4-Step Workflow (`scan` -> `inspect` & `codecs` -> `sim` -> `verify-kernel`)

### Step 1: Global Checkpoint Triage
Run `wxray scan` (or [triage_checkpoint.sh](./scripts/triage_checkpoint.sh)) to compute whole-model `BEFORE -> AFTER` RAM, rank equivalence groups by lossless byte savings, inspect `128B` / `16KB` page alignment slack, and spot `ANOMALY_LAYERS`:

```bash
wxray scan <checkpoint_path> --sample -f xray -o scan.xray.md
```

* For small checkpoints (`< 2 GB`) or final accounting, pass `--full` directly (`wxray scan <ckpt> --full -f json -o scan.json`).

### Step 2: Deep Probe & Off-the-Shelf Codec Tomography
Drill into the highest-savings equivalence groups:

```bash
# Statistical probes P1-P6 (couple weights with scales for P5 bimodal 4-bit E2M1 block analysis):
wxray inspect <checkpoint_path> \
  -m "layers.*.experts.*.scales" \
  --probes P1,P2,P3,P4,P5,P6 \
  --couple-weights "layers.*.experts.*.weight" --full

# 4D Chunk x SIMD Pre-Filter x Codec x Shared Dictionary benchmark (P7, reports both 1T and 4T NetIO;
# defaults to --sample; add --full on small < 2 GB checkpoints):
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

### Step 3: Bit-Exact Framing & Tail Simulation (`wxray sim`)
Validate exact compressed byte counts, alignment padding, worst-expert sidecar high-water marks, and full round-trip hardware SHA-256 parity before writing C++/NEON or Metal code:

```bash
wxray sim <checkpoint_path> candidate_pipeline.json --full --verify-sha256
```

Starter templates (full schema in [dsl_and_abi_reference.md](./references/dsl_and_abi_reference.md)):
* **Full-Resolution `BF16` (8-bit Exponent Split + 3-bit OOB LUT -> `~11.1–11.4 bpw`, `-30%` whole-model RAM)**: [bf16_full_res_exponent_lut3.json](./examples/bf16_full_res_exponent_lut3.json) & [bf16_exp_lut3_neon.cpp](./examples/bf16_exp_lut3_neon.cpp)
* **1-bit OOB LUT + `ColMode`** (when post-`ColMode` `k=2` `eps_mean < 1%` -> `~1.05–1.25 bpw`!): [e8m0_col_consensus_lut1.json](./examples/e8m0_col_consensus_lut1.json)
* **2-bit OOB LUT + `ColMode`** (`~2.01 bpw`): [e8m0_col_consensus_lut2.json](./examples/e8m0_col_consensus_lut2.json)
* **Bimodal 3b/4b `FP4 E2M1` Block-32** (`max_top_outliers: 0..3`): [mxfp4_bimodal_fp4_weights.json](./examples/mxfp4_bimodal_fp4_weights.json)
* **Tiled Patched FoR (`PFOR`)**: [tiled_pfor128.json](./examples/tiled_pfor128.json)

### Step 4: Verify Custom ARM64 NEON / Metal Kernels (`wxray verify-kernel`)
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
