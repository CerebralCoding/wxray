# `wxray` — Inference-Viable Lossless Weight Analysis, Codec Tomography & Kernel Synthesis Engine

`wxray` profiles neural network checkpoints (`.safetensors`, MLX quantized directories, and `.gguf`) for **GPU- and SIMD-viable lossless weight compression**, benchmarks multi-chunk pre-filters and off-the-shelf codecs against real hardware memory/SSD bandwidth, simulates bit-exact framing and worst-case outlier bounds, and verifies custom **ARM64 NEON** and **Apple Metal** unpack kernels.

Most compression reports quote ratios on isolated tensor slices without answering what actually matters for local and server inference:
1. **Whole-Model Required RAM (`BEFORE -> AFTER`):** How many gigabytes of total model RAM/VRAM or SSD footprint are saved across the *entire* checkpoint—without changing a single bit of model precision?
2. **Inference Viability (`GB/s` & `SIMD/GPU` Branchlessness):** Can the compressed representation be unpacked on-the-fly faster than NVMe SSD streaming (`7–14 GB/s`) or fused into CPU/GPU memory movement (`20–150+ GB/s`) without warp divergence or dynamic allocation?

Every `wxray scan`, `sim`, and `verify-kernel` report leads with **`[WHOLE-MODEL REQUIRED RAM SUMMARY (BEFORE -> AFTER)]`** and verifies **100% bit-exact SHA-256 parity**.

---

## Real-World Checkpoint Benchmarks (Apple M1 Ultra)

All reductions below are **100% lossless (bit-for-bit identical weights, verified via SHA-256)**:

| Model | Precision & Format | Raw Size (`BEFORE`) | In-RAM SIMD Lossless (`AFTER`) | Fast CPU/SSD Codec (`AFTER`) | Practical RAM Impact |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **`Qwen/Qwen3.8-27B`** | Full-Res `BF16` (18 shards, 64L hybrid attn) | **55.56 GB** | **38.72 GB** (`-16.84 GB` / **`-30.3%`**) | **36.90 GB** (`-18.67 GB` / **`-33.6%`**) | Fits full-precision `BF16` 27B inside a **48 GB** Mac/GPU with **zero precision loss** |
| **`Qwen3.8-27B-MLX-Serve-4bit`** | `4-bit` MLX (`U32` `group_size=64` + `BF16` scales/embeds) | **18.20 GB** | **16.62 GB** (`-1.57 GB` / **`-8.7%`**) | **15.45 GB** (`-2.74 GB` / **`-15.1%`**) | Lossy 4-bit already cut `55.6 -> 18.2 GB`; lossless cuts another **2.74 GB** to fit under **16 GB** |
| **`thinkingmachines/Inkling-2-Mini`** | Mixed `NVFP4` (L0–19) + `MXFP8` (L20–23) + `BF16` (26.4B, 128-expert looped MoE) | **19.53 GB** | **17.26 GB** (`-2.26 GB` / **`-11.6%`**) | **16.66 GB** (`-2.87 GB` / **`-14.7%`**) | Saves **2.26–2.87 GB** losslessly on top of `NVFP4`/`MXFP8` via scales + `BF16` embed/unembed/attn |
| **`mlx-community/gemma-4-e4b-it-bf16`** | Full-Res `BF16` (4 shards, 42L + per-layer embeds) | **15.99 GB** | **11.16 GB** (`-4.83 GB` / **`-30.2%`**) | **10.39 GB** (`-5.61 GB` / **`-35.0%`**) | Drops a 16 GB full-res `BF16` checkpoint to **10.4–11.2 GB**, freeing 5+ GB for KV cache |

### Hardware-Verified ARM64 NEON Unpack Throughput (`wxray verify-kernel`)

Verified through all 4 hardware gates (Clang ASM X-Ray, fork-isolated `PROT_NONE` guard-page bounds check, warm L2 & cold 256 MB DRAM ring benchmark exceeding M1 Ultra's 128 MB SLC, and full SHA-256 round-trip):

* **Full-Resolution `BF16` Planar 3-bit Exponent LUT ([bf16_exp_lut3_neon.cpp](.agents/skills/wxray/examples/bf16_exp_lut3_neon.cpp)):**
  * `Qwen3.8-27B` `layers.0.mlp.up_proj.weight` (`178.26 MB -> 125.71 MB`, **`11.28 bpw`** vs `16.0 bpw`): **`20.00 GB/s` warm / `19.82 GB/s` cold on 1 CPU core** (`~150+ GB/s` across 8 P-cores), bit-exact SHA-256.
  * `Gemma-4-E4B-IT` all 42 `q_proj.weight` tensors (`513.80 MB -> 368.96 MB`, **`11.49 bpw`**): **`22.31 GB/s` warm / `21.51 GB/s` cold on 1 CPU core**, bit-exact SHA-256.
* **`MXFP4` `E8M0` Block Scales (`ColMode + 1-bit/2-bit OOB LUT`):**
  * **`8.00 bpw -> 1.08–2.01 bpw` (`4.0x–7.4x`)** at **`33.2–44.7 GB/s` single-core NEON**.

---

## Full-Resolution (`BF16` / `FP32`) vs. Quantized (`4-bit` / `NVFP4` / `MXFP8`) Physics

`wxray` separates floating-point and block-quantized tensors into bitplanes and coupled streams to expose why full-resolution and quantized models compress differently:

1. **Full-Resolution `BF16` (`~30–35%` Whole-Model Lossless RAM Savings):**
   * In pretrained `BF16` weights (`Qwen3.8-27B`, `Gemma-4`), ~60,000 of the 65,536 16-bit codepoints are completely unused.
   * The 1 sign + 7 mantissa bits behave like near-uniform noise (`~7.97 bits`), so raw byte-oriented LZ4/Zstd on interleaved `BF16` bytes achieves `1.00x` (`0%` savings).
   * However, the **8-bit `BF16` exponent (`bits[14:7]`)** spans two byte boundaries in little-endian memory and carries only **`2.55–2.67 bits` of Shannon entropy**. Bit-shifting out the 8-bit exponent (`field_split` + dual-plane `huf0` or `bf16_exponent_split` + planar 3-bit NEON/Metal LUT) shrinks full-resolution `BF16` models by **30–35% losslessly**.
2. **Already-Quantized Checkpoints (`~9–22%` Additional Whole-Model Lossless RAM Savings):**
   * Standard affine `4-bit` quantized weights (`uint4`, `group_size=64`) carry `~3.71 / 4.00 bpw` of entropy (`< 7%` lossless headroom on the 4-bit nibbles themselves), whereas `MXFP4` power-of-two `E8M0` scales often crush 32-element `FP4 E2M1` blocks into inner magnitude bins (`bimodal_fp4_block32` saves `15–22%` on crushed 4-bit blocks).
   * Even when 4-bit weights are near-uniform, `wxray` uncovers gigabytes of lossless savings in the **20–30% of "quantized" checkpoints still stored in `BF16` or `FP8`** (`embed_tokens`, `lm_head`, linear-attention projections, `BF16` scales/biases with `0.82–0.95b` exponent entropy, and `FP8`/`E8M0` block scales with 212/256 dead codes).

---

## Installation

### Prerequisites
* **Python:** `>= 3.11`
* **C++20 Compiler & CMake:** Clang or GCC (`CMake >= 3.24`), `scikit-build-core`, `nanobind`
* **Native Codec Libraries:** `zstd` (`libzstd`) and `lz4` (`liblz4`)
* **macOS Apple Silicon Extras (automatically enabled on `arm64-apple-darwin`):**
  * Apple `libcompression` (`COMPRESSION_LZBITMAP`, `COMPRESSION_LZFSE`)
  * `Metal.framework` & Xcode Metal Toolchain (`xcodebuild -downloadComponent MetalToolchain`) for Stage-1 AIR static analysis and Stage-3/4 GPU compute verification

On macOS (Homebrew + `uv`):

```bash
brew install cmake zstd lz4
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev,proposals]"
```

Run the test suite (`77` unit, round-trip, regression, and NEON/Metal harness tests):

```bash
.venv/bin/pytest -q
.venv/bin/ruff check src tests
```

---

## 4-Step CLI Workflow

### 1. Global Checkpoint Triage (`wxray scan`)
Zero-copy `mmap` + `POSIX_MADV_DONTNEED` 16 KB page eviction scans 55+ GB multi-shard checkpoints in `< 30s` (`--sample`) under `< 2 GB` resident RAM, ranking every tensor equivalence group by lossless byte savings:

```bash
# Token-budgeted X-Ray digest (<= 2,500 tokens, ideal for humans & LLMs):
wxray scan /path/to/model --sample -f xray -o scan.xray.md

# Complete machine-readable JSON schema (pass --full for exhaustive shard sweep):
wxray scan /path/to/model --full -f json -o scan.json
```

### 2. Deep Statistical Probes & 4D Codec Tomography (`wxray inspect` & `wxray codecs`)
* **Probes `P1–P6` (`wxray inspect`):**
  * `P1`: Bitplane bias $P(b_k=1)$, mutual information $I(b_i; b_j)$, run lengths, and IEEE `sign` / `exponent` / `mantissa` field entropies.
  * `P2`: Active codebook support (`p50`/`p99`/`max`), dead codepoints, unused `-0.0` (`0x8` in `FP4 E2M1`), and `128B` / `16KB` VM page alignment slack.
  * `P3`: Fixed-stride $k$-bit LUT (`1b..4b`) out-of-band vs. in-band sentinel escape curves and `SIMD32` warp divergence rates.
  * `P4`: 2D spatial/channel conditioning (`-RowMode`, `-ColMode`, rank-1 residual, zigzag deltas) and tiled Patched Frame-of-Reference (`FoR` / `PFOR`).
  * `P5`: Scale-coupled `FP4 E2M1` / `UINT4` block analysis ($H(W|S)$, scale-crushed blocks, bimodal 3b/4b coding, 2:4 sparsity).
  * `P6`: Cross-expert MoE consensus (`LayerColMode`, 2D median expert, sibling `gate`/`up` coupling, and depth `ANOMALY_LAYERS`).
* **Probe `P7` (`wxray codecs`):** 4D `ChunkSize` (`4k`, `16k`, `expert`, `layer`) $\times$ `SIMD Pre-Filter` (`raw`, `field_split`, `byte_shuffle`, `bitshuffle`, `col_xor`, `col_delta`) $\times$ `Codec` (`lz4`, `lzbitmap`, `lzfse`, dual-plane `huf0`, clean-room NEON `turbopfor`, `zstd1..19`) $\times$ `Shared Context` (`none`, `layer_zdict`, `consensus_prefix`, `layer_shared_table`), reporting 1-thread and 4-thread `NetIO GB/s` against SSD bandwidth:

```bash
wxray inspect /path/to/model -m "layers.*.mlp.*" --probes P1,P2,P3,P4,P5,P6
wxray codecs /path/to/model -m "layers.*.mlp.*" \
  --chunks 16k,expert \
  --filters raw,field_split,bitshuffle,col_xor \
  --codecs lz4,lzbitmap,huf0,turbopfor,zstd3,zstd19 \
  --disk-bw-gbps 7.5
```

### 3. Bit-Exact Framing & Static Sidecar Simulation (`wxray sim`)
Simulates declarative JSON compression pipelines (see [.agents/skills/wxray/examples/](.agents/skills/wxray/examples/)) across every tensor to verify alignment padding, worst-expert static escape buffer high-water marks, whole-model `BEFORE -> AFTER` RAM, and full SHA-256 round-trip parity before writing kernel code:

```bash
wxray sim /path/to/bf16_model .agents/skills/wxray/examples/bf16_full_res_exponent_lut3.json --full --verify-sha256
```

### 4. 4-Stage Hardware Kernel Verifier & Synthesis (`wxray verify-kernel` & `wxray optimize-engine`)
Compiles and verifies custom C++20/ARM64 NEON (`.cpp`) and Apple Metal (`.metal`) unpack kernels through four strict hardware gates:
1. **Stage 1 (Static ASM / Metal AIR X-Ray):** Compiles with `clang++ -O3 -mcpu=native` / `xcrun metal` and inspects vector instructions (`tbl`, `ld1`, `bsl`), stack spills, and loop branches.
2. **Stage 2 (Adversarial `PROT_NONE` Guard-Page Parity):** Fork-isolates execution and places both `packed_in` (read-only) and `raw_out` flush against `PROT_NONE` VM guard pages on worst-case outlier tensors to catch 1-byte SIMD tail overruns immediately.
3. **Stage 3 (Warm L2 & Cold 256 MB DRAM Ring Microbenchmark):** Measures P-core pinned warm cache and cold DRAM unpack throughput (`GB/s` and `us/tensor`).
4. **Stage 4 (Full-Group Hardware SHA-256 Gate):** Streams every tensor in the target group through pack $\rightarrow$ unpack and verifies bit-exact SHA-256 equality.

```bash
wxray verify-kernel /path/to/bf16_model \
  -m "layers.*.self_attn.q_proj.weight" \
  --cpp .agents/skills/wxray/examples/bf16_exp_lut3_neon.cpp \
  --no-shared-col-mode \
  --target-max-bpw 12.0 --min-gbps 15.0 \
  -o eval_bf16_neon
```

---

## Repository Layout

* [`csrc/`](csrc/) — Native C++20 / ARM64 NEON / Objective-C++ Metal core (`_wxray_core`):
  * [`csrc/core/`](csrc/core/) — Zero-copy `MmapArena` with `POSIX_MADV_DONTNEED`, P-core `QoS` thread pool, streaming SHA-256.
  * [`csrc/probes/`](csrc/probes/) — Vectorized probes `P1–P6` and `P7` multi-chunk pre-filter/codec engine (including dual-plane `huf0` and clean-room BSD/MIT `p4_neon`).
  * [`csrc/sim/`](csrc/sim/) — Bit-exact framing, `bf16_exponent_split` / `fp32_exponent_split`, `lut_oob`, `bimodal_fp4_block32`, and `pfor_tiled` simulator.
  * [`csrc/harness/`](csrc/harness/) — Fork-isolated `PROT_NONE` ARM64 NEON and Apple Metal compute verification & benchmarking runners.
* [`src/weight_xray/`](src/weight_xray/) — Multi-format catalog reader (`.safetensors`, MLX, `.gguf`), diagnostics heuristics, token-budgeted X-Ray & JSON renderers, CLI, and multi-turn `optimize-engine`.
* [`.agents/skills/wxray/`](.agents/skills/wxray/) — Turnkey agent skill (`SKILL.md`, DSL/ABI reference, triage script, and ready-to-run JSON + NEON C++ examples).
* [`weight_xray_specification.md`](weight_xray_specification.md) — Complete mathematical and systems architecture specification.
* [`tests/`](tests/) — End-to-end automated test suite across `.safetensors`, MLX `U32` quantized checkpoints, `.gguf` blocks, simulator pipelines, and NEON/Metal hardware verification.

## License

Released under the [MIT License](LICENSE). All bundled native pre-filters and clean-room `p4_neon` Patched Frame-of-Reference codecs are MIT/BSD-compatible (no GPL dependencies).
