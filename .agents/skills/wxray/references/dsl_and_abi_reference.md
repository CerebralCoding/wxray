# `wxray` Simulator DSL, Native Kernel ABIs & NEON/Metal Optimization Reference

## 1. Signal-to-Pipeline Mapping Table

| `inspect` / `codecs` Signal | Root Redundancy | Recommended `wxray sim` & Kernel Strategy |
| :--- | :--- | :--- |
| Post-`LayerColMode` `k=2 (1b OOB)` `eps_mean < 1.5%` | Residual `scale - col_mode[c]` sits 98.5%+ inside 2 bins (`{0, +1}` or `{0, -1}`) | **`1-bit OOB LUT`** (`sub_shared_col_mode` $\rightarrow$ `lut_oob(index_bits: 1, table_entries: 2)` $\rightarrow$ `~1.05–1.35 bpw`) |
| `Active codes p99 <= 12`, post-`ColMode` `k=4 (2b OOB)` `eps_mean < 0.5%` | Skewed `E8M0` scale distribution + shared column activation spikes | **`2-bit OOB LUT`** (`sub_shared_col_mode` $\rightarrow$ `lut_oob(index_bits: 2, table_entries: 4)` $\rightarrow$ `~2.01 bpw`) |
| `ANOMALY_LAYERS: [0]` (`Layer 0` has high escapes while `Layers 1..L-1` have `< 0.5%`) | Input/first-layer scale dynamic range wider than interior layers | Tensor-header mode byte in custom kernel: `Mode 1` (`1b` LUT) or `Mode 2` (`2b` LUT) on interior tensors, `Mode 0` (raw/4-bit fallback) when a tensor's packed size >= raw |
| `P5` `Crushed(0 top-bin) > 30%`, `Dead codes: 0x8` on `fp4_e2m1` | Block-32 `E8M0` scale step crushes 30+ weights into inner `E2M1` bins (`b2 == 0`) | `bimodal_fp4_block32` (`max_top_outliers: 0, 1, 2,` or `3`) $\rightarrow$ `align_pad(128)` |
| `uint2` / `gguf_tq2_0` with `active_per_tensor_max <= 3` (`3/4` 2-bit codes used) | Ternary `{-1, 0, +1}` stored in 2-bit crumbs wastes 25% of codepoints (`3^5 = 243 <= 256`) | **`trit_pack5`** (`20` 2-bit trits = `5B` $\rightarrow$ `4` base-243 bytes = `1.60 bpw`, **`-20%` lossless**; or `trit_huf0` in `P7` for **`-25%+`** on sparse ternary) |
| `P8` `kurt_raw >= 4.5` or `mu_raw >= 20` with `mu_wht64 << mu_raw` | Coherent heavy-tailed weight spikes (`embed_tokens`, `out_proj`, `o_proj`) | **`STQ` / `SpinQuant` / `EXL3`** (Block-64 Walsh-Hadamard rotation + Trellis or `>= 4b` RCO protection) |
| `P8` `kurt_raw ~ 3.1–3.4`, `col_max/med < 2.0`, `STQ - GSQ < 0.25 dB` | Already incoherent Gaussian bulk (`~60%` interior FFN/MLP weights) | **`GSQ` Non-Uniform Scalar** (matches Hadamard SQNR at `3b`/`4b` with **zero runtime WHT cost**) |
| `P8` `col_max/med >= 2.2` or `AWQ - RTN >= 0.4 dB` | Strong input-channel norm asymmetry (`lm_head`, `q_proj`, `in_proj_z`) | **`AWQ` per-channel scaling / `GPTQ-actorder`** (plus `--allow-permutations` in `P5` for lossless scale sorting) |
| `P8` `svd_top32_energy_pct >= 32%` and `SVD32 - GSQ > 0.55 dB` | Genuine low-rank spectral bottleneck after Marchenko-Pastur debiasing | **`SVDQuant`** (`rank-32 BF16` low-rank branch + `2b/4b GSQ` residual) |
| Sparse lookup table (`engram.embed`, `embed_tokens`) in `FP8 + E8M0` (`P(bit6=1) > 0.98`, `active E8M0 <= 8`) | Block-32 `E8M0` normalization pins `FP8` `bit 6 = 1` (`H0 ~ 6.5 bpw`) and uses `<= 8` scale exponents (`H0 < 1.0 bpw`) | **Per-row (`256 B`) lossless coding** (`7b` bit-strip + `bit6=0` patch + `3b` scale LUT, or global-shared-table `4-way rANS`/`HUF0`, `< 0.08%` decode hit; avoid `16 KB` Zstd `64x` prefill read amplification) |
| Custom quantized `U16`/`U32` stream with `H0 >= 15.99/16.0`, `65536/65536` codes, `P7 = 1.000x` | Bitstream is already entropy-saturated (e.g., Sushi `STQ` `.trellis_pm`) | Keep raw aligned passthrough on trellis stream; target unquantized companion tables (`Engram`, scales, vision/MTP `BF16`) |
| `TurboPFor` within `3%` of `zstd19` | Tight local dynamic range per tile with 1–2 outlier spikes | `pfor_tiled` (`tile_elements: 128`, `max_exceptions: 2`) $\rightarrow$ `align_pad(64)` |
| `bitshuffle + lzbitmap` or `turbopfor` `NetIO > Disk BW` (1T or 4T) | Immediate zero-kernel SSD/mmap acceleration | Ship Apple `libcompression` (`COMPRESSION_LZBITMAP`) or SIMD `p4_neon` with zero custom GPU shader |

---

## 2. `wxray sim` JSON Pipeline Specification

```json
{
  "name": "e8m0_col_consensus_lut1_oob",
  "target_match": "layers.*.mlp.experts.*.{gate,up,down}_proj.scales",
  "scope": "per_expert",
  "shared_scope_context": {
    "type": "per_layer_role_col_mode",
    "max_bytes_per_layer": 768
  },
  "pipeline": [
    { "op": "sub_shared_col_mode", "wrap": "uint8" },
    {
      "op": "lut_oob",
      "index_bits": 1,
      "table_entries": 2,
      "escape_record": {
        "index_type": "uint16",
        "value_type": "uint8",
        "packing": "soa_aligned_16b"
      },
      "subtile_elements": 65536
    },
    { "op": "align_pad", "boundary_bytes": 128 }
  ],
  "constraints": {
    "max_escape_rate_p99": 0.02,
    "max_static_escape_buffer_bytes_per_expert": 8192,
    "require_bit_exact_sha256": true
  }
}
```

### Valid Field Values
* **`scope`**: `"per_expert"` (aggregates sibling roles per `(layer, expert)` for `max_static_escape_buffer_bytes_per_expert`) or `"per_tensor"`.
* **`shared_scope_context.type`**: `"none"`, `"per_layer_role_col_mode"` (1D `col_mode[c]` per `(layer, role)`), or `"per_layer_role_consensus_2d"`.
* **Pre-conditioning ops**: `bf16_exponent_split` (extracts 8-bit `BF16` exponent `(u16 >> 7) & 0xFF` for encoding while preserving `{sign:1, mant:7}` raw), `fp32_exponent_split` (extracts 8-bit `FP32` exponent `(u32 >> 23) & 0xFF` while preserving 24-bit `{sign, mant}` raw), `sub_shared_col_mode`, `xor_shared_col_mode`, `sub_shared_consensus_2d`, `row_delta`, `col_delta`.
* **Terminal encoding ops** (pick one):
  * `lut_oob`: `index_bits` (`1`, `2`, `3`, or `4`), `table_entries` (`2..16`), `subtile_elements` (default `65536`), `escape_record.packing` (`"soa_aligned_16b"`, `"aos_packed"`, or `"simd32_bitmask"`).
  * `lut_inband`: `index_bits` (`1..4`), reserves `2^k - 1` as inline escape sentinel followed by 8-bit literal.
  * `pfor_tiled`: `tile_elements` (`16..1024`, default `128`), `max_exceptions` (`0..8`, default `2`).
  * `bimodal_fp4_block32`: `max_top_outliers` (`0`, `1`, `2`, or `3`; uses `0`, `1`, or `2` count bits respectively + `96`-bit narrowed `{b3,b1,b0}` stream + `c * 5`-bit top-bin lane indices). *Tip:* Always sweep `max_top_outliers` across `0`, `1`, and `2` in `wxray sim`—`1` saves 1 count bit per block (`0.03125 bpw`) over `2` and often wins when `P(b2=1) <= 2%`.
  * `trit_pack5`: Lossless 5-trits-per-byte base-243 encoder for 2-bit ternary streams (`uint2` / `gguf_tq2_0`). Automatically discovers the `<= 3` active 2-bit codepoints per tensor (`{s0, s1, s2}` stored in a 4-byte `{mode=1, s0, s1, s2}` header, packing every 5 raw bytes = 20 trits into 4 base-243 bytes = `1.60 bpw`, `-20%` RAM) and falls back losslessly to `{mode=0}` raw passthrough if all 4 codepoints appear.
* **Framing op**: `align_pad` (`boundary_bytes`: `16`, `64`, `128`, or `16384`).

---

## 3. Native Kernel ABIs (`wxray verify-kernel` & `wxray optimize-engine`)

### Target A: ARM64 NEON Shared Library (`--cpp my_kernel.cpp`)
Compiled with `clang++ -std=c++20 -O3 -mcpu=native -dynamiclib`. Must export both `extern "C"` functions:

```cpp
extern "C" size_t wxray_pack_expert(
    const uint8_t* raw_in,
    size_t num_elems,
    uint32_t rows,
    uint32_t cols,
    const uint8_t* shared_ctx,   // length == cols when --shared-col-mode is enabled, else nullptr
    size_t shared_ctx_bytes,
    uint8_t* packed_out,
    size_t packed_cap);          // returns exact packed byte length (0 on error)

extern "C" void wxray_unpack_expert_neon(
    const uint8_t* __restrict packed_in,
    size_t packed_bytes,
    const uint8_t* __restrict shared_ctx, // length == cols bytes when non-null (amortized into EFFECTIVE bpw)
    uint8_t* __restrict raw_out,          // exact size rows*cols; flush against a PROT_NONE guard page!
    uint32_t rows,
    uint32_t cols);
```

### High-Throughput ARM64 NEON Design Guidelines
1. **Guard-Page Tail Safety (`PROT_NONE`):** Stage 2 places both `packed_in` and `raw_out` flush against `PROT_NONE` pages. Every NEON loop (`i + 64 <= num_elems` or `i + 32 <= num_elems`) **must** stop before `num_elems` and handle trailing elements safely without over-reading `packed_in` or over-writing `raw_out`.
2. **Avoid Per-Tile Data-Dependent Branches:** Do **not** put `if (tile_mode == ...)` inside a 32-byte or 64-byte inner loop—branch mispredictions drop M-series single-core throughput below `10 GB/s`. Instead, select **one tensor-wide mode in the 16-byte packet header** (e.g., `mode=1` branchless 1-bit stream, `mode=2` branchless 2-bit stream, `mode=0` raw `memcpy` fallback), run the entire dense NEON fast path across `num_elems` with zero data-dependent branches, apply sparse `(uint16 local_idx, uint8 val)` escape scatters, and fuse `+ shared_ctx[c]` (`vaddq_u8`) when `cols` divides `16`/`32`/`64`!
3. **Fast 1-Bit & 2-Bit NEON Unpack Idioms:**
   * **1-bit LUT (`lut0`, `lut1`):** Broadcast each packed byte across an 8-lane vector, `vtstq_u8(bytes, bit_masks)` (where `bit_masks = {1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128}`), and `vbslq_u8(mask, vdupq_n_u8(lut1), vdupq_n_u8(lut0))` — 100% branchless, `16` elements per `vbslq_u8` (`64` elements per 8-byte `uint64_t` load!).
   * **2-bit LUT (`lut[0..3]`):** Load 16 packed bytes (`64` elements), extract 4 streams (`pk & 3`, `(pk >> 2) & 3`, `(pk >> 4) & 3`, `pk >> 6`), map each with `vqtbl1q_u8(v_lut, ...)`, and interleave-store with `vst4q_u8(raw_out + i, lanes)` (or store planar layout arranged at pack time so `vst1q_u8` writes 4 contiguous 16B vectors without `vst4q_u8` permute latency — planar `vst1q_u8` is **1.5–2.2x faster** than `vst4q_u8`!).
   * **Tensor Size Calibration:** Small `8–16 KB` tensors hit `~18–30 GB/s` 1T due to function call & subtile header setup (`< 0.5 us` total!), whereas `256 KB–1 MB` tensors hit `35–55+ GB/s` 1T.

### Target B: Metal Compute Shader (`--metal my_kernel.metal`)
Paired with `wxray_pack_expert` in `--cpp`, the `.metal` file defines `wxray_unpack_expert_metal` (1 thread per output element `tid < p.num_elems`):

```metal
#include <metal_stdlib>
using namespace metal;

struct MetalUnpackParams {
    uint num_elems;
    uint rows;
    uint cols;
    uint packed_bytes;
};

kernel void wxray_unpack_expert_metal(
    device const uchar* packed_in [[buffer(0)]],
    device const uchar* shared_ctx [[buffer(1)]],
    device uchar* raw_out [[buffer(2)]],
    constant MetalUnpackParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]);
```
