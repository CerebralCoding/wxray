"""Zero-copy checkpoint readers (.safetensors, MLX quantized dirs, .gguf),
AST equivalence-class grouping, QuantGroup binding, and deterministic stratified sampling.
"""

from __future__ import annotations

import fnmatch
import json
import math
import re
import struct
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CACHELINE_BYTES = 128
APPLE_PAGE_BYTES = 16384

_PROJ_ROLES = {
    "gate_proj",
    "up_proj",
    "down_proj",
    "w1",
    "w2",
    "w3",
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "qkv_proj",
    "gate_up_proj",
    "fc1",
    "fc2",
}

_ROLE_GROUPS = (
    ({"gate_proj", "up_proj", "down_proj"}, "{gate,up,down}_proj"),
    ({"w1", "w2", "w3"}, "{w1,w2,w3}"),
    ({"q_proj", "k_proj", "v_proj"}, "{q,k,v}_proj"),
    ({"q_proj", "k_proj", "v_proj", "o_proj"}, "{q,k,v,o}_proj"),
)

# GGUF ggml_type table: id -> (name, block_elements, block_bytes, logical_dtype)
GGML_TYPES: dict[int, tuple[str, int, int, str]] = {
    0: ("F32", 1, 4, "fp32"),
    1: ("F16", 1, 2, "fp16"),
    2: ("Q4_0", 32, 18, "gguf_q4_0"),
    3: ("Q4_1", 32, 20, "gguf_q4_1"),
    6: ("Q5_0", 32, 22, "gguf_q5_0"),
    7: ("Q5_1", 32, 24, "gguf_q5_1"),
    8: ("Q8_0", 32, 34, "gguf_q8_0"),
    12: ("Q4_K", 256, 144, "gguf_q4_k"),
    14: ("Q6_K", 256, 210, "gguf_q6_k"),
    24: ("I8", 1, 1, "int8"),
    25: ("I16", 1, 2, "int16"),
    26: ("I32", 1, 4, "int32"),
    30: ("BF16", 1, 2, "bf16"),
    35: ("TQ2_0", 256, 66, "gguf_tq2_0"),
    39: ("MXFP4", 32, 17, "gguf_mxfp4"),
}


def align_slack(byte_len: int, boundary: int) -> int:
    rem = byte_len % boundary
    return 0 if rem == 0 else (boundary - rem)


def splitmix64(x: int) -> int:
    z = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def deterministic_choice(n: int, k: int, seed: int) -> list[int]:
    """Selects k deterministic indices from [0, n), always including index 0 when n > 0."""
    if n <= k:
        return list(range(n))
    scored = []
    for idx in range(1, n):
        scored.append((splitmix64((seed << 16) ^ idx), idx))
    scored.sort(key=lambda item: item[0])
    chosen = [0] + [idx for _, idx in scored[: max(0, k - 1)]]
    chosen.sort()
    return chosen


@dataclass
class TensorMeta:
    name: str
    canonical_name: str
    shard_path: str
    byte_offset: int
    byte_length: int
    raw_dtype: str
    logical_dtype: str
    shape: tuple[int, ...]
    rows: int
    cols: int
    layer_idx: int = -1
    expert_idx: int = -1
    proj_role: str = ""
    component: str = "weight"  # weight | scales | biases | super_scales | norm_or_other
    gguf_type_id: int = -1
    coupled_weight_name: str | None = None

    @property
    def num_logical_elements(self) -> int:
        if self.logical_dtype.startswith("gguf_"):
            return max(1, int(math.prod(self.shape))) if self.shape else max(1, self.byte_length)
        if self.logical_dtype == "uint2":
            return self.byte_length * 4
        if self.logical_dtype in ("fp4_e2m1", "int4", "uint4"):
            return self.byte_length * 2
        if self.logical_dtype in ("e8m0_u8", "uint8", "int8", "fp8_e4m3", "fp8_e5m2"):
            return self.byte_length
        if self.logical_dtype in ("bf16", "fp16", "int16", "uint16"):
            return self.byte_length // 2
        if self.logical_dtype in ("fp32", "int32", "uint32"):
            return self.byte_length // 4
        return self.byte_length


@dataclass
class EquivalenceGroup:
    pattern: str
    role: str  # quant_scale | quant_weight | quant_bias | dense_weight | norm_or_embed
    logical_dtype: str
    tensors: list[TensorMeta] = field(default_factory=list)
    coupled_weight_pattern: str | None = None
    quant_block_size: int = 32

    @property
    def tensor_count(self) -> int:
        return len(self.tensors)

    @property
    def total_bytes(self) -> int:
        return sum(t.byte_length for t in self.tensors)

    @property
    def shape_summary(self) -> str:
        shapes = sorted({t.shape for t in self.tensors}, reverse=True)
        if not shapes:
            return "[]"
        if len(shapes) == 1:
            return "[" + ", ".join(str(d) for d in shapes[0]) + "]"
        first = "[" + ", ".join(str(d) for d in shapes[0]) + "]"
        last = "[" + ", ".join(str(d) for d in shapes[-1]) + "]"
        return f"{first}..{last}"

    @property
    def cacheline_slack_bytes(self) -> int:
        return sum(align_slack(t.byte_length, CACHELINE_BYTES) for t in self.tensors)

    @property
    def page_16k_slack_bytes(self) -> int:
        return sum(align_slack(t.byte_length, APPLE_PAGE_BYTES) for t in self.tensors)

    @property
    def unaligned_16k_offset_count(self) -> int:
        return sum(1 for t in self.tensors if (t.byte_offset % APPLE_PAGE_BYTES) != 0)


@dataclass
class CheckpointCatalog:
    path: Path
    container: str  # safetensors | safetensors_mxfp4 | safetensors_mlx | gguf
    shards: list[Path]
    config: dict[str, Any]
    tensors: list[TensorMeta]
    tensor_by_name: dict[str, TensorMeta]
    groups: list[EquivalenceGroup]

    @property
    def total_bytes(self) -> int:
        return sum(t.byte_length for t in self.tensors)

    @property
    def cacheline_128b_waste(self) -> int:
        return sum(align_slack(t.byte_length, CACHELINE_BYTES) for t in self.tensors)

    @property
    def page_16k_waste(self) -> int:
        return sum(align_slack(t.byte_length, APPLE_PAGE_BYTES) for t in self.tensors)

    def match_groups(self, pattern: str | None) -> list[EquivalenceGroup]:
        if not pattern:
            return self.groups
        matched: list[EquivalenceGroup] = []
        expanded_patterns = _expand_brace_globs(pattern)
        for grp in self.groups:
            if any(fnmatch.fnmatch(grp.pattern, pat) for pat in expanded_patterns):
                matched.append(grp)
                continue
            # Also match against constituent tensor canonical/raw names
            sub = [
                t
                for t in grp.tensors
                if any(
                    fnmatch.fnmatch(t.canonical_name, pat) or fnmatch.fnmatch(t.name, pat)
                    for pat in expanded_patterns
                )
            ]
            if sub:
                if len(sub) == len(grp.tensors):
                    matched.append(grp)
                else:
                    matched.append(
                        EquivalenceGroup(
                            pattern=grp.pattern,
                            role=grp.role,
                            logical_dtype=grp.logical_dtype,
                            tensors=sub,
                            coupled_weight_pattern=grp.coupled_weight_pattern,
                            quant_block_size=grp.quant_block_size,
                        )
                    )
        return matched

    def sample_tensors(
        self,
        tensors: list[TensorMeta],
        full: bool = False,
        seed: int = 1017,
        experts_per_layer: int = 32,
    ) -> list[TensorMeta]:
        total_group_bytes = sum(t.byte_length for t in tensors)
        if full or (len(tensors) <= 64 and total_group_bytes <= 64 * 1024 * 1024):
            return tensors

        all_layers = sorted({t.layer_idx for t in tensors if t.layer_idx >= 0})
        if not all_layers:
            idxs = deterministic_choice(len(tensors), min(len(tensors), 64), seed)
            return [tensors[i] for i in idxs]

        max_l = len(all_layers) - 1
        chosen_layer_positions = {
            0,
            min(1, max_l),
            int(round(0.25 * max_l)),
            int(round(0.50 * max_l)),
            int(round(0.75 * max_l)),
            max_l,
        }
        sampled_layers = {all_layers[p] for p in chosen_layer_positions}

        # Synchronize expert selection per sampled layer across all projection roles
        experts_by_layer: dict[int, list[int]] = defaultdict(list)
        for t in tensors:
            if t.layer_idx in sampled_layers and t.expert_idx >= 0:
                experts_by_layer[t.layer_idx].append(t.expert_idx)

        chosen_experts_per_layer: dict[int, set[int]] = {}
        for l_idx in sampled_layers:
            uniq_e = sorted(set(experts_by_layer.get(l_idx, [])))
            if uniq_e:
                picks = deterministic_choice(len(uniq_e), experts_per_layer, seed ^ (l_idx + 1))
                chosen_experts_per_layer[l_idx] = {uniq_e[p] for p in picks}
            else:
                chosen_experts_per_layer[l_idx] = set()

        selected: list[TensorMeta] = []
        for t in tensors:
            if t.layer_idx < 0:
                selected.append(t)
            elif t.layer_idx in sampled_layers:
                if t.expert_idx < 0 or t.expert_idx in chosen_experts_per_layer[t.layer_idx]:
                    selected.append(t)
        return selected


def _expand_brace_globs(pat: str) -> list[str]:
    m = re.search(r"\{([^{}]+)\}", pat)
    if not m:
        return [pat]
    prefix = pat[: m.start()]
    suffix = pat[m.end() :]
    out: list[str] = []
    for opt in m.group(1).split(","):
        out.extend(_expand_brace_globs(prefix + opt.strip() + suffix))
    return out


def _canonicalize_tensor_name(raw_name: str) -> tuple[str, int, int, str, str]:
    """Returns (canonical_name, layer_idx, expert_idx, proj_role, component)."""
    name = raw_name
    for prefix in ("language_model.model.", "model.language_model.", "model.llm.", "model.", "transformer."):
        if name.startswith(prefix):
            name = name[len(prefix) :]
            break

    parts = name.split(".")
    layer_idx = -1
    expert_idx = -1
    proj_role = ""
    component = parts[-1] if parts else "weight"

    for i, tok in enumerate(parts):
        if tok in ("layers", "h", "blocks", "blk") and i + 1 < len(parts) and parts[i + 1].isdigit():
            layer_idx = int(parts[i + 1])
            parts[i] = "layers"
        elif tok == "experts" and i + 1 < len(parts) and parts[i + 1].isdigit():
            expert_idx = int(parts[i + 1])
        elif tok in _PROJ_ROLES:
            proj_role = tok

    if not proj_role and component.startswith(("w13_", "w2_", "w1_", "w3_", "gate_up_proj_", "down_proj_")):
        proj_role = component.split("_weight", 1)[0]

    if component in ("scales", "scale", "weight_scale", "d") or component.endswith(("_weight_scale", "_scales")):
        comp_norm = "scales"
    elif component in ("biases", "qzeros", "zeros") or component.endswith("_biases"):
        comp_norm = "biases"
    elif component in ("super_scales", "weight_scale_2", "scale_2") or component.endswith(
        ("_weight_scale_2", "_scale_2", "_outer_scale_denominator")
    ):
        comp_norm = "super_scales"
    elif component in ("weight", "qweight") or component.endswith("_weight"):
        comp_norm = "weight"
    else:
        comp_norm = "other"

    return ".".join(parts), layer_idx, expert_idx, proj_role, comp_norm


def _template_from_canonical(t: TensorMeta, collapse_role: str | None = None) -> str:
    parts = t.canonical_name.split(".")
    out: list[str] = []
    i = 0
    while i < len(parts):
        tok = parts[i]
        if tok == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            out.append("layers")
            out.append("<L>")
            i += 2
            continue
        if tok == "experts" and i + 1 < len(parts) and parts[i + 1].isdigit():
            out.append("experts")
            out.append("<E>")
            i += 2
            continue
        if collapse_role and tok == t.proj_role:
            out.append(collapse_role)
        else:
            out.append(tok)
        i += 1
    return ".".join(out)


def _format_index_range(indices: list[int]) -> str:
    uniq = sorted(set(indices))
    if not uniq:
        return "*"
    if len(uniq) == 1:
        return str(uniq[0])
    if uniq[-1] - uniq[0] + 1 == len(uniq):
        return f"[{uniq[0]}-{uniq[-1]}]"
    return f"[{uniq[0]}..{uniq[-1]}]"


def _infer_safetensors_logical_dtypes(
    raw_entries: list[dict[str, Any]], config: dict[str, Any]
) -> tuple[list[TensorMeta], str, int]:
    """Maps raw safetensors headers + config.json to logical dtypes and binds QuantGroups."""
    quant_cfg = config.get("quantization") or config.get("quantization_config") or {}
    q_mode = str(quant_cfg.get("mode") or quant_cfg.get("quant_method") or "").lower()
    q_bits = int(
        quant_cfg.get("bits")
        or quant_cfg.get("weight_bits")
        or quant_cfg.get("w_bit")
        or quant_cfg.get("num_bits")
        or (2 if q_mode in ("bitnet", "ternary") else 0)
    )
    q_group_size = int(quant_cfg.get("group_size", 0) or 0)

    by_canon: dict[str, dict[str, Any]] = {}
    parsed_prelim: list[tuple[dict[str, Any], str, int, int, str, str]] = []
    for ent in raw_entries:
        canon, l_idx, e_idx, role, comp = _canonicalize_tensor_name(ent["name"])
        by_canon[canon] = ent
        parsed_prelim.append((ent, canon, l_idx, e_idx, role, comp))

    is_mxfp4 = q_mode == "mxfp4"
    is_mlx_affine = ("quantization" in config) and q_mode != "mxfp4"
    block_size = q_group_size if q_group_size > 0 else 32

    metas: list[TensorMeta] = []
    for ent, canon, l_idx, e_idx, role, comp in parsed_prelim:
        raw_dt = ent["dtype"]
        shape = tuple(int(x) for x in ent["shape"])
        blen = int(ent["byte_length"])

        stem = canon.rsplit(".", 1)[0] if "." in canon else canon
        scale_ent = (
            by_canon.get(f"{stem}.scales")
            or by_canon.get(f"{stem}.weight_scale")
            or by_canon.get(f"{canon}_scale")
            or by_canon.get(f"{canon}_scales")
        )
        weight_ent = by_canon.get(f"{stem}.weight") or by_canon.get(f"{stem}.qweight")
        if weight_ent is None and canon.endswith("_scale"):
            weight_ent = by_canon.get(canon[: -len("_scale")])
        elif weight_ent is None and canon.endswith("_scales"):
            weight_ent = by_canon.get(canon[: -len("_scales")])
        has_scales = scale_ent is not None
        has_biases = (f"{stem}.biases" in by_canon) or (f"{stem}.qzeros" in by_canon)

        logical_dt = "uint8"
        coupled_weight: str | None = None

        if raw_dt == "BF16":
            logical_dt = "bf16"
        elif raw_dt == "F16":
            logical_dt = "fp16"
        elif raw_dt == "F32":
            logical_dt = "fp32"
        elif raw_dt in ("F8_E4M3", "FP8_E4M3"):
            logical_dt = "fp8_e4m3"
        elif raw_dt in ("F8_E5M2", "FP8_E5M2"):
            logical_dt = "fp8_e5m2"
        elif raw_dt in ("F4", "F4_E2M1"):
            logical_dt = "fp4_e2m1"
            is_mxfp4 = True
        elif raw_dt == "U8":
            if comp == "scales":
                # E8M0 scales in MXFP4/MXFP8 are U8 without biases paired with 4-bit or 8-bit weights
                logical_dt = "e8m0_u8"
                if weight_ent is not None:
                    coupled_weight = weight_ent["name"]
                    ratio_bytes = weight_ent["byte_length"] // max(1, blen)
                    if ratio_bytes in (8, 16) and not has_biases:
                        is_mxfp4 = True
                        block_size = ratio_bytes * 2
            elif comp == "weight" and has_scales:
                if q_bits == 2 and q_mode != "mxfp4":
                    logical_dt = "uint2"
                elif scale_ent and scale_ent["dtype"] in ("U8", "F8_E4M3", "FP8_E4M3") and not has_biases:
                    ratio_b = blen // max(1, scale_ent["byte_length"])
                    if ratio_b in (8, 16):
                        logical_dt = "fp4_e2m1"
                        is_mxfp4 = True
                        block_size = ratio_b * 2
                    else:
                        logical_dt = "fp4_e2m1"
                        is_mxfp4 = True
                elif q_bits == 4 or (
                    scale_ent and (blen // max(1, scale_ent["byte_length"] // 2)) in (16, 32, 64)
                ):
                    logical_dt = "uint4" if has_biases else "fp4_e2m1"
                else:
                    logical_dt = "uint8"
            else:
                logical_dt = "uint8"
        elif raw_dt == "U32":
            # MLX packs quantized weights into U32 words (little-endian identical byte stream to U8 nibbles/crumbs)
            if comp == "weight" and has_scales:
                if q_bits == 2 and not is_mxfp4:
                    logical_dt = "uint2"
                    is_mlx_affine = True
                elif is_mxfp4 or (scale_ent and scale_ent["dtype"] == "U8" and not has_biases):
                    logical_dt = "fp4_e2m1"
                    is_mxfp4 = True
                    block_size = 32
                elif q_bits == 8:
                    logical_dt = "uint8"
                else:
                    logical_dt = "uint4"
                    is_mlx_affine = True
            else:
                logical_dt = "uint32"
        elif raw_dt == "I8":
            logical_dt = "int8"
        elif raw_dt == "I16":
            logical_dt = "int16"
        elif raw_dt == "U16":
            logical_dt = "uint16"
        elif raw_dt == "I32":
            logical_dt = "int32"

        if comp == "scales" and coupled_weight is None and weight_ent is not None:
            coupled_weight = weight_ent["name"]

        # Compute 2D (rows, cols) in logical elements
        if len(shape) == 0:
            rows, cols = 1, 1
        elif len(shape) == 1:
            rows = 1
            cols = shape[0]
        else:
            rows = int(math.prod(shape[:-1]))
            cols = shape[-1]

        # Adjust cols when multiple sub-byte/packed elements live inside each container element
        if logical_dt == "uint2":
            if raw_dt == "U8":
                cols *= 4
            elif raw_dt == "U32":
                cols *= 16
        elif logical_dt in ("fp4_e2m1", "int4", "uint4"):
            if raw_dt == "U8":
                cols *= 2
            elif raw_dt == "U32":
                cols *= 8
        elif logical_dt == "uint8" and raw_dt == "U32":
            cols *= 4

        metas.append(
            TensorMeta(
                name=ent["name"],
                canonical_name=canon,
                shard_path=ent["shard_path"],
                byte_offset=ent["byte_offset"],
                byte_length=blen,
                raw_dtype=raw_dt,
                logical_dtype=logical_dt,
                shape=shape,
                rows=max(1, rows),
                cols=max(1, cols),
                layer_idx=l_idx,
                expert_idx=e_idx,
                proj_role=role,
                component=comp,
                coupled_weight_name=coupled_weight,
            )
        )

    container = "safetensors"
    if is_mxfp4:
        container = "safetensors_mxfp4"
    elif is_mlx_affine:
        container = "safetensors_mlx"
    return metas, container, block_size


def _read_safetensors_header(shard_path: Path) -> list[dict[str, Any]]:
    with shard_path.open("rb") as f:
        hdr_len_bytes = f.read(8)
        if len(hdr_len_bytes) < 8:
            raise ValueError(f"Corrupt safetensors header in {shard_path}")
        (hdr_len,) = struct.unpack("<Q", hdr_len_bytes)
        hdr_raw = f.read(hdr_len)
    header = json.loads(hdr_raw.decode("utf-8"))
    data_base = 8 + hdr_len
    entries: list[dict[str, Any]] = []
    shard_str = str(shard_path.resolve())
    for name, info in header.items():
        if name == "__metadata__":
            continue
        begin, end = info["data_offsets"]
        entries.append(
            {
                "name": name,
                "dtype": info["dtype"],
                "shape": info["shape"],
                "shard_path": shard_str,
                "byte_offset": data_base + int(begin),
                "byte_length": int(end) - int(begin),
            }
        )
    return entries


def _read_gguf_string(f) -> str:
    (slen,) = struct.unpack("<Q", f.read(8))
    return f.read(slen).decode("utf-8", errors="replace")


def _skip_gguf_value(f, vtype: int) -> Any:
    if vtype == 0:  # UINT8
        return struct.unpack("<B", f.read(1))[0]
    if vtype == 1:  # INT8
        return struct.unpack("<b", f.read(1))[0]
    if vtype == 2:  # UINT16
        return struct.unpack("<H", f.read(2))[0]
    if vtype == 3:  # INT16
        return struct.unpack("<h", f.read(2))[0]
    if vtype == 4:  # UINT32
        return struct.unpack("<I", f.read(4))[0]
    if vtype == 5:  # INT32
        return struct.unpack("<i", f.read(4))[0]
    if vtype == 6:  # FLOAT32
        return struct.unpack("<f", f.read(4))[0]
    if vtype == 7:  # BOOL
        return struct.unpack("<?", f.read(1))[0]
    if vtype == 8:  # STRING
        return _read_gguf_string(f)
    if vtype == 9:  # ARRAY
        elem_type, count = struct.unpack("<IQ", f.read(12))
        if count <= 32:
            return [_skip_gguf_value(f, elem_type) for _ in range(count)]
        # Fast skip for large tokenizer arrays
        fixed_sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if elem_type in fixed_sizes:
            f.seek(count * fixed_sizes[elem_type], 1)
        else:
            for _ in range(count):
                _skip_gguf_value(f, elem_type)
        return None
    if vtype == 10:  # UINT64
        return struct.unpack("<Q", f.read(8))[0]
    if vtype == 11:  # INT64
        return struct.unpack("<q", f.read(8))[0]
    if vtype == 12:  # FLOAT64
        return struct.unpack("<d", f.read(8))[0]
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def _read_gguf_shard(shard_path: Path) -> tuple[list[TensorMeta], dict[str, Any]]:
    metas: list[TensorMeta] = []
    kv_meta: dict[str, Any] = {}
    shard_str = str(shard_path.resolve())
    with shard_path.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {shard_path}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in {shard_path}")

        for _ in range(n_kv):
            key = _read_gguf_string(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            val = _skip_gguf_value(f, vtype)
            if val is not None:
                kv_meta[key] = val

        alignment = int(kv_meta.get("general.alignment", 32) or 32)
        raw_tensors: list[tuple[str, tuple[int, ...], int, int]] = []
        for _ in range(n_tensors):
            tname = _read_gguf_string(f)
            (n_dims,) = struct.unpack("<I", f.read(4))
            dims = tuple(struct.unpack("<Q", f.read(8))[0] for _ in range(n_dims))
            ggml_type, rel_offset = struct.unpack("<IQ", f.read(12))
            # GGUF stores dims inner-most first (ne[0] = cols, ne[1] = rows)
            shape = tuple(reversed(dims)) if dims else (1,)
            raw_tensors.append((tname, shape, ggml_type, rel_offset))

        pos = f.tell()
        rem = pos % alignment
        data_base = pos if rem == 0 else (pos + alignment - rem)

    for tname, shape, ggml_type, rel_offset in raw_tensors:
        raw_dt_name, blk_elems, blk_bytes, logical_dt = GGML_TYPES.get(
            ggml_type, (f"GGML_{ggml_type}", 1, 1, "uint8")
        )
        numel = int(math.prod(shape))
        byte_len = (numel // blk_elems) * blk_bytes
        canon, l_idx, e_idx, role, comp = _canonicalize_tensor_name(tname)
        rows = int(math.prod(shape[:-1])) if len(shape) > 1 else 1
        cols = shape[-1] if shape else 1
        metas.append(
            TensorMeta(
                name=tname,
                canonical_name=canon,
                shard_path=shard_str,
                byte_offset=data_base + rel_offset,
                byte_length=byte_len,
                raw_dtype=raw_dt_name,
                logical_dtype=logical_dt,
                shape=shape,
                rows=max(1, rows),
                cols=max(1, cols),
                layer_idx=l_idx,
                expert_idx=e_idx,
                proj_role=role,
                component=comp,
                gguf_type_id=ggml_type,
            )
        )
    return metas, kv_meta


def _build_equivalence_groups(tensors: list[TensorMeta], block_size: int) -> list[EquivalenceGroup]:
    # Step 1: Group by template without role collapse
    by_exact_tpl: dict[tuple[str, str], list[TensorMeta]] = defaultdict(list)
    for t in tensors:
        tpl = _template_from_canonical(t, collapse_role=None)
        by_exact_tpl[(tpl, t.logical_dtype)].append(t)

    # Step 2: Merge sibling projection roles ({gate,up,down}_proj, {q,k,v}_proj) when byte_length & dtype match
    merged_buckets: dict[tuple[str, str], list[TensorMeta]] = defaultdict(list)
    consumed_keys: set[tuple[str, str]] = set()

    for role_set, collapsed_label in _ROLE_GROUPS:
        # Find candidate groups sharing the collapsed template and identical per-tensor byte size
        candidates: dict[tuple[str, str, int], list[tuple[str, tuple[str, str]]]] = defaultdict(list)
        for (tpl, ldt), tlist in by_exact_tpl.items():
            if (tpl, ldt) in consumed_keys or not tlist:
                continue
            r = tlist[0].proj_role
            if r in role_set and len({t.byte_length for t in tlist}) == 1:
                ctpl = _template_from_canonical(tlist[0], collapse_role=collapsed_label)
                candidates[(ctpl, ldt, tlist[0].byte_length)].append((r, (tpl, ldt)))

        for (ctpl, ldt, _), role_keys in candidates.items():
            present_roles = {rk[0] for rk in role_keys}
            if present_roles == role_set:
                for _, orig_key in role_keys:
                    consumed_keys.add(orig_key)
                    merged_buckets[(ctpl, ldt)].extend(by_exact_tpl[orig_key])

    for key, tlist in by_exact_tpl.items():
        if key not in consumed_keys:
            merged_buckets[key].extend(tlist)

    groups: list[EquivalenceGroup] = []
    for (tpl, ldt), tlist in merged_buckets.items():
        tlist.sort(key=lambda x: (x.layer_idx, x.expert_idx, x.proj_role, x.name))
        layers = [t.layer_idx for t in tlist if t.layer_idx >= 0]
        experts = [t.expert_idx for t in tlist if t.expert_idx >= 0]
        pattern = tpl
        if "<L>" in pattern:
            pattern = pattern.replace("<L>", _format_index_range(layers))
        if "<E>" in pattern:
            pattern = pattern.replace("<E>", _format_index_range(experts))

        comp = tlist[0].component
        if comp == "scales" or comp == "super_scales":
            role = "quant_scale"
        elif comp == "biases":
            role = "quant_bias"
        elif comp == "weight" and (
            ldt in ("uint2", "fp4_e2m1", "int4", "uint4", "fp8_e4m3")
            or ldt.startswith("gguf_q")
            or ldt.startswith("gguf_tq")
            or ldt == "gguf_mxfp4"
        ):
            role = "quant_weight"
        elif comp == "weight":
            role = "dense_weight"
        else:
            role = "norm_or_embed"

        coupled_pat: str | None = None
        if any(t.coupled_weight_name for t in tlist) and pattern.endswith(".scales"):
            coupled_pat = pattern[: -len(".scales")] + ".weight"
        elif any(t.coupled_weight_name for t in tlist) and pattern.endswith(".weight_scale"):
            coupled_pat = pattern[: -len(".weight_scale")] + ".weight"
        elif any(t.coupled_weight_name for t in tlist) and pattern.endswith("_weight_scale"):
            coupled_pat = pattern[: -len("_weight_scale")] + "_weight"

        groups.append(
            EquivalenceGroup(
                pattern=pattern,
                role=role,
                logical_dtype=ldt,
                tensors=tlist,
                coupled_weight_pattern=coupled_pat,
                quant_block_size=block_size,
            )
        )

    groups.sort(key=lambda g: (-g.total_bytes, g.pattern))
    return groups


def load_checkpoint_catalog(checkpoint_path: str | Path) -> CheckpointCatalog:
    p = Path(checkpoint_path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {p}")

    config: dict[str, Any] = {}
    shards: list[Path] = []

    if p.is_file():
        if p.suffix.lower() == ".gguf":
            tensors, kv_meta = _read_gguf_shard(p)
            groups = _build_equivalence_groups(tensors, block_size=32)
            return CheckpointCatalog(
                path=p,
                container="gguf",
                shards=[p],
                config=kv_meta,
                tensors=tensors,
                tensor_by_name={t.name: t for t in tensors},
                groups=groups,
            )
        if p.name == "model.safetensors.index.json":
            base_dir = p.parent
            idx_data = json.loads(p.read_text(encoding="utf-8"))
            shard_names = sorted(set(idx_data.get("weight_map", {}).values()))
            shards = [base_dir / s for s in shard_names]
            if (base_dir / "config.json").exists():
                config = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
        elif p.suffix.lower() == ".safetensors":
            shards = [p]
            if (p.parent / "config.json").exists():
                config = json.loads((p.parent / "config.json").read_text(encoding="utf-8"))
        else:
            raise ValueError(f"Unsupported checkpoint file format: {p}")
    else:
        # Directory: inspect config.json, index.json, *.safetensors, or *.gguf
        if (p / "config.json").exists():
            config = json.loads((p / "config.json").read_text(encoding="utf-8"))
        if (p / "quantize_config.json").exists():
            qcfg = json.loads((p / "quantize_config.json").read_text(encoding="utf-8"))
            config.setdefault("quantization_config", qcfg)

        index_file = p / "model.safetensors.index.json"
        if index_file.exists():
            idx_data = json.loads(index_file.read_text(encoding="utf-8"))
            shard_names = sorted(set(idx_data.get("weight_map", {}).values()))
            shards = [p / s for s in shard_names]
        else:
            st_files = sorted(p.glob("*.safetensors"))
            if st_files:
                shards = st_files
            else:
                gguf_files = sorted(p.glob("*.gguf"))
                if gguf_files:
                    all_tensors: list[TensorMeta] = []
                    merged_kv: dict[str, Any] = {}
                    for gf in gguf_files:
                        ts, kv = _read_gguf_shard(gf)
                        all_tensors.extend(ts)
                        merged_kv.update(kv)
                    groups = _build_equivalence_groups(all_tensors, block_size=32)
                    return CheckpointCatalog(
                        path=p,
                        container="gguf",
                        shards=gguf_files,
                        config=merged_kv,
                        tensors=all_tensors,
                        tensor_by_name={t.name: t for t in all_tensors},
                        groups=groups,
                    )
                raise ValueError(f"No .safetensors or .gguf files found in directory: {p}")

    raw_entries: list[dict[str, Any]] = []
    for sh in shards:
        raw_entries.extend(_read_safetensors_header(sh))

    tensors, container, block_size = _infer_safetensors_logical_dtypes(raw_entries, config)
    groups = _build_equivalence_groups(tensors, block_size=block_size)
    return CheckpointCatalog(
        path=p,
        container=container,
        shards=shards,
        config=config,
        tensors=tensors,
        tensor_by_name={t.name: t for t in tensors},
        groups=groups,
    )
