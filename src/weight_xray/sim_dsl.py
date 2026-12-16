"""Composable pipeline simulator DSL parser & runner (weight-xray sim)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from weight_xray import _wxray_core
from weight_xray.catalog import CheckpointCatalog, TensorMeta


def tensor_meta_to_native_dict(t: TensorMeta) -> dict[str, Any]:
    return {
        "name": t.name,
        "shard_path": t.shard_path,
        "byte_offset": t.byte_offset,
        "byte_length": t.byte_length,
        "rows": t.rows,
        "cols": t.cols,
        "logical_dtype": t.logical_dtype,
        "layer_idx": t.layer_idx,
        "expert_idx": t.expert_idx,
        "proj_role": t.proj_role,
    }


def normalize_sim_spec(raw_spec: dict[str, Any], verify_sha256_override: bool | None = None) -> dict[str, Any]:
    shared = raw_spec.get("shared_scope_context") or {}
    constraints = raw_spec.get("constraints") or {}

    verify_sha = bool(constraints.get("require_bit_exact_sha256", True))
    if verify_sha256_override is not None:
        verify_sha = verify_sha256_override

    stages: list[dict[str, Any]] = []
    for st in raw_spec.get("pipeline", []):
        esc = st.get("escape_record") or {}
        stages.append(
            {
                "op": str(st["op"]),
                "wrap": str(st.get("wrap", "uint8")),
                "index_bits": int(st.get("index_bits", 2)),
                "table_entries": int(st.get("table_entries", 1 << int(st.get("index_bits", 2)))),
                "subtile_elements": int(st.get("subtile_elements", 65536)),
                "escape_index_type": str(esc.get("index_type", "uint16")),
                "escape_value_type": str(esc.get("value_type", "uint8")),
                "escape_packing": str(esc.get("packing", "soa_aligned_16b")),
                "tile_elements": int(st.get("tile_elements", 128)),
                "max_exceptions": int(st.get("max_exceptions", 2)),
                "max_top_outliers": int(st.get("max_top_outliers", 2)),
                "boundary_bytes": int(st.get("boundary_bytes", 128)),
            }
        )

    return {
        "name": str(raw_spec.get("name", "unnamed_pipeline")),
        "target_match": str(raw_spec.get("target_match", "*")),
        "scope": str(raw_spec.get("scope", "per_expert")),
        "shared_context_type": str(shared.get("type", "none")),
        "max_shared_bytes_per_layer": int(shared.get("max_bytes_per_layer", 0) or 0),
        "stages": stages,
        "max_escape_rate_p99": float(constraints.get("max_escape_rate_p99", -1.0)),
        "max_static_escape_buffer_bytes": int(
            constraints.get(
                "max_static_escape_buffer_bytes_per_expert",
                constraints.get("max_static_escape_buffer_bytes", 0),
            )
            or 0
        ),
        "verify_sha256": verify_sha,
    }


def execute_sim_pipeline(
    catalog: CheckpointCatalog,
    spec_or_path: dict[str, Any] | str | Path,
    full: bool = False,
    seed: int = 1017,
    verify_sha256: bool | None = None,
) -> dict[str, Any]:
    if isinstance(spec_or_path, (str, Path)):
        raw_spec = json.loads(Path(spec_or_path).read_text(encoding="utf-8"))
    else:
        raw_spec = spec_or_path

    norm = normalize_sim_spec(raw_spec, verify_sha256_override=verify_sha256)
    matched_groups = catalog.match_groups(norm["target_match"])
    if not matched_groups:
        raise ValueError(f"No tensors matched target_match pattern: {norm['target_match']!r}")

    target_tensors: list[TensorMeta] = []
    for g in matched_groups:
        target_tensors.extend(catalog.sample_tensors(g.tensors, full=full, seed=seed))

    native_list = [tensor_meta_to_native_dict(t) for t in target_tensors]
    rep = dict(_wxray_core.run_sim(native_list, norm, True))
    rep["target_match"] = norm["target_match"]
    rep["scope"] = norm["scope"]
    rep["mode"] = "full" if full else "sample"

    # Project full-checkpoint & whole-model Before -> After RAM savings
    full_group_bytes = sum(g.total_bytes for g in matched_groups)
    ratio = float(rep.get("compression_ratio", 1.0) or 1.0)
    est_full_comp = round(full_group_bytes / max(ratio, 1e-9))
    saved_bytes = max(0, full_group_bytes - est_full_comp)
    whole_before = catalog.total_bytes
    whole_after = max(0, whole_before - saved_bytes)

    rep["projected_full_group_raw_bytes"] = full_group_bytes
    rep["projected_full_group_compressed_bytes"] = est_full_comp
    rep["projected_full_group_saved_bytes"] = saved_bytes
    rep["whole_checkpoint_before_bytes"] = whole_before
    rep["whole_checkpoint_after_bytes"] = whole_after
    rep["whole_checkpoint_ram_saved_pct"] = round(100.0 * saved_bytes / max(1, whole_before), 2)
    return rep
