"""Unit tests for zero-copy catalog, equivalence grouping, and statistical probes P1-P6."""

from __future__ import annotations

import itertools
from pathlib import Path

from weight_xray.catalog import load_checkpoint_catalog
from weight_xray.runner import analyze_equivalence_group


def test_catalog_equivalence_grouping_and_sampling(mxfp4_moe_checkpoint: Path) -> None:
    cat = load_checkpoint_catalog(mxfp4_moe_checkpoint)
    assert cat.container == "safetensors_mxfp4"
    assert len(cat.shards) == 2
    # 4 layers * 4 experts * 3 roles = 48 scale tensors + 48 weight tensors + 1 embed = 97 tensors
    assert len(cat.tensors) == 97

    patterns = {g.pattern: g for g in cat.groups}
    scale_pat = "layers.[0-3].mlp.experts.[0-3].{gate,up,down}_proj.scales"
    weight_pat = "layers.[0-3].mlp.experts.[0-3].{gate,up,down}_proj.weight"
    assert scale_pat in patterns
    assert weight_pat in patterns

    s_grp = patterns[scale_pat]
    assert s_grp.tensor_count == 48
    assert s_grp.logical_dtype == "e8m0_u8"
    assert s_grp.coupled_weight_pattern == weight_pat

    # Deterministic sampling stability
    s1 = [t.name for t in cat.sample_tensors(s_grp.tensors, full=False, seed=1017, experts_per_layer=2)]
    s2 = [t.name for t in cat.sample_tensors(s_grp.tensors, full=False, seed=1017, experts_per_layer=2)]
    assert s1 == s2
    assert len(s1) <= len(s_grp.tensors)


def test_probes_p1_to_p6_on_mxfp4_scales_and_weights(mxfp4_moe_checkpoint: Path) -> None:
    cat = load_checkpoint_catalog(mxfp4_moe_checkpoint)
    s_grp = cat.match_groups("layers.*.experts.*.scales")[0]

    probes, diag = analyze_equivalence_group(
        cat,
        s_grp,
        enabled_probes={"P1", "P2", "P3", "P4", "P5", "P6"},
        full=True,
        allow_permutations=True,
    )

    # P1: E8M0 values sit around 116..128 -> top 4-5 MSBs constant across >98% of elements
    p1 = probes["p1_bitplanes"]
    assert p1["bit_width"] == 8
    assert p1["constant_msb_prefix_bits"] >= 4
    assert p1["constant_msb_coverage"] >= 0.98
    mi = p1["mutual_info"]
    assert len(mi) == 8 and len(mi[0]) == 8
    for i in range(8):
        for j in range(8):
            assert abs(mi[i][j] - mi[j][i]) < 1e-9

    # P2: NaN 0xFF must be 0, active codes small
    p2 = probes["p2_support"]
    assert p2["nan_count"] == 0
    assert 116 <= p2["global_min"] <= 120
    assert 123 <= p2["global_max"] <= 129
    assert p2["dead_codepoints_global"] >= 240

    # P3: Monotonic escape rates and exact worst-case tensor identification (Layer 0 Expert 3 gate_proj.scales)
    p3 = probes["p3_lut_curves"]
    assert p3["global_h0_bpw"] < 3.0
    oob = p3["oob_curves"]
    for a, b in itertools.pairwise(oob):
        assert a["escape_rate_mean"] >= b["escape_rate_mean"]
    oob_k4 = next(c for c in oob if c["k_entries"] == 4)
    assert oob_k4["worst_tensor"] == "model.layers.0.mlp.experts.3.gate_proj.scales"
    assert oob_k4["effective_bpw"] < 2.35

    # P4: Subtracting column mode beats subtracting row mode and raw H0
    p4 = probes["p4_spatial"]
    assert p4["sub_col_mode_h0_bpw"] < p4["sub_row_mode_h0_bpw"]
    assert p4["sub_col_mode_h0_bpw"] < p4["raw_h0_bpw"]
    assert len(p4["tiled_pfor"]) >= 3

    # P5: Coupled FP4 E2M1 weights must detect dead -0.0 (0x8) and bimodal block savings
    p5 = probes["p5_coupled_weights"]
    assert p5["weight_dtype"] == "fp4_e2m1"
    assert "0x8" in p5["dead_weight_codes"]
    assert p5["blocks_max_bin_le_3_pct"] > 35.0
    assert p5["bimodal_effective_bpw"] < 3.65
    assert p5["bimodal_est_savings_bpw"] > 0.35
    assert p5["permutation_evaluated"] is True

    # P6: Cross-expert consensus reduces entropy further and detects Gate==Up sibling coupling
    p6 = probes["p6_consensus"]
    assert p6["has_moe_consensus"] is True
    assert p6["sub_layer_col_mode_h0_bpw"] < p6["raw_h0_bpw"]
    assert p6["sub_layer_consensus_2d_h0_bpw"] <= p6["sub_layer_col_mode_h0_bpw"] + 1e-6
    assert p6["has_sibling_coupling"] is True
    assert p6["sibling_exact_match_rate"] > 0.65
    assert 0 in p6["anomaly_layers"]
    assert len(diag) >= 2


def test_mlx_u32_and_gguf_q4_readers(mlx_affine_q4_checkpoint: Path, gguf_q4_checkpoint: Path) -> None:
    mlx_cat = load_checkpoint_catalog(mlx_affine_q4_checkpoint)
    assert mlx_cat.container == "safetensors_mlx"
    w_grp = mlx_cat.match_groups("*q_proj.weight")[0]
    assert w_grp.logical_dtype == "uint4"
    pr_mlx, _ = analyze_equivalence_group(mlx_cat, w_grp, enabled_probes={"P1", "P2", "P3", "P5"}, full=True)
    assert pr_mlx["p1_bitplanes"]["bit_width"] == 4
    assert pr_mlx["p2_support"]["dead_codepoints_global"] >= 8

    gguf_cat = load_checkpoint_catalog(gguf_q4_checkpoint)
    assert gguf_cat.container == "gguf"
    g_grp = gguf_cat.groups[0]
    pr_gguf, _ = analyze_equivalence_group(gguf_cat, g_grp, enabled_probes={"P1", "P2", "P3", "P5", "P7"}, full=True)
    assert pr_gguf["p1_bitplanes"]["bit_width"] == 4
    assert all(r["bit_exact_verified"] for r in pr_gguf["p7_codec_all"])
