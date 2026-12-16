"""Regression tests for all Trial 1 discoveries and automated validation of the weight-xray skill bundle."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file
from typer.testing import CliRunner

from weight_xray.catalog import load_checkpoint_catalog
from weight_xray.cli import app
from weight_xray.optimize.manifest import OptimizerManifest
from weight_xray.optimize.proposer import REFERENCE_NEON_LUT2_SOURCE
from weight_xray.render_xray import _short_tensor_id
from weight_xray.runner import analyze_equivalence_group
from weight_xray.sim_dsl import execute_sim_pipeline

runner = CliRunner()
REPO_ROOT = Path(__file__).resolve().parent.parent
SKILL_DIR = REPO_ROOT / ".agents" / "skills" / "wxray"


def test_skill_bundle_structure_links_and_examples(mxfp4_moe_checkpoint: Path, tmp_path: Path) -> None:
    skill_md = SKILL_DIR / "SKILL.md"
    assert skill_md.exists()
    text = skill_md.read_text(encoding="utf-8")
    assert text.startswith("---\nname: wxray\ndescription:")

    # Verify every relative markdown link in SKILL.md resolves to a real file
    rel_links = re.findall(r"\]\((\./[^)]+)\)", text)
    assert len(rel_links) >= 6
    for rel in rel_links:
        target = (SKILL_DIR / rel).resolve()
        assert target.exists(), f"Broken link in SKILL.md: {rel} -> {target}"

    # Validate all JSON examples in examples/
    for ex_json in sorted((SKILL_DIR / "examples").glob("*.json")):
        data = json.loads(ex_json.read_text(encoding="utf-8"))
        if "version" in data:
            OptimizerManifest.model_validate(data)
        else:
            # Relax escape constraint solely if running 1-bit LUT example on synthetic 2-bit fixture
            if data.get("name") == "e8m0_col_consensus_lut1_oob":
                data["constraints"]["max_escape_rate_p99"] = 0.25
            if data.get("name") == "bf16_full_res_exponent_lut3_oob":
                # Run BF16 example solely on the 16-bit embed_tokens tensor in the fixture
                data["target_match"] = "*embed_tokens.weight"
            rep = execute_sim_pipeline(load_checkpoint_catalog(mxfp4_moe_checkpoint), data, full=False)
            assert rep["sha256_parity_ok"] is True

    # Execute scripts/triage_checkpoint.sh
    out_triage = tmp_path / "triage_out"
    proc = subprocess.run(
        [str(SKILL_DIR / "scripts" / "triage_checkpoint.sh"), str(mxfp4_moe_checkpoint), str(out_triage)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
    assert (out_triage / "digest.xray.md").exists()
    rep_doc = json.loads((out_triage / "report.json").read_text(encoding="utf-8"))
    assert rep_doc["schema_version"] == "1.0.0"


def test_full_resolution_bf16_and_whole_model_ram_before_after(tmp_path: Path) -> None:
    """Verifies true bit-shifted BF16/FP32 exponent-split lossless compression and whole-model Before -> After RAM reporting."""
    ckpt = tmp_path / "bf16_full_res_model"
    ckpt.mkdir()
    rng = np.random.default_rng(2026)

    # Create realistic full-resolution BF16 weights (stored as raw BF16 safetensors file) + FP32 norm
    f32_w0 = rng.normal(0.0, 0.02, size=(512, 512)).astype(np.float32)
    f32_w1 = rng.normal(0.0, 0.02, size=(512, 512)).astype(np.float32)
    f32_norm = np.ones((512,), dtype=np.float32) + rng.normal(0.0, 0.01, size=(512,)).astype(np.float32)

    # Write native BF16 + F32 safetensors binary directly so dtype == "BF16" (not FP16)
    bf16_b0 = (f32_w0.view(np.uint32) >> 16).astype(np.uint16).tobytes()
    bf16_b1 = (f32_w1.view(np.uint32) >> 16).astype(np.uint16).tobytes()
    f32_bn = f32_norm.tobytes()

    off0 = 0
    off1 = len(bf16_b0)
    off2 = off1 + len(bf16_b1)
    off3 = off2 + len(f32_bn)
    hdr_json = json.dumps(
        {
            "model.layers.0.mlp.up_proj.weight": {"dtype": "BF16", "shape": [512, 512], "data_offsets": [off0, off1]},
            "model.layers.1.mlp.up_proj.weight": {"dtype": "BF16", "shape": [512, 512], "data_offsets": [off1, off2]},
            "model.norm.weight": {"dtype": "F32", "shape": [512], "data_offsets": [off2, off3]},
        }
    ).encode("utf-8")
    pad = (8 - (len(hdr_json) % 8)) % 8
    hdr_padded = hdr_json + (b" " * pad)
    import struct as _st

    with (ckpt / "model.safetensors").open("wb") as f:
        f.write(_st.pack("<Q", len(hdr_padded)))
        f.write(hdr_padded)
        f.write(bf16_b0)
        f.write(bf16_b1)
        f.write(f32_bn)

    # 1. Verify `wxray scan` prints WHOLE-MODEL REQUIRED RAM SUMMARY (BEFORE -> AFTER) & ~30% BF16 lossless RAM savings
    r_scan = runner.invoke(app, ["scan", str(ckpt), "--full", "-f", "xray"])
    assert r_scan.exit_code == 0, r_scan.output
    assert "[WHOLE-MODEL REQUIRED RAM SUMMARY (BEFORE -> AFTER)]" in r_scan.output
    assert "SIZE (BEFORE -> AFTER):" in r_scan.output

    r_json = runner.invoke(app, ["scan", str(ckpt), "--full", "-f", "json"])
    assert r_json.exit_code == 0, r_json.output
    doc = json.loads(r_json.output)
    ram = doc["checkpoint"]["required_ram_before_after"]
    assert ram["before_bytes"] == off3
    # True ZipNN BF16 field_split + huf0/LUT cuts whole-model BF16 RAM by > 25% losslessly!
    assert ram["in_ram_simd_saved_pct"] > 25.0
    assert ram["fast_codec_saved_pct"] > 25.0

    # 2. Verify `bf16_exponent_split` + 3-bit `lut_oob` in `wxray sim` achieves ~11.1 bpw (-30% RAM) with bit-exact SHA-256!
    cat = load_checkpoint_catalog(ckpt)
    rep_bf16 = execute_sim_pipeline(
        cat,
        {
            "name": "bf16_exp_lut3",
            "target_match": "*up_proj.weight",
            "scope": "per_tensor",
            "pipeline": [
                {"op": "bf16_exponent_split"},
                {"op": "lut_oob", "index_bits": 3, "table_entries": 8},
                {"op": "align_pad", "boundary_bytes": 128},
            ],
            "constraints": {"require_bit_exact_sha256": True},
        },
        full=True,
    )
    assert rep_bf16["sha256_parity_ok"] is True
    assert rep_bf16["effective_bpw"] < 11.4
    assert rep_bf16["whole_checkpoint_ram_saved_pct"] > 28.0

    # 3. Verify `fp32_exponent_split` + 3-bit `lut_oob` on full-resolution FP32 tensor with bit-exact SHA-256!
    rep_fp32 = execute_sim_pipeline(
        cat,
        {
            "name": "fp32_exp_lut3",
            "target_match": "*norm.weight",
            "scope": "per_tensor",
            "pipeline": [
                {"op": "fp32_exponent_split"},
                {"op": "lut_oob", "index_bits": 3, "table_entries": 8},
            ],
            "constraints": {"require_bit_exact_sha256": True},
        },
        full=True,
    )
    assert rep_fp32["sha256_parity_ok"] is True
    assert rep_fp32["effective_bpw"] < 28.0


@pytest.mark.parametrize("idx_bits", [1, 2, 3, 4])
def test_regression_lut_oob_all_bitwidths_including_3bit(mxfp4_moe_checkpoint: Path, idx_bits: int) -> None:
    """Regression test for Trial 1 Bug #1: index_bits=3 crossing byte boundaries must pack at 3 bpw and verify SHA-256."""
    cat = load_checkpoint_catalog(mxfp4_moe_checkpoint)
    spec = {
        "name": f"lut_oob_{idx_bits}b_test",
        "target_match": "layers.*.experts.*.scales",
        "scope": "per_tensor",
        "shared_scope_context": {"type": "per_layer_role_col_mode"},
        "pipeline": [
            {"op": "sub_shared_col_mode"},
            {"op": "lut_oob", "index_bits": idx_bits, "table_entries": 1 << idx_bits},
        ],
        "constraints": {"require_bit_exact_sha256": True},
    }
    rep = execute_sim_pipeline(cat, spec, full=True)
    assert rep["sha256_parity_ok"] is True
    assert rep["constraints_passed"] is True
    expected_primary = (rep["raw_total_bytes"] * idx_bits) // 8
    assert rep["primary_stream_bytes"] == expected_primary


def test_regression_fp16_p4_no_hallucinated_colmode_drop(tmp_path: Path) -> None:
    """Regression test for Trial 1 Bug #2: 16-bit FP16 random attention weights must not hallucinate an 8-bit MSB drop."""
    ckpt = tmp_path / "fp16_attn"
    ckpt.mkdir()
    rng = np.random.default_rng(999)
    tensors = {
        f"model.layers.{l_i}.self_attn.q_proj.weight": rng.normal(0.0, 0.02, size=(128, 128)).astype(np.float16)
        for l_i in range(2)
    }
    save_file(tensors, str(ckpt / "model.safetensors"))

    cat = load_checkpoint_catalog(ckpt)
    grp = cat.groups[0]
    probes, diag = analyze_equivalence_group(cat, grp, {"P1", "P2", "P3", "P4"}, full=True)
    p3_h0 = probes["p3_lut_curves"]["global_h0_bpw"]
    p4_raw = probes["p4_spatial"]["raw_h0_bpw"]
    p4_col = probes["p4_spatial"]["sub_col_mode_h0_bpw"]

    assert p4_raw > 11.5
    assert abs(p4_raw - p3_h0) < 1.0
    assert (p4_raw - p4_col) < 0.35
    assert not any("Strong column-channel stripe correlation" in b for b in diag)


def test_regression_bimodal_fp4_distinct_outlier_caps(tmp_path: Path) -> None:
    """Regression test for Trial 1 Bug #3: max_top_outliers in {0, 1, 2, 3} must use distinct bit budgets and verify SHA-256."""
    ckpt = tmp_path / "fp4_blocks"
    ckpt.mkdir()
    rng = np.random.default_rng(123)

    # 512 blocks of 32 nibbles: 40% have 0 top outliers, 30% have 1, 20% have 2, 10% have 3
    nibs = rng.choice(np.array([0, 1, 2, 3, 9, 10, 11], dtype=np.uint8), size=(512, 32))
    for b in range(512):
        if 200 <= b < 350:
            nibs[b, 5] = 4
        elif 350 <= b < 450:
            nibs[b, 5] = 4
            nibs[b, 19] = 12
        elif b >= 450:
            nibs[b, 2] = 5
            nibs[b, 11] = 6
            nibs[b, 28] = 14
    packed = (nibs[:, 0::2] | (nibs[:, 1::2] << 4)).reshape(64, 128).astype(np.uint8)
    save_file(
        {
            "model.layers.0.mlp.experts.0.w1.weight": packed,
            "model.layers.0.mlp.experts.0.w1.scales": np.full((64, 8), 121, dtype=np.uint8),
        },
        str(ckpt / "model.safetensors"),
    )
    (ckpt / "config.json").write_text(json.dumps({"quantization": {"mode": "mxfp4", "group_size": 32, "bits": 4}}))

    cat = load_checkpoint_catalog(ckpt)
    sizes = {}
    for m_cap in (0, 1, 2, 3):
        rep = execute_sim_pipeline(
            cat,
            {
                "name": f"bm_{m_cap}",
                "target_match": "*w1.weight",
                "scope": "per_tensor",
                "pipeline": [{"op": "bimodal_fp4_block32", "max_top_outliers": m_cap}],
                "constraints": {"require_bit_exact_sha256": True},
            },
            full=True,
        )
        assert rep["sha256_parity_ok"] is True
        sizes[m_cap] = rep["primary_stream_bytes"]

    assert len(set(sizes.values())) >= 3


def test_verify_kernel_cli_and_ergonomics(mxfp4_moe_checkpoint: Path, tmp_path: Path) -> None:
    # 1. Short tensor ID preserves layer/expert/w1..w3
    assert _short_tensor_id("model.layers.0.block_sparse_moe.experts.7.w3.scales") == "L0.E7.w3"

    # 2. Positional spec argument + `-o` output flag on `wxray sim`
    spec_file = tmp_path / "pos_spec.json"
    spec_file.write_text(
        json.dumps(
            {
                "name": "pos_sim_test",
                "target_match": "layers.*.experts.*.scales",
                "scope": "per_expert",
                "pipeline": [{"op": "lut_oob", "index_bits": 2, "table_entries": 4}],
                "constraints": {"require_bit_exact_sha256": True},
            }
        ),
        encoding="utf-8",
    )
    sim_out = tmp_path / "sim_report.txt"
    r_sim = runner.invoke(app, ["sim", str(mxfp4_moe_checkpoint), str(spec_file), "--full", "-o", str(sim_out)])
    assert r_sim.exit_code == 0, r_sim.output
    assert sim_out.exists()
    assert "[PASS]" in sim_out.read_text(encoding="utf-8")

    # 3. `wxray verify-kernel` direct 4-stage verification of a local .cpp file
    cpp_file = tmp_path / "my_custom_neon.cpp"
    cpp_file.write_text(REFERENCE_NEON_LUT2_SOURCE, encoding="utf-8")
    vk_dir = tmp_path / "vk_out"

    r_vk = runner.invoke(
        app,
        [
            "verify-kernel",
            str(mxfp4_moe_checkpoint),
            "-m",
            "layers.*.experts.*.scales",
            "--cpp",
            str(cpp_file),
            "--target-max-bpw",
            "2.20",
            "--min-gbps",
            "1.0",
            "-o",
            str(vk_dir),
        ],
    )
    assert r_vk.exit_code == 0, r_vk.output
    assert "PASS (ALL OBJECTIVES MET)" in r_vk.output
    assert (vk_dir / "eval_result.json").exists()
