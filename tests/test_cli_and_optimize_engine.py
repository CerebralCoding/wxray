"""End-to-end tests for CLI subcommands, token budget, and 4-stage optimize-engine synthesis harness."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from typer.testing import CliRunner

from weight_xray.catalog import load_checkpoint_catalog
from weight_xray.cli import app
from weight_xray.optimize.engine import evaluate_neon_candidate_4stage
from weight_xray.optimize.manifest import OptimizerManifest, ProposerConfig
from weight_xray.optimize.proposer import REFERENCE_NEON_LUT2_SOURCE, query_proposer_async
from weight_xray.render_xray import estimate_token_count
from weight_xray.sim_dsl import tensor_meta_to_native_dict

runner = CliRunner()


def test_cli_scan_inspect_codecs_and_sim(mxfp4_moe_checkpoint: Path, tmp_path: Path) -> None:
    # 1. `scan --format xray` token budget <= 2,500 tokens
    r_scan = runner.invoke(app, ["scan", str(mxfp4_moe_checkpoint), "--sample", "--format", "xray"])
    assert r_scan.exit_code == 0, r_scan.output
    assert "WEIGHT-XRAY DIGEST:" in r_scan.output
    assert estimate_token_count(r_scan.output) <= 2500

    # 2. `scan --format json` Schema 1.0.0 validation
    r_json = runner.invoke(app, ["scan", str(mxfp4_moe_checkpoint), "--sample", "--format", "json"])
    assert r_json.exit_code == 0, r_json.output
    doc = json.loads(r_json.output)
    assert doc["schema_version"] == "1.0.0"
    assert doc["checkpoint"]["container"] == "safetensors_mxfp4"
    assert len(doc["equivalence_groups"]) == 3

    # 3. `inspect` with coupled weights
    r_ins = runner.invoke(
        app,
        [
            "inspect",
            str(mxfp4_moe_checkpoint),
            "--match",
            "layers.*.experts.*.scales",
            "--probes",
            "P1,P2,P3,P4,P5,P6",
            "--couple-weights",
            "layers.*.experts.*.weight",
        ],
    )
    assert r_ins.exit_code == 0, r_ins.output
    assert "[P5 INTRA-BLOCK & SCALE-COUPLED WEIGHTS]" in r_ins.output

    # 4. `codecs`
    r_cod = runner.invoke(
        app,
        [
            "codecs",
            str(mxfp4_moe_checkpoint),
            "--match",
            "layers.*.experts.*.scales",
            "--chunks",
            "4k,expert",
            "--filters",
            "raw,bitshuffle,col_xor",
            "--codecs",
            "lz4,lzbitmap,huf0,turbopfor,zstd3",
            "--with-dict",
            "none,consensus_prefix,layer_shared_table",
        ],
    )
    assert r_cod.exit_code == 0, r_cod.output
    assert "[P7 OFF-THE-SHELF BASELINES" in r_cod.output

    # 5. `sim` CLI
    spec_file = tmp_path / "pipeline.json"
    spec_file.write_text(
        json.dumps(
            {
                "name": "cli_lut2_test",
                "target_match": "layers.*.experts.*.scales",
                "scope": "per_expert",
                "shared_scope_context": {"type": "per_layer_role_col_mode", "max_bytes_per_layer": 768},
                "pipeline": [
                    {"op": "sub_shared_col_mode"},
                    {"op": "lut_oob", "index_bits": 2, "table_entries": 4},
                    {"op": "align_pad", "boundary_bytes": 128},
                ],
                "constraints": {"require_bit_exact_sha256": True},
            }
        ),
        encoding="utf-8",
    )
    r_sim = runner.invoke(app, ["sim", str(mxfp4_moe_checkpoint), "--spec", str(spec_file), "--full"])
    assert r_sim.exit_code == 0, r_sim.output
    assert "[PASS]" in r_sim.output
    assert "SHA-256: VERIFIED" in r_sim.output


def test_optimize_engine_4stage_fault_detection_and_reference_pass(
    mxfp4_moe_checkpoint: Path, tmp_path: Path
) -> None:
    cat = load_checkpoint_catalog(mxfp4_moe_checkpoint)
    s_grp = cat.match_groups("layers.*.experts.*.scales")[0]
    descs = [tensor_meta_to_native_dict(t) for t in s_grp.tensors]

    manifest = OptimizerManifest(
        version=2,
        target_backend="neon",
        checkpoint=str(mxfp4_moe_checkpoint),
        tensor_group="layers.*.experts.*.scales",
        objectives={
            "must_be_bit_exact": True,
            "target_max_bpw": 2.40,
            "min_neon_unpack_gbps": 1.0,
            "use_shared_col_mode": True,
        },
    )

    # Case A: Stage 1 compile failure diagnostics
    bad_syntax = "extern \"C\" void broken( { INVALID_TOKEN }"
    ev_bad_compile = evaluate_neon_candidate_4stage(bad_syntax, tmp_path / "bad_compile", "bad", descs[:8], descs, manifest)
    assert ev_bad_compile["stage1_compile_ok"] is False
    assert ev_bad_compile["failed_stage"] == "compile_and_ir_xray"

    # Case B: Stage 2 injected off-by-one escape scatter bug -> pinpoint escape lane diagnostic!
    buggy_escape_src = REFERENCE_NEON_LUT2_SOURCE.replace(
        "raw_out[base + esc_idx[e]] = esc_val[e];",
        "raw_out[base + esc_idx[e]] = static_cast<uint8_t>(esc_val[e] ^ 0xFF);",
    )
    ev_esc_bug = evaluate_neon_candidate_4stage(
        buggy_escape_src, tmp_path / "esc_bug", "esc_bug", descs[:16], descs, manifest
    )
    assert ev_esc_bug["stage1_compile_ok"] is True
    assert ev_esc_bug["stage2_parity_ok"] is False
    assert ev_esc_bug["stage2_details"]["mismatch_is_escape"] is True
    assert "non-top-4 outlier -> check sparse escape" in ev_esc_bug["feedback"]

    # Case C: Stage 2 out-of-bounds write hitting PROT_NONE guard page in fork-isolated subprocess!
    segfault_src = REFERENCE_NEON_LUT2_SOURCE.replace(
        "if (num_elems == 0) return;",
        "raw_out[num_elems + 64] = 0x99;",
    )
    ev_crash = evaluate_neon_candidate_4stage(
        segfault_src, tmp_path / "crash_bug", "crash_bug", descs[:4], descs, manifest
    )
    assert ev_crash["stage1_compile_ok"] is True
    assert ev_crash["stage2_parity_ok"] is False
    assert ev_crash["stage2_details"]["crashed"] is True
    assert ev_crash["stage2_details"]["crash_signal"] in (10, 11)  # SIGBUS or SIGSEGV on macOS arm64

    # Case D: Full 4-stage CLI `optimize-engine --dry-run-reference` pass with ARM64 NEON ASM X-Ray
    manifest_file = tmp_path / "optimizer.json"
    manifest_file.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    out_run_dir = tmp_path / "run_r1"

    r_opt = runner.invoke(
        app,
        ["optimize-engine", str(manifest_file), "--output", str(out_run_dir), "--dry-run-reference"],
    )
    assert r_opt.exit_code == 0, r_opt.output
    summary = json.loads(r_opt.output)
    assert summary["verified_candidates"] == 1
    assert summary["any_objective_met"] is True
    best = summary["best_candidate"]
    assert best["stage4_full_sha256_ok"] is True
    assert best["neon_q_instructions"] > 5
    assert best["warm_unpack_gbps"] > 1.0
    assert (out_run_dir / "pareto_frontier.json").exists()
    assert (out_run_dir / "xray_digest.md").exists()


@pytest.mark.asyncio
async def test_truncation_rescue_prefill() -> None:
    cfg = ProposerConfig(truncation_rescue_prefill=True)

    resp1 = MagicMock()
    resp1.status_code = 200
    resp1.raise_for_status = MagicMock()
    resp1.json.return_value = {
        "choices": [
            {
                "message": {"content": "<think>Analyzing 2-bit LUT layout and register pressure..."},
                "finish_reason": "length",
            }
        ],
        "usage": {"completion_tokens": 4096},
    }

    resp2 = MagicMock()
    resp2.status_code = 200
    resp2.json.return_value = {
        "choices": [
            {
                "message": {"content": "extern \"C\" void wxray_unpack_expert_neon() {}\n```"},
                "finish_reason": "stop",
            }
        ]
    }

    mock_client = AsyncMock()
    mock_client.post = AsyncMock(side_effect=[resp1, resp2])
    mock_cm = AsyncMock()
    mock_cm.__aenter__.return_value = mock_client
    mock_cm.__aexit__.return_value = None

    with patch("httpx.AsyncClient", return_value=mock_cm):
        text, meta = await query_proposer_async(cfg, [{"role": "user", "content": "synthesize"}])

    assert meta["truncation_rescued"] is True
    assert "wxray_unpack_expert_neon" in text
    assert "```cpp" in text
