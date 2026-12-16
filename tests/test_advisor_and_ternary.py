"""Unit and adversarial edge-case tests for 2-bit ternary trit_pack5/trit_huf0, Probe P8 (STQ/GSQ/AWQ/SVDQuant),
and the RCO Target-RAM Mixed-Precision Advisor (`wxray advise`).
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file
from typer.testing import CliRunner

from weight_xray import _wxray_core
from weight_xray.catalog import load_checkpoint_catalog
from weight_xray.cli import app
from weight_xray.sim_dsl import execute_sim_pipeline

runner = CliRunner()


def _write_raw_safetensors(out_file: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    hdr_obj = {}
    chunks = []
    off = 0
    for name, (dt, shape, payload) in tensors.items():
        hdr_obj[name] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(payload)]}
        chunks.append(payload)
        off += len(payload)
    hdr_bytes = json.dumps(hdr_obj).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_padded = hdr_bytes + (b" " * pad)
    with out_file.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_padded)))
        f.write(hdr_padded)
        for ch in chunks:
            f.write(ch)


def test_uint2_ternary_trit_pack5_and_trit_huf0_lossless_20pct_ram(tmp_path: Path) -> None:
    """Verifies MLX 2-bit ternary checkpoints classify as uint2 and shrink >=19.5% losslessly via trit_pack5/trit_huf0."""
    ckpt = tmp_path / "mlx_ternary_2bit"
    ckpt.mkdir()
    rng = np.random.default_rng(2026)

    # Use non-canonical active ternary symbols {0, 2, 3} (dead code = 0x1!) with sparse zero bias (62% symbol 2)
    # to adversarially verify dynamic active-code discovery AND odd non-multiple-of-5 byte lengths!
    tensors: dict[str, np.ndarray] = {}
    for l_idx in range(4):
        trits = rng.choice(np.array([0, 2, 3], dtype=np.uint32), size=(128, 512), p=[0.19, 0.62, 0.19])
        packed_u32 = np.zeros((128, 32), dtype=np.uint32)
        for k in range(16):
            packed_u32 |= trits[:, k::16] << (2 * k)
        tensors[f"model.layers.{l_idx}.mlp.up_proj.weight"] = packed_u32
        tensors[f"model.layers.{l_idx}.mlp.up_proj.scales"] = rng.normal(0.04, 0.004, size=(128, 8)).astype(np.float16)
        tensors[f"model.layers.{l_idx}.mlp.up_proj.biases"] = np.zeros((128, 8), dtype=np.float16)

    save_file(tensors, str(ckpt / "model.safetensors"))
    (ckpt / "config.json").write_text(json.dumps({"quantization": {"bits": 2, "group_size": 64}}), encoding="utf-8")

    # 1. Direct round-trip test including odd non-divisible-by-5 lengths and full 4-symbol fallback
    odd_ternary = bytes([((0) | (2 << 2) | (3 << 4) | (2 << 6))] * 37 + [0xAA, 0x00, 0xFF])
    for cname in ("trit_pack5", "trit_huf0"):
        rt = _wxray_core.test_filter_codec_roundtrip(odd_ternary, 32, 2, "raw", cname)
        assert rt == odd_ternary

    all4_stream = bytes([0xE4] * 129)  # 0xE4 = 0 | (1<<2) | (2<<4) | (3<<6) -> all 4 codes active
    for cname in ("trit_pack5", "trit_huf0"):
        rt4 = _wxray_core.test_filter_codec_roundtrip(all4_stream, 32, 2, "raw", cname)
        assert rt4 == all4_stream

    # 2. Verify catalog classification & whole-model RAM scan savings (~20%+ on ternary weights)
    cat = load_checkpoint_catalog(ckpt)
    w_grps = [g for g in cat.groups if g.role == "quant_weight"]
    assert len(w_grps) == 1
    assert w_grps[0].logical_dtype == "uint2"
    assert w_grps[0].tensors[0].cols == 512

    r_scan = runner.invoke(app, ["scan", str(ckpt), "--full", "-f", "json"])
    assert r_scan.exit_code == 0, r_scan.output
    doc = json.loads(r_scan.output)
    ram = doc["checkpoint"]["required_ram_before_after"]
    # 2-bit weights are 80.0% of total checkpoint bytes (with FP16 scales+biases = 20%); 20% weight savings = 15.98% whole-model!
    w_entry = next(g for g in doc["equivalence_groups"] if g["role"] == "quant_weight")
    w_sba = w_entry["size_before_after"]
    assert (1.0 - w_sba["group_in_ram_simd_after_bytes"] / w_sba["group_before_bytes"]) > 0.195
    assert ram["in_ram_simd_saved_pct"] > 15.8
    assert ram["fast_codec_saved_pct"] > 22.0  # sparse ternary trit_huf0 + zero biases beats 22%!

    # 3. Verify `wxray sim` with trit_pack5 achieves 100% bit-exact SHA-256 parity & ~1.60 bpw
    spec = {
        "name": "test_trit_pack5",
        "target_match": "layers.*.mlp.up_proj.weight",
        "scope": "per_tensor",
        "pipeline": [{"op": "trit_pack5"}, {"op": "align_pad", "boundary_bytes": 16}],
        "constraints": {"require_bit_exact_sha256": True},
    }
    sim_rep = execute_sim_pipeline(cat, spec, full=True)
    assert sim_rep["sha256_parity_ok"] is True
    assert 1.59 <= sim_rep["effective_bpw"] <= 1.62


def test_p8_quant_regimes_and_rco_budget_advisor(tmp_path: Path) -> None:
    """Adversarially tests P8 regime detection (Gaussian vs Heavy-Tail Outliers vs Low-Rank SVD vs Channel Outliers,
    plus NaN/zero/1D edge cases) and RCO budget monotonic Pareto allocation via `wxray advise`.
    """
    ckpt = tmp_path / "bf16_heterogeneous_model"
    ckpt.mkdir()
    rng = np.random.default_rng(1017)

    def to_bf16_bytes(arr_f32: np.ndarray) -> bytes:
        return (arr_f32.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16).tobytes()

    raw_map: dict[str, tuple[str, list[int], bytes]] = {}

    # A) 10 interior Gaussian high-rank MLP layers ("sponge") -> GSQ scalar matches Hadamard closely
    for l_i in range(1, 9):
        w_mlp = rng.normal(0.0, 0.02, size=(256, 512)).astype(np.float32)
        raw_map[f"model.layers.{l_i}.mlp.up_proj.weight"] = ("BF16", [256, 512], to_bf16_bytes(w_mlp))

    # B) Boundary outlier attention o_proj at Layer 0 & Layer 9 with massive coherent spikes -> STQ Hadamard wins!
    for l_i in (0, 9):
        w_out = rng.normal(0.0, 0.015, size=(256, 512)).astype(np.float32)
        w_out[:, 7] *= 35.0
        w_out[13, 7] = 4.5  # extreme kurtosis/incoherence spike
        raw_map[f"model.layers.{l_i}.self_attn.o_proj.weight"] = ("BF16", [256, 512], to_bf16_bytes(w_out))
        w_bmlp = rng.normal(0.0, 0.02, size=(256, 512)).astype(np.float32)
        raw_map[f"model.layers.{l_i}.mlp.up_proj.weight"] = ("BF16", [256, 512], to_bf16_bytes(w_bmlp))

    # C) Low-rank embedding matrix (rank 8 + tiny noise) -> SVDQuant captures >85% energy in top-32!
    u_lr = rng.normal(0.0, 0.1, size=(256, 8)).astype(np.float32)
    v_lr = rng.normal(0.0, 0.1, size=(8, 512)).astype(np.float32)
    w_lr = (u_lr @ v_lr) + rng.normal(0.0, 0.002, size=(256, 512)).astype(np.float32)
    raw_map["model.embed_tokens.weight"] = ("BF16", [256, 512], to_bf16_bytes(w_lr))

    # D) Adversarial edge-case tensors: 1D norm with a NaN, and an all-zero router gate!
    norm_w = np.ones((512,), dtype=np.float32)
    norm_w[0] = np.nan
    raw_map["model.norm.weight"] = ("F32", [512], norm_w.tobytes())
    raw_map["model.layers.0.mlp.gate.weight"] = ("BF16", [16, 512], to_bf16_bytes(np.zeros((16, 512), dtype=np.float32)))

    _write_raw_safetensors(ckpt / "model.safetensors", raw_map)
    (ckpt / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}), encoding="utf-8")

    # 1. Run `wxray inspect --probes P1,P8` and check NaN safety & physics accuracy
    r_insp = runner.invoke(app, ["inspect", str(ckpt), "--probes", "P1,P8", "--full", "-f", "json"])
    assert r_insp.exit_code == 0, r_insp.output
    insp_doc = json.loads(r_insp.output)
    by_pat = {g["pattern"]: g["probes"].get("p8_quant_advisor") for g in insp_doc["equivalence_groups"]}

    p8_out = by_pat["layers.[0..9].self_attn.o_proj.weight"]
    assert p8_out["hadamard_incoherence_gain"] > 2.5
    assert p8_out["sqnr2_stq_db"] > p8_out["sqnr2_rtn_db"] + 3.0

    p8_lr = by_pat["embed_tokens.weight"]
    assert p8_lr["svd_top32_energy_pct"] > 80.0
    assert p8_lr["sqnr2_svd32_db"] > p8_lr["sqnr2_gsq_db"] + 3.0

    # 2. Run `wxray advise` across 3 budgets: generous (100% lossless), tight RCO mixed, and below-floor infeasible
    r_ll = runner.invoke(app, ["advise", str(ckpt), "--target-ram-gb", "1.0", "--full", "-f", "json"])
    assert r_ll.exit_code == 0, r_ll.output
    doc_ll = json.loads(r_ll.output)
    assert doc_ll["active_prescription"]["all_lossless"] is True
    assert doc_ll["active_prescription"]["budget_feasible"] is True

    # Tight budget (~0.0012 GB = 1.2 MB vs ~3.4 MB raw) forces RCO mixed precision:
    # interior MLPs must get squeezed harder (lower bpw) than higher-sensitivity o_proj / pinned 1D norm!
    r_tight = runner.invoke(app, ["advise", str(ckpt), "--target-ram-gb", "0.0012", "--full", "-f", "json"])
    assert r_tight.exit_code == 0, r_tight.output
    doc_tight = json.loads(r_tight.output)
    pres = doc_tight["active_prescription"]
    assert pres["budget_feasible"] is True
    assert pres["after_bytes"] <= 1_200_000
    allocs = {a["unit_name"]: a for a in pres["allocations"]}
    assert allocs["norm.weight"]["is_lossless"] is True
    assert allocs["layers.0.mlp.gate.weight"]["is_lossless"] is True
    assert allocs["layers.[1-8].mlp.up_proj.weight"]["effective_bpw"] <= allocs["layers.{0,9}.mlp.up_proj.weight"]["effective_bpw"]
    assert allocs["layers.[1-8].mlp.up_proj.weight"]["effective_bpw"] <= allocs["layers.[0..9].self_attn.o_proj.weight"]["effective_bpw"]

    # Below physical sub-2bpw floor + KV reserve > target -> graceful warning without crashing
    r_floor = runner.invoke(
        app, ["advise", str(ckpt), "--target-ram-gb", "0.0005", "--kv-reserve-gb", "0.0004", "--full", "-f", "xray"]
    )
    assert r_floor.exit_code == 0, r_floor.output
    assert "WARNING: Requested weight budget" in r_floor.output


def _write_minimal_gguf_tq2_0(out_file: Path, rows: int, cols: int, trits_2d: np.ndarray) -> None:
    """Writes a minimal valid GGUF v3 file containing a single TQ2_0 tensor (ggml_type=35: 64B trits + 2B fp16 scale / 256 elems)."""
    assert (rows * cols) % 256 == 0
    flat = trits_2d.reshape(-1).astype(np.uint8)
    n_blocks = flat.size // 256
    payload = bytearray(n_blocks * 66)
    scale_fp16 = np.float16(0.05).tobytes()
    for b in range(n_blocks):
        sub = flat[b * 256 : (b + 1) * 256]
        packed64 = (sub[0::4] | (sub[1::4] << 2) | (sub[2::4] << 4) | (sub[3::4] << 6)).astype(np.uint8).tobytes()
        base = b * 66
        payload[base : base + 64] = packed64
        payload[base + 64 : base + 66] = scale_fp16

    tname = b"blk.0.ffn_up.weight"
    with out_file.open("wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, 1, 0))  # version=3, n_tensors=1, n_kv=0
        f.write(struct.pack("<Q", len(tname)) + tname)
        f.write(struct.pack("<IQQIQ", 2, cols, rows, 35, 0))  # n_dims=2, ne[0]=cols, ne[1]=rows, type=TQ2_0(35), off=0
        pos = f.tell()
        pad = (32 - (pos % 32)) % 32
        f.write(b"\x00" * pad)
        f.write(payload)


def test_adversarial_gguf_tq2_0_and_bitnet_u8_precedence(tmp_path: Path) -> None:
    """Verifies GGUF TQ2_0 logical element count, de-interleaving & trit_pack5 bpw, plus BitNet U8 scale precedence."""
    rng = np.random.default_rng(42)

    # 1. GGUF TQ2_0 checkpoint (256 x 512 = 131,072 logical params, 512 blocks * 66B = 33,792 bytes = 2.0625 raw bpw)
    gguf_path = tmp_path / "model_tq2_0.gguf"
    trits = rng.choice(np.array([0, 1, 2], dtype=np.uint8), size=(256, 512), p=[0.20, 0.60, 0.20])
    _write_minimal_gguf_tq2_0(gguf_path, 256, 512, trits)

    cat_g = load_checkpoint_catalog(gguf_path)
    assert len(cat_g.tensors) == 1
    assert cat_g.tensors[0].logical_dtype == "gguf_tq2_0"
    assert cat_g.tensors[0].num_logical_elements == 256 * 512

    r_adv_g = runner.invoke(app, ["advise", str(gguf_path), "--full", "-f", "json"])
    assert r_adv_g.exit_code == 0, r_adv_g.output
    adv_g = json.loads(r_adv_g.output)
    assert adv_g["checkpoint"]["total_logical_params"] == 256 * 512
    # After trit_pack5 (+trit_huf0 on 60% sparse trits), effective bpw drops well below 1.70 bpw (from 2.0625 bpw)!
    assert adv_g["active_prescription"]["all_lossless"] is True
    assert 1.30 <= adv_g["active_prescription"]["average_effective_bpw"] <= 1.68

    # 2. BitNet safetensors with U8 weights + U8 scales and quantization_config.weight_bits = 2
    bn_dir = tmp_path / "bitnet_u8"
    bn_dir.mkdir()
    packed_u8 = (trits[:, 0::4] | (trits[:, 1::4] << 2) | (trits[:, 2::4] << 4) | (trits[:, 3::4] << 6)).astype(np.uint8)
    u8_scales = np.full((256, 16), 127, dtype=np.uint8)
    save_file(
        {
            "model.layers.0.mlp.down_proj.weight": packed_u8,
            "model.layers.0.mlp.down_proj.weight_scale": u8_scales,
        },
        str(bn_dir / "model.safetensors"),
    )
    (bn_dir / "config.json").write_text(
        json.dumps({"quantization_config": {"quant_method": "bitnet", "weight_bits": 2}}), encoding="utf-8"
    )
    cat_bn = load_checkpoint_catalog(bn_dir)
    w_t = next(t for t in cat_bn.tensors if t.component == "weight")
    assert w_t.logical_dtype == "uint2"
    assert w_t.num_logical_elements == 256 * 512


def test_adversarial_p8_math_invariants_and_cli_validation(tmp_path: Path) -> None:
    """Verifies P8 scale invariance (sigma=1e-13), non-multiple-of-64 tail coverage (cols=96),
    zero+nonzero group averaging, Marchenko-Pastur full-rank debiasing, and CLI parameter validation.
    """
    ckpt = tmp_path / "p8_adversarial"
    ckpt.mkdir()
    rng = np.random.default_rng(99)

    # A) Tiny-scale FP32 Gaussian (sigma = 1e-13): SQNR must stay ~9.0-9.6 dB (not 99 dB!)
    tiny_f32 = rng.normal(0.0, 1e-13, size=(128, 128)).astype(np.float32)

    # B) Non-multiple-of-64 columns (cols = 96) with huge spike in tail columns 64..95:
    # WHT64 + tail-32 WHT must capture the tail spike and beat RTN, without inflating GSQ to 99 dB
    tail_f32 = rng.normal(0.0, 0.02, size=(128, 96)).astype(np.float32)
    tail_f32[:, 80] *= 20.0
    tail_f32[10, 80] = 3.5

    # C) Mixed zero + nonzero group (layer 0 = all zeros, layer 1 = Gaussian): group SQNR must equal layer 1 (~9.3 dB), NOT ~54 dB!
    z_f32 = np.zeros((128, 256), dtype=np.float32)
    nz_f32 = rng.normal(0.0, 0.05, size=(128, 256)).astype(np.float32)

    # D) Large full-rank isotropic Gaussian matrix (1024 x 2048): Marchenko-Pastur correction must report < 12% top-32 energy!
    big_fullrank = rng.normal(0.0, 0.02, size=(1024, 2048)).astype(np.float32)

    save_file(
        {
            "tiny_scale.weight": tiny_f32,
            "tail96.weight": tail_f32,
            "model.layers.0.mlp.fc1.weight": z_f32,
            "model.layers.1.mlp.fc1.weight": nz_f32,
            "big_fullrank.weight": big_fullrank,
        },
        str(ckpt / "model.safetensors"),
    )

    r_insp = runner.invoke(app, ["inspect", str(ckpt), "--probes", "P1,P8", "--full", "-f", "json"])
    assert r_insp.exit_code == 0, r_insp.output
    by_pat = {g["pattern"]: g["probes"]["p8_quant_advisor"] for g in json.loads(r_insp.output)["equivalence_groups"]}

    assert 7.5 <= by_pat["tiny_scale.weight"]["sqnr2_gsq_db"] <= 11.5
    assert 4.5 <= by_pat["tiny_scale.weight"]["sqnr2_rtn_db"] <= 7.5
    # Scale invariance across 11 orders of magnitude (sigma=1e-13 vs sigma=0.05):
    assert abs(by_pat["tiny_scale.weight"]["sqnr2_gsq_db"] - by_pat["layers.[0-1].mlp.fc1.weight"]["sqnr2_gsq_db"]) < 0.6
    assert abs(by_pat["tiny_scale.weight"]["sqnr2_rtn_db"] - by_pat["layers.[0-1].mlp.fc1.weight"]["sqnr2_rtn_db"]) < 0.6

    p8_tail = by_pat["tail96.weight"]
    assert p8_tail["sqnr2_stq_db"] > p8_tail["sqnr2_rtn_db"] + 1.5
    assert p8_tail["sqnr2_gsq_db"] < 25.0

    p8_mix = by_pat["layers.[0-1].mlp.fc1.weight"]
    assert 8.0 <= p8_mix["sqnr2_gsq_db"] <= 11.5  # Not averaged with 99.0 dB!

    p8_mp = by_pat["big_fullrank.weight"]
    assert p8_mp["svd_top32_energy_pct"] < 12.0

    # E) Already-quantized 4-bit MLX checkpoint with minor BF16 embedding (<15% quantizable bytes):
    # default `wxray advise` (no --target-ram-gb) must stay 100% lossless and exclude .scales/.biases from param count!
    q4_dir = tmp_path / "mlx_q4_mostly"
    q4_dir.mkdir()
    q_tensors: dict[str, np.ndarray] = {}
    for l_i in range(6):
        q_tensors[f"model.layers.{l_i}.mlp.up_proj.weight"] = rng.integers(0, 2**32, size=(256, 128), dtype=np.uint32)
        q_tensors[f"model.layers.{l_i}.mlp.up_proj.scales"] = rng.normal(0.05, 0.01, size=(256, 32)).astype(np.float16)
        q_tensors[f"model.layers.{l_i}.mlp.up_proj.biases"] = np.zeros((256, 32), dtype=np.float16)
    q_tensors["model.embed_tokens.weight"] = rng.normal(0.0, 0.02, size=(128, 256)).astype(np.float16)
    save_file(q_tensors, str(q4_dir / "model.safetensors"))
    (q4_dir / "config.json").write_text(json.dumps({"quantization": {"bits": 4, "group_size": 32}}), encoding="utf-8")

    r_def = runner.invoke(app, ["advise", str(q4_dir), "--full", "-f", "json"])
    assert r_def.exit_code == 0, r_def.output
    doc_def = json.loads(r_def.output)
    expected_weight_params = 6 * (256 * 1024) + (128 * 256)
    assert doc_def["checkpoint"]["total_logical_params"] == expected_weight_params
    assert doc_def["active_prescription"]["all_lossless"] is True

    # F) Invalid CLI flags must fail cleanly with non-zero exit code
    for bad_args in (
        ["advise", str(ckpt), "--target-ram-gb", "0"],
        ["advise", str(ckpt), "--target-ram-gb", "-4.0"],
        ["advise", str(ckpt), "--target-ram-gb", "nan"],
        ["advise", str(ckpt), "--kv-reserve-gb", "-1.0"],
    ):
        res_bad = runner.invoke(app, bad_args)
        assert res_bad.exit_code != 0
