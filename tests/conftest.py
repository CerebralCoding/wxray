"""Deterministic multi-format checkpoint fixtures (.safetensors MXFP4 sharded, MLX U32 Q4, and .gguf Q4_0)."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file


@pytest.fixture(scope="session")
def mxfp4_moe_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Creates a realistic 2-shard MXFP4 MoE checkpoint with 16KB page-sized channel-aligned E8M0 scales,
    scale-crushed FP4 E2M1 weight blocks (with unused -0.0 = 0x8 sentinel), sibling Gate/Up coupling,
    and a planted worst-case outlier tensor at Layer 0 Expert 3 gate_proj.scales.
    """
    ckpt_dir = tmp_path_factory.mktemp("flash_mini_mxfp4")
    rng = np.random.default_rng(1017)

    num_layers = 4
    num_experts = 4

    shard0_tensors: dict[str, np.ndarray] = {}
    shard1_tensors: dict[str, np.ndarray] = {}
    weight_map: dict[str, str] = {}

    shard0_tensors["model.embed_tokens.weight"] = rng.normal(0, 0.02, size=(256, 128)).astype(np.float16)
    weight_map["model.embed_tokens.weight"] = "model-00001-of-00002.safetensors"

    for l_idx in range(num_layers):
        target_dict = shard0_tensors if l_idx < 2 else shard1_tensors
        shard_name = (
            "model-00001-of-00002.safetensors" if l_idx < 2 else "model-00002-of-00002.safetensors"
        )

        # Shared column-channel activation baseline per role in {121, 122} -> jitter {0,+1,-1} stays inside 4 codes {120..123}
        col_base_gu = rng.choice(np.array([121, 122], dtype=np.uint8), size=(1, 64))
        col_base_dn = rng.choice(np.array([121, 122], dtype=np.uint8), size=(1, 16))

        for e_idx in range(num_experts):
            for role in ("gate_proj", "up_proj", "down_proj"):
                # 16,384 bytes per scale tensor (Apple Silicon 16KB VM page size)
                s_rows, s_cols = (256, 64) if role != "down_proj" else (1024, 16)
                cbase = col_base_gu if role != "down_proj" else col_base_dn

                jitter = rng.choice(
                    np.array([0, 1, 255], dtype=np.uint8),
                    size=(s_rows, s_cols),
                    p=[0.82, 0.10, 0.08],
                )
                scales = ((cbase.astype(np.uint16) + jitter.astype(np.uint16)) & 0xFF).astype(np.uint8)

                if role == "up_proj":
                    gate_sc = target_dict[f"model.layers.{l_idx}.mlp.experts.{e_idx}.gate_proj.scales"]
                    keep_mask = rng.random((s_rows, s_cols)) < 0.72
                    scales = np.where(keep_mask, gate_sc, scales).astype(np.uint8)

                # Plant unambiguous worst-case escape spike in Layer 0 Expert 3 gate_proj.scales (~5% outside {120..123})
                if l_idx == 0 and e_idx == 3 and role == "gate_proj":
                    outlier_mask = rng.random((s_rows, s_cols)) < 0.05
                    outliers = rng.choice(np.array([116, 117, 126, 127, 128], dtype=np.uint8), size=(s_rows, s_cols))
                    scales = np.where(outlier_mask, outliers, scales).astype(np.uint8)
                else:
                    outlier_mask = rng.random((s_rows, s_cols)) < 0.0015
                    outliers = rng.choice(np.array([118, 125, 126], dtype=np.uint8), size=(s_rows, s_cols))
                    scales = np.where(outlier_mask, outliers, scales).astype(np.uint8)

                scales = np.where(scales == 0xFF, np.uint8(122), scales)

                s_name = f"model.layers.{l_idx}.mlp.experts.{e_idx}.{role}.scales"
                target_dict[s_name] = scales
                weight_map[s_name] = shard_name

                # Coupled FP4 E2M1 weights: 32 4-bit weights (16 packed U8 bytes) per scale element = 262,144 B
                n_blocks = s_rows * s_cols
                inner_pool = np.array([0, 0, 1, 2, 3, 9, 10, 11], dtype=np.uint8)
                top_pool = np.array([4, 5, 6, 12, 13, 14], dtype=np.uint8)
                nibs = rng.choice(inner_pool, size=(n_blocks, 32))

                # Vectorized top-outlier injection across blocks
                blk_modes = rng.random(n_blocks)
                one_mask = (blk_modes >= 0.50) & (blk_modes < 0.85)
                three_mask = blk_modes >= 0.85
                n_one = int(np.sum(one_mask))
                if n_one > 0:
                    lanes1 = rng.integers(0, 32, size=n_one)
                    nibs[one_mask, lanes1] = rng.choice(top_pool, size=n_one)
                n_three = int(np.sum(three_mask))
                if n_three > 0:
                    for col_slot in (3, 14, 27):
                        nibs[three_mask, col_slot] = rng.choice(top_pool, size=n_three)

                assert not np.any(nibs == 8)
                packed_u8 = (nibs[:, 0::2] | (nibs[:, 1::2] << 4)).reshape(s_rows, s_cols * 16).astype(np.uint8)
                w_name = f"model.layers.{l_idx}.mlp.experts.{e_idx}.{role}.weight"
                target_dict[w_name] = packed_u8
                weight_map[w_name] = shard_name

    save_file(shard0_tensors, str(ckpt_dir / "model-00001-of-00002.safetensors"))
    save_file(shard1_tensors, str(ckpt_dir / "model-00002-of-00002.safetensors"))

    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    (ckpt_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "deepseek_v3_moe",
                "quantization": {"mode": "mxfp4", "group_size": 32, "bits": 4},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return ckpt_dir


@pytest.fixture(scope="session")
def mlx_affine_q4_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Creates an MLX U32-packed 4-bit affine quantized checkpoint directory."""
    mlx_dir = tmp_path_factory.mktemp("mlx_q4_dir")
    rng = np.random.default_rng(2026)
    tensors: dict[str, np.ndarray] = {}
    for l_idx in range(2):
        nibs = rng.integers(5, 11, size=(64, 128), dtype=np.uint32)
        packed_u32 = np.zeros((64, 16), dtype=np.uint32)
        for k in range(8):
            packed_u32 |= nibs[:, k::8] << (4 * k)
        tensors[f"model.layers.{l_idx}.self_attn.q_proj.weight"] = packed_u32
        tensors[f"model.layers.{l_idx}.self_attn.q_proj.scales"] = rng.normal(0.05, 0.005, size=(64, 4)).astype(
            np.float16
        )
        tensors[f"model.layers.{l_idx}.self_attn.q_proj.biases"] = rng.normal(-0.4, 0.02, size=(64, 4)).astype(
            np.float16
        )
    save_file(tensors, str(mlx_dir / "model.safetensors"))
    (mlx_dir / "config.json").write_text(
        json.dumps({"quantization": {"group_size": 32, "bits": 4}}),
        encoding="utf-8",
    )
    return mlx_dir


@pytest.fixture(scope="session")
def gguf_q4_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Creates a minimal valid GGUF v3 file with Q4_0 quantized blocks."""
    gguf_path = tmp_path_factory.mktemp("gguf_mini") / "mini_q4_0.gguf"
    rng = np.random.default_rng(42)

    tensor_names = ["blk.0.gate_proj.weight", "blk.1.gate_proj.weight"]
    rows, cols = 64, 128
    n_blocks = (rows * cols) // 32
    payloads: list[bytes] = []
    for _ in tensor_names:
        buf = bytearray()
        for _b in range(n_blocks):
            scale_f16 = np.float16(0.0625).tobytes()
            qs = bytes(rng.choice([0x77, 0x87, 0x78, 0x88], size=16).astype(np.uint8))
            buf.extend(scale_f16)
            buf.extend(qs)
        payloads.append(bytes(buf))

    with gguf_path.open("wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, len(tensor_names), 1))
        key = b"general.alignment"
        f.write(struct.pack("<Q", len(key)) + key)
        f.write(struct.pack("<II", 4, 32))

        rel_off = 0
        for name, pay in zip(tensor_names, payloads, strict=True):
            nb = name.encode("utf-8")
            f.write(struct.pack("<Q", len(nb)) + nb)
            f.write(struct.pack("<IQQIQ", 2, cols, rows, 2, rel_off))
            rel_off += len(pay)

        pos = f.tell()
        pad = (32 - (pos % 32)) % 32
        f.write(b"\x00" * pad)
        for pay in payloads:
            f.write(pay)

    return gguf_path
