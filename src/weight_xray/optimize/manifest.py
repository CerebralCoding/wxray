"""optimizer.json version-2 manifest schema (*-xray parity)."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field


class ProposerConfig(BaseModel):
    provider: str = "mlx-serve"
    base_url: str = "http://127.0.0.1:8080/v1"
    api_key: str = "EMPTY"
    model: str = "Inkling-2-Mini"
    concurrency: int = Field(default=8, ge=1, le=64)
    max_prompt_tokens: int = Field(default=3500, ge=512)
    max_tokens: int = Field(default=4096, ge=256)
    temperature: float = 0.6
    reasoning_effort: str = "low"
    truncation_rescue_prefill: bool = True
    tokenizer_path: str | None = None


class ObjectivesConfig(BaseModel):
    must_be_bit_exact: bool = True
    target_max_bpw: float = 2.05
    min_neon_unpack_gbps: float = 35.0
    max_metal_tok_s_regression_pct: float = 0.0
    use_shared_col_mode: bool = True


class OptimizerManifest(BaseModel):
    version: int = 2
    target_backend: str = "metal_or_neon"  # neon | metal | metal_or_neon
    checkpoint: str
    tensor_group: str
    baseline_kernel: str | None = None
    metal_kernel_name: str = "wxray_unpack_expert_metal"
    proposer: ProposerConfig = Field(default_factory=ProposerConfig)
    objectives: ObjectivesConfig = Field(default_factory=ObjectivesConfig)
    verification_stages: list[str] = Field(
        default_factory=lambda: [
            "compile_and_ir_xray",
            "roundtrip_parity_sampled_plus_worst_outliers",
            "try1_microbench",
            "full_shard_sha256_and_final_bench",
        ]
    )


def _resolve_manifest_path(base_dir: Path, raw_val: str | None) -> str | None:
    if raw_val is None:
        return None
    s = str(raw_val).strip()
    if not s:
        return None
    p = Path(s).expanduser()
    if not p.is_absolute():
        cand = base_dir / p
        if cand.exists():
            return str(cand.resolve())
    return s


def load_optimizer_manifest(path: str | Path) -> OptimizerManifest:
    manifest_file = Path(path).expanduser().resolve()
    base_dir = manifest_file.parent
    raw = json.loads(manifest_file.read_text(encoding="utf-8"))
    man = OptimizerManifest.model_validate(raw)
    man.checkpoint = _resolve_manifest_path(base_dir, man.checkpoint) or man.checkpoint
    man.baseline_kernel = _resolve_manifest_path(base_dir, man.baseline_kernel)
    man.proposer.tokenizer_path = _resolve_manifest_path(base_dir, man.proposer.tokenizer_path)
    return man
