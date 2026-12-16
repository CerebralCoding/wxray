"""Tests for optional exact local tokenizer counting in render_xray and ProposerConfig."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

if "weight_xray._wxray_core" not in sys.modules:
    try:
        import weight_xray._wxray_core  # noqa: F401
    except ImportError:
        sys.modules["weight_xray._wxray_core"] = SimpleNamespace()

import weight_xray.render_xray as rx
from weight_xray.optimize.manifest import ProposerConfig, load_optimizer_manifest


def test_estimate_token_count_fallback_and_exact_tokenizer(monkeypatch, tmp_path: Path) -> None:
    text = "L0.E12.up | bpw=1.875 | 38.4 GB/s"
    est = rx.estimate_token_count(text)
    assert est == max(1, int(len(text) / 3.2))
    # Empty or whitespace tokenizer_path falls back cleanly instead of resolving Path("") -> "."
    assert rx.estimate_token_count(text, "") == est
    assert rx.estimate_token_count(text, "   ") == est

    fake_tok_file = tmp_path / "tokenizer.json"
    fake_tok_file.write_text(json.dumps({"version": "1.0"}), encoding="utf-8")

    calls = {"compile": 0, "encode": 0, "no_trunc": 0}

    class FakeCompiled:
        def encode(self, s: str, add_special_tokens: bool = False):
            assert add_special_tokens is False
            calls["encode"] += 1
            return SimpleNamespace(ids=s.split())

        def decode(self, ids: list[str], skip_special_tokens: bool = False) -> str:
            return " ".join(ids)

    class FakeTokenizer:
        def no_truncation(self):
            calls["no_trunc"] += 1

        def no_padding(self):
            pass

        def compile(self):
            calls["compile"] += 1
            return FakeCompiled()

    rx._TOKENIZER_CACHE.clear()
    monkeypatch.setitem(
        sys.modules,
        "tokenizers",
        SimpleNamespace(Tokenizer=SimpleNamespace(from_file=lambda p: FakeTokenizer())),
    )

    n1 = rx.estimate_token_count(text, tmp_path)
    n2 = rx.estimate_token_count(text, fake_tok_file)
    assert n1 == len(text.split())
    assert n2 == n1
    assert calls["no_trunc"] == 1
    assert calls["compile"] == 1
    assert calls["encode"] == 2

    # Exact token-level slicing
    trimmed = rx.truncate_text_to_tokens("one two three four five", 3, tmp_path)
    assert trimmed == "one two three"
    assert rx.truncate_text_to_tokens("one two", 0, tmp_path) == ""

    # Relative path resolution against optimizer.json parent directory
    sub = tmp_path / "cfg"
    sub.mkdir()
    mpath = sub / "optimizer.json"
    mpath.write_text(
        json.dumps(
            {
                "checkpoint": "../tokenizer.json",
                "tensor_group": "layers.*.mlp",
                "proposer": {"tokenizer_path": ".."},
            }
        ),
        encoding="utf-8",
    )
    loaded = load_optimizer_manifest(mpath)
    assert loaded.proposer.tokenizer_path == str(tmp_path.resolve())
    assert ProposerConfig(tokenizer_path=str(tmp_path)).tokenizer_path == str(tmp_path)
