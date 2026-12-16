"""Stage 1 Metal Shading Language (.metal) Compiler & AIR X-Ray Extractor."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass
class MetalIrXrayReport:
    compile_ok: bool
    metallib_path: Path | None = None
    air_ll_path: Path | None = None
    used_offline_toolchain: bool = False
    compiler_stderr: str = ""
    air_alloca_spills: int = 0
    air_cond_branches: int = 0
    air_vector_loads: int = 0
    air_threadgroup_barriers: int = 0

    def to_xray_text(self) -> str:
        if not self.compile_ok:
            return f"[STAGE 1 METAL COMPILE FAILED]\n{self.compiler_stderr.strip()[:1200]}"
        if not self.used_offline_toolchain:
            return "[STAGE 1 METAL AIR X-RAY] Deferred to runtime MTLDevice JIT compiler (offline MetalToolchain unavailable in current sandbox)"
        return (
            f"[STAGE 1 METAL AIR X-RAY] offline_metal=OK vec_loads={self.air_vector_loads} "
            f"alloca_spills={self.air_alloca_spills} cond_branches={self.air_cond_branches} "
            f"tg_barriers={self.air_threadgroup_barriers}"
        )


def resolve_metal_compiler_bin() -> tuple[str | None, str | None]:
    """Resolves (metal_bin, metallib_bin) via xcrun or xcodebuild -showComponent MetalToolchain -json."""
    # 1. Check xcodebuild -showComponent MetalToolchain -json
    try:
        proc = subprocess.run(
            ["/usr/bin/xcodebuild", "-showComponent", "MetalToolchain", "-json"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode == 0 and proc.stdout.strip().startswith("{"):
            info = json.loads(proc.stdout)
            tpath = info.get("toolchainSearchPath")
            if tpath:
                bin_dir = Path(tpath) / "Metal.xctoolchain" / "usr" / "bin"
                m_bin = bin_dir / "metal"
                ml_bin = bin_dir / "metallib"
                if m_bin.exists() and ml_bin.exists():
                    return str(m_bin), str(ml_bin)
    except Exception:
        pass

    # 2. Check standard xcrun -sdk macosx metal
    if shutil.which("xcrun"):
        try:
            ver = subprocess.run(
                ["/usr/bin/xcrun", "-sdk", "macosx", "metal", "--version"],
                capture_output=True,
                text=True,
                timeout=8,
            )
            if ver.returncode == 0:
                return "/usr/bin/xcrun_metal_shim", "/usr/bin/xcrun_metallib_shim"
        except Exception:
            pass

    return None, None


def compile_and_xray_metal(
    metal_source: str,
    work_dir: Path,
    stem: str = "candidate_metal",
    allow_runtime_fallback: bool = True,
) -> MetalIrXrayReport:
    work_dir.mkdir(parents=True, exist_ok=True)
    metal_path = work_dir / f"{stem}.metal"
    air_ll_path = work_dir / f"{stem}.air.ll"
    air_bc_path = work_dir / f"{stem}.air"
    metallib_path = work_dir / f"{stem}.metallib"
    metal_path.write_text(metal_source, encoding="utf-8")

    m_bin, ml_bin = resolve_metal_compiler_bin()
    if m_bin is None:
        if allow_runtime_fallback:
            # Perform lightweight static syntax sanity check and defer full compile to MTLDevice JIT
            if "kernel void" not in metal_source:
                return MetalIrXrayReport(
                    compile_ok=False,
                    compiler_stderr="Missing `kernel void` entrypoint in Metal shader source",
                )
            return MetalIrXrayReport(compile_ok=True, used_offline_toolchain=False)
        return MetalIrXrayReport(
            compile_ok=False,
            compiler_stderr="Offline MetalToolchain not accessible",
        )

    def _cmd_prefix(tool_bin: str, tool_name: str) -> list[str]:
        if tool_bin.endswith("_shim"):
            return ["/usr/bin/xcrun", "-sdk", "macosx", tool_name]
        return [tool_bin]

    # 1. Emit human-readable LLVM/AIR text IR (-S -emit-llvm) for X-Ray diagnostics
    ll_cmd = _cmd_prefix(m_bin, "metal") + [
        "-O3",
        "-std=metal3.1",
        "-S",
        "-emit-llvm",
        str(metal_path),
        "-o",
        str(air_ll_path),
    ]
    ll_proc = subprocess.run(ll_cmd, capture_output=True, text=True)
    if ll_proc.returncode != 0:
        return MetalIrXrayReport(
            compile_ok=False,
            used_offline_toolchain=True,
            compiler_stderr=ll_proc.stderr,
        )

    # 2. Emit binary .air + .metallib
    bc_cmd = _cmd_prefix(m_bin, "metal") + [
        "-O3",
        "-std=metal3.1",
        "-c",
        str(metal_path),
        "-o",
        str(air_bc_path),
    ]
    bc_proc = subprocess.run(bc_cmd, capture_output=True, text=True)
    if bc_proc.returncode != 0:
        return MetalIrXrayReport(
            compile_ok=False,
            used_offline_toolchain=True,
            compiler_stderr=bc_proc.stderr,
        )

    lib_cmd = _cmd_prefix(ml_bin or "", "metallib") + [str(air_bc_path), "-o", str(metallib_path)]
    lib_proc = subprocess.run(lib_cmd, capture_output=True, text=True)
    if lib_proc.returncode != 0:
        return MetalIrXrayReport(
            compile_ok=False,
            used_offline_toolchain=True,
            compiler_stderr=lib_proc.stderr,
        )

    ir_text = air_ll_path.read_text(encoding="utf-8", errors="replace")
    allocas = len(re.findall(r"\balloca\b", ir_text))
    cond_brs = len(re.findall(r"\bbr\s+i1\b", ir_text))
    vec_loads = len(re.findall(r"\bload\s+<\d+\s+x\s+", ir_text))
    barriers = len(re.findall(r"air\.wg\.barrier", ir_text))

    return MetalIrXrayReport(
        compile_ok=True,
        metallib_path=metallib_path,
        air_ll_path=air_ll_path,
        used_offline_toolchain=True,
        compiler_stderr=ll_proc.stderr,
        air_alloca_spills=allocas,
        air_cond_branches=cond_brs,
        air_vector_loads=vec_loads,
        air_threadgroup_barriers=barriers,
    )
