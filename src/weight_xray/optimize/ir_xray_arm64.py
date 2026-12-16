"""Stage 1 ARM64 NEON Compiler & Assembly X-Ray Extractor."""

from __future__ import annotations

import re
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Arm64IrXrayReport:
    compile_ok: bool
    dylib_path: Path | None = None
    asm_path: Path | None = None
    compiler_stderr: str = ""
    vectorized_loops: int = 0
    missed_vector_loops: int = 0
    neon_q_instructions: int = 0
    neon_opcode_counts: dict[str, int] = field(default_factory=dict)
    sp_spill_stores: int = 0
    sp_spill_loads: int = 0
    inner_branch_count: int = 0
    estimated_unroll_factor: int = 1

    def to_xray_text(self) -> str:
        if not self.compile_ok:
            return f"[STAGE 1 ARM64 COMPILE FAILED]\n{self.compiler_stderr.strip()[:1200]}"
        ops = ", ".join(f"{k}:{v}" for k, v in sorted(self.neon_opcode_counts.items(), key=lambda x: -x[1])[:8])
        return (
            f"[STAGE 1 ARM64 NEON ASM X-RAY] q_simd_ops={self.neon_q_instructions} "
            f"unroll~={self.estimated_unroll_factor}x vec_loops={self.vectorized_loops} "
            f"spills(str/ldr)={self.sp_spill_stores}/{self.sp_spill_loads} "
            f"branches={self.inner_branch_count} | ops=[{ops}]"
        )


_NEON_MNEMONICS = {
    "ld1", "ld2", "ld3", "ld4", "ldr", "ldp",
    "st1", "st2", "st3", "st4", "str", "stp",
    "tbl", "tbx", "ushr", "sshr", "shl", "ushl", "sri", "sli",
    "and", "orr", "eor", "bic", "add", "sub", "uzp1", "uzp2", "zip1", "zip2",
    "dup", "movi", "cmeq", "uminv",
}


def compile_and_xray_arm64(source_code: str, work_dir: Path, stem: str = "candidate") -> Arm64IrXrayReport:
    work_dir.mkdir(parents=True, exist_ok=True)
    src_path = work_dir / f"{stem}.cpp"
    asm_path = work_dir / f"{stem}.s"
    dylib_path = work_dir / f"lib{stem}.dylib"
    src_path.write_text(source_code, encoding="utf-8")

    # 1. Emit optimized ARM64 assembly + vectorizer remarks
    asm_cmd = [
        "/usr/bin/clang++",
        "-std=c++20",
        "-O3",
        "-mcpu=native",
        "-fno-math-errno",
        "-Rpass=loop-vectorize",
        "-Rpass-missed=loop-vectorize",
        "-S",
        str(src_path),
        "-o",
        str(asm_path),
    ]
    asm_proc = subprocess.run(asm_cmd, capture_output=True, text=True)
    if asm_proc.returncode != 0:
        return Arm64IrXrayReport(compile_ok=False, compiler_stderr=asm_proc.stderr)

    # 2. Build shared library (.dylib) for Stage 2-4 execution
    dylib_cmd = [
        "/usr/bin/clang++",
        "-std=c++20",
        "-O3",
        "-mcpu=native",
        "-fno-math-errno",
        "-dynamiclib",
        str(src_path),
        "-o",
        str(dylib_path),
    ]
    dy_proc = subprocess.run(dylib_cmd, capture_output=True, text=True)
    if dy_proc.returncode != 0:
        return Arm64IrXrayReport(compile_ok=False, compiler_stderr=dy_proc.stderr)

    remarks = asm_proc.stderr
    vec_loops = len(re.findall(r"vectorized loop", remarks))
    missed_loops = len(re.findall(r"loop not vectorized", remarks))

    asm_text = asm_path.read_text(encoding="utf-8", errors="replace")
    # Isolate hot unpack function body `_wxray_unpack_expert_neon:` until `.cfi_endproc` or next `globl`
    fn_match = re.search(
        r"_wxray_unpack_expert_neon:.*?(?:\.cfi_endproc|;-- End function|\Z)",
        asm_text,
        flags=re.DOTALL,
    )
    hot_body = fn_match.group(0) if fn_match else asm_text

    op_counter: Counter[str] = Counter()
    neon_q_ops = 0
    spill_str = 0
    spill_ldr = 0
    branches = 0
    vst_count_in_main_loop = 0

    for raw_line in hot_body.splitlines():
        line = raw_line.strip()
        if not line or line.startswith((".", ";", "//")) or line.endswith(":"):
            continue
        parts = line.split(None, 1)
        mnem = parts[0].split(".")[0].lower()
        operands = parts[1] if len(parts) > 1 else ""

        is_vec_reg = bool(re.search(r"\b(v\d+\.(?:16b|8b|8h|4s|2d)|q\d+)\b", operands))
        if is_vec_reg:
            neon_q_ops += 1
            if mnem in _NEON_MNEMONICS:
                op_counter[mnem] += 1
            if mnem in ("st1", "st2", "st4", "str", "stp"):
                vst_count_in_main_loop += 1
        elif mnem == "tbl":
            neon_q_ops += 1
            op_counter["tbl"] += 1

        # Stack frame spill detection (excluding prologue/epilogue callee-saved pushes with `!` or post-index)
        if "[sp" in operands and "!" not in operands and "], #" not in operands:
            if mnem in ("str", "stp", "stur"):
                spill_str += 1
            elif mnem in ("ldr", "ldp", "ldur"):
                spill_ldr += 1

        if mnem.startswith("b.") or mnem in ("cbz", "cbnz", "tbz", "tbnz"):
            branches += 1

    est_unroll = max(1, min(16, vst_count_in_main_loop))
    return Arm64IrXrayReport(
        compile_ok=True,
        dylib_path=dylib_path,
        asm_path=asm_path,
        compiler_stderr=remarks,
        vectorized_loops=vec_loops,
        missed_vector_loops=missed_loops,
        neon_q_instructions=neon_q_ops,
        neon_opcode_counts=dict(op_counter),
        sp_spill_stores=spill_str,
        sp_spill_loads=spill_ldr,
        inner_branch_count=branches,
        estimated_unroll_factor=est_unroll,
    )
