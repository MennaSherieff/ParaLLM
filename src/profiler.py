import os
import subprocess
import tempfile
from pathlib import Path

KERNELS = [
    "array_sum",
    "vector_add",
    "matrix_multiply",
    "moving_average",
    "prefix_sum",
    "histogram",
]

# Benchmark drivers use a different filename for matrix_multiply
_BENCHMARK_DRIVER = {
    "matrix_multiply": "tests/benchmark_matrix_mult.c",
}


def _driver_path(kernel):
    """Return the benchmark driver C file for the kernel, or fall back to the test file."""
    bench = _BENCHMARK_DRIVER.get(kernel, f"tests/benchmark_{kernel}.c")
    if Path(bench).is_file():
        return bench
    fallback = f"tests/test_{kernel}.c"
    if Path(fallback).is_file():
        return fallback
    return None


def profile_kernel(kernel, output_dir="results/profiling", timeout=120):
    """
    Compile the sequential kernel with Gprof instrumentation (-O2 -pg), run the
    benchmark driver, then produce and save the gprof report.

    The omp variant is aliased to the seq variant at compile time so only
    sequential code executes; this keeps the profile focused on the sequential
    kernel as required by the execution plan.

    Returns:
        {
            "success":      bool,
            "report_file":  str | None,
            "message":      str,
            "flat_profile": str   (first lines of gprof output, on success only)
        }
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    driver = _driver_path(kernel)
    seq_file = Path(f"benchmarks/sequential/{kernel}.c")

    if driver is None:
        return {
            "success": False,
            "report_file": None,
            "message": f"No driver file found for kernel '{kernel}'.",
        }

    if not seq_file.is_file():
        return {
            "success": False,
            "report_file": None,
            "message": f"Sequential source not found: {seq_file}",
        }

    with tempfile.TemporaryDirectory(prefix=f"profile_{kernel}_") as tmpdir:
        binary = os.path.join(tmpdir, f"{kernel}_profile")
        gmon = os.path.join(tmpdir, "gmon.out")

        # -D{kernel}_omp={kernel}_seq aliases the omp symbol to seq so the
        # driver exercises only sequential code (matches M3's V1 strategy).
        # -fopenmp is kept for the linker because benchmark drivers use
        # omp_set_num_threads / omp_set_dynamic.
        compile_cmd = [
            "gcc",
            "-O2", "-pg",
            f"-D{kernel}_omp={kernel}_seq",
            driver,
            str(seq_file),
            "-fopenmp",
            "-lm",
            "-o", binary,
        ]

        try:
            comp = subprocess.run(
                compile_cmd, capture_output=True, text=True, timeout=60
            )
        except FileNotFoundError:
            return {
                "success": False,
                "report_file": None,
                "message": "gcc not found. Install GCC with OpenMP support.",
            }
        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "report_file": None,
                "message": "Compilation timed out.",
            }

        if comp.returncode != 0:
            return {
                "success": False,
                "report_file": None,
                "message": f"Compilation failed:\n{comp.stderr.strip()}",
            }

        # Run under a single thread so only sequential work is profiled.
        env = {**os.environ, "OMP_NUM_THREADS": "1", "OMP_DYNAMIC": "FALSE"}
        try:
            run = subprocess.run(
                [binary],
                capture_output=True,
                text=True,
                timeout=timeout,
                env=env,
                cwd=tmpdir,     # gmon.out is written to cwd
            )
        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "report_file": None,
                "message": f"Binary timed out after {timeout}s.",
            }

        if run.returncode != 0:
            return {
                "success": False,
                "report_file": None,
                "message": (
                    f"Binary failed (exit {run.returncode}):\n"
                    f"{run.stdout[:400]}"
                ),
            }

        if not Path(gmon).is_file():
            return {
                "success": False,
                "report_file": None,
                "message": (
                    "gmon.out not generated. "
                    "The kernel may run too fast for Gprof to collect samples. "
                    "Increase the workload size in the driver and retry."
                ),
            }

        try:
            gp = subprocess.run(
                ["gprof", binary, gmon],
                capture_output=True,
                text=True,
                timeout=30,
            )
        except FileNotFoundError:
            return {
                "success": False,
                "report_file": None,
                "message": "gprof not found. Install binutils.",
            }
        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "report_file": None,
                "message": "gprof timed out.",
            }

        if gp.returncode != 0:
            return {
                "success": False,
                "report_file": None,
                "message": f"gprof failed:\n{gp.stderr.strip()}",
            }

        report_file = output_dir / f"{kernel}_gprof.txt"
        report_file.write_text(gp.stdout, encoding="utf-8")

        return {
            "success": True,
            "report_file": str(report_file),
            "message": f"Profile saved to {report_file}",
            "flat_profile": _flat_profile(gp.stdout),
        }


def profile_all_kernels(output_dir="results/profiling", timeout=120):
    """Profile all six sequential kernels and return a dict keyed by kernel name."""
    return {
        k: profile_kernel(k, output_dir=output_dir, timeout=timeout)
        for k in KERNELS
    }


def _flat_profile(text):
    """Extract the flat-profile section from gprof output (up to 25 lines)."""
    lines, in_flat = [], False
    for line in text.splitlines():
        if "Flat profile:" in line:
            in_flat = True
        if in_flat:
            lines.append(line)
            if len(lines) > 25:
                break
    return "\n".join(lines)
