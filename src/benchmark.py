"""M5: build and time one implementation of a kernel (V1-V5)."""
import json
import os
import statistics
import subprocess
from pathlib import Path

from src.compiler import compile_code, get_compile_flags

ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / "benchmarks/driver/timing_driver.c"

KERNELS = ["vector_add", "matrix_multiply", "array_sum",
           "moving_average", "prefix_sum", "histogram"]
SIZES = {k: {"small": 10_000, "medium": 1_000_000, "large": 10_000_000} for k in KERNELS}
SIZES["matrix_multiply"] = {"small": 128, "medium": 512, "large": 1024}


class BuildError(RuntimeError):
    pass


def _run(command):
    result = compile_code(command, timeout=120)
    if not result["success"]:
        raise BuildError(result["stderr"])


def build(kernel, method, build_dir, threads=1, candidate=None):
    """Return (executable, parallelized). `parallelized` is only meaningful for V2."""
    out = Path(build_dir)
    out.mkdir(parents=True, exist_ok=True)
    seq = ROOT / f"benchmarks/sequential/{kernel}.c"
    include = ["-I", str(ROOT / "benchmarks/sequential")]
    seq_obj, kernel_obj, driver_obj = out / "seq.o", out / "kernel.o", out / "driver.o"
    exe = out / "bench.exe"

    # The reference and the driver never receive automatic-parallelization flags.
    _run(["gcc", "-O3", "-c", str(seq), "-o", str(seq_obj)])

    defines = [f"-DK_{kernel.upper()}"]
    objects = [seq_obj]
    parallelized = None

    if method == "V1":
        defines.append("-DCALL_SEQ")
    else:
        flags = get_compile_flags(method, threads)
        if method == "V2":
            source, flags = seq, flags + [f"-D{kernel}_seq={kernel}_omp"]
        elif method == "V3":
            source = ROOT / f"benchmarks/manual_openmp/{kernel}_omp.c"
        else:
            if candidate is None:
                raise ValueError("V4/V5 need a candidate file.")
            source = ROOT / candidate
        _run(["gcc", *flags, *include, "-c", str(source), "-o", str(kernel_obj)])
        objects.append(kernel_obj)
        if method == "V2":
            symbols = subprocess.run(["nm", str(kernel_obj)], capture_output=True, text=True).stdout
            parallelized = "GOMP_parallel" in symbols

    _run(["gcc", "-O3", "-fopenmp", *defines, "-c", str(DRIVER), "-o", str(driver_obj)])
    _run(["gcc", "-fopenmp", str(driver_obj), *map(str, objects), "-lm", "-o", str(exe)])
    return str(exe), parallelized


def measure(executable, size, threads, seed=42, runs=5, timeout=900):
    """Run one warm-up plus `runs` timed repetitions."""
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), OMP_DYNAMIC="FALSE")
    try:
        proc = subprocess.run([executable, str(size), str(seed), str(runs)],
                              capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return {"ok": False, "reason": "timeout", "times": []}
    if proc.returncode != 0:
        return {"ok": False, "reason": f"exit {proc.returncode}: {proc.stderr.strip()[:200]}", "times": []}
    data = json.loads(proc.stdout)
    times = data["times_s"]
    return {"ok": data["correct"], "reason": "" if data["correct"] else "wrong result",
            "times": times, "median": statistics.median(times),
            "min": min(times), "max": max(times)}
