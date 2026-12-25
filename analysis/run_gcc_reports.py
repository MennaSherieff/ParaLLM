"""Save GCC's automatic-loop-parallelization diagnostics for six kernels."""
import json
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/gcc_auto/local_wsl_20cpu"
KERNELS = ("array_sum", "vector_add", "matrix_multiply", "moving_average", "prefix_sum", "histogram")
OUT.mkdir(parents=True, exist_ok=True)
records = []
for kernel in KERNELS:
    with tempfile.TemporaryDirectory(prefix="parallm_gcc_") as temp:
        obj = Path(temp) / "kernel.o"
        report = OUT / f"{kernel}_parloops.txt"
        command = ["gcc", "-O3", "-ftree-parallelize-loops=4",
                   f"-fdump-tree-parloops-details={report}", "-c",
                   str(ROOT / f"benchmarks/sequential/{kernel}.c"), "-o", str(obj)]
        subprocess.run(command, check=True, capture_output=True, text=True)
        symbols = subprocess.run(["nm", str(obj)], check=True, capture_output=True, text=True).stdout
        has_parallel_runtime = "GOMP_parallel" in symbols
        records.append({"kernel": kernel, "parallel_runtime_call": has_parallel_runtime,
                        "report": report.name, "flags": "-O3 -ftree-parallelize-loops=4"})
        print(kernel, "GOMP_parallel=", has_parallel_runtime)
(OUT / "run.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
