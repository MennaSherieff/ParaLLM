"""Profile sequential kernels with the shared medium-size driver."""
import json
import os
import platform
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/profiling/local_wsl_20cpu"
KERNELS = ("array_sum", "vector_add", "matrix_multiply", "moving_average", "prefix_sum", "histogram")


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for kernel in KERNELS:
        size = 512 if kernel == "matrix_multiply" else (
            1_000_000 if kernel == "moving_average" else 10_000_000)
        runs = 5 if kernel in ("matrix_multiply", "moving_average") else 50
        with tempfile.TemporaryDirectory(prefix="parallm_profile_") as temp:
            binary = Path(temp) / "profile"
            cmd = ["gcc", "-O2", "-pg", "-fopenmp", "-DCALL_SEQ",
                   f"-DK_{kernel.upper()}", str(ROOT / "benchmarks/driver/timing_driver.c"),
                   str(ROOT / f"benchmarks/sequential/{kernel}.c"), "-lm", "-o", str(binary)]
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            env = dict(os.environ, OMP_NUM_THREADS="1", OMP_DYNAMIC="FALSE")
            subprocess.run([str(binary), str(size), "42", str(runs)], cwd=temp, env=env,
                           check=True, capture_output=True, text=True, timeout=180)
            profile = subprocess.run(["gprof", str(binary), str(Path(temp) / "gmon.out")],
                                     check=True, capture_output=True, text=True)
            path = OUT / f"{kernel}_gprof.txt"
            path.write_text(profile.stdout, encoding="utf-8")
            records.append({"kernel": kernel, "size": size, "runs": runs, "report": path.name})
            print(kernel, "profiled", flush=True)
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), "")
    (OUT / "run.json").write_text(json.dumps({"os": platform.platform(), "cpu": cpu,
        "gcc": subprocess.run(["gcc", "--version"], capture_output=True, text=True).stdout.splitlines()[0],
        "method": "gcc -O2 -pg; shared timing driver; sequential only; seed 42; one warmup",
        "profiles": records}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run()
