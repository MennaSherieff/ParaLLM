import os
import subprocess
import tempfile
from pathlib import Path

KERNELS = ["array_sum", "vector_add", "matrix_multiply",
           "moving_average", "prefix_sum", "histogram"]


def profile_kernel(kernel, output_dir="results/profiling", timeout=120):
    """Compile sequential kernel with -pg, run it, save gprof report."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # matrix_multiply benchmark driver has a different filename
    if kernel == "matrix_multiply":
        bench = "tests/benchmark_matrix_mult.c"
    else:
        bench = "tests/benchmark_" + kernel + ".c"

    if Path(bench).is_file():
        driver = bench
    else:
        driver = "tests/test_" + kernel + ".c"

    seq_file = "benchmarks/sequential/" + kernel + ".c"

    if not Path(driver).is_file():
        return {
            "success": False,
            "report_file": None,
            "message": "No driver file found for '" + kernel + "'.",
        }

    if not Path(seq_file).is_file():
        return {
            "success": False,
            "report_file": None,
            "message": "Sequential source not found: " + seq_file,
        }

    with tempfile.TemporaryDirectory(prefix="profile_" + kernel + "_") as tmpdir:
        binary = os.path.join(tmpdir, kernel + "_profile")
        gmon = os.path.join(tmpdir, "gmon.out")

        # Alias omp function to seq so only sequential code is profiled.
        compile_cmd = [
            "gcc", "-O2", "-pg",
            "-D" + kernel + "_omp=" + kernel + "_seq",
            driver, seq_file,
            "-fopenmp", "-lm",
            "-o", binary,
        ]

        try:
            comp = subprocess.run(compile_cmd, capture_output=True,
                                  text=True, timeout=60)
        except FileNotFoundError:
            return {"success": False, "report_file": None,
                    "message": "gcc not found."}
        except subprocess.TimeoutExpired:
            return {"success": False, "report_file": None,
                    "message": "Compilation timed out."}

        if comp.returncode != 0:
            return {
                "success": False,
                "report_file": None,
                "message": "Compilation failed:\n" + comp.stderr.strip(),
            }

        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["OMP_DYNAMIC"] = "FALSE"

        try:
            run = subprocess.run([binary], capture_output=True, text=True,
                                 timeout=timeout, env=env, cwd=tmpdir)
        except subprocess.TimeoutExpired:
            return {"success": False, "report_file": None,
                    "message": "Binary timed out after " + str(timeout) + "s."}

        if run.returncode != 0:
            return {
                "success": False,
                "report_file": None,
                "message": "Binary failed (exit " + str(run.returncode) + ").",
            }

        if not Path(gmon).is_file():
            return {
                "success": False,
                "report_file": None,
                "message": "gmon.out not generated; workload may be too small.",
            }

        try:
            gp = subprocess.run(["gprof", binary, gmon],
                                capture_output=True, text=True, timeout=30)
        except FileNotFoundError:
            return {"success": False, "report_file": None,
                    "message": "gprof not found. Install binutils."}
        except subprocess.TimeoutExpired:
            return {"success": False, "report_file": None,
                    "message": "gprof timed out."}

        if gp.returncode != 0:
            return {
                "success": False,
                "report_file": None,
                "message": "gprof failed:\n" + gp.stderr.strip(),
            }

        report_file = output_dir / (kernel + "_gprof.txt")
        report_file.write_text(gp.stdout, encoding="utf-8")

        return {
            "success": True,
            "report_file": str(report_file),
            "message": "Profile saved to " + str(report_file),
        }
