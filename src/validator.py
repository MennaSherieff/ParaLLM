import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

DEFAULT_THREAD_COUNTS = (1, 2, 4, 8)
DEFAULT_REPEATS = 3
DEFAULT_TIMEOUT = 30


def validate(executable, thread_counts=DEFAULT_THREAD_COUNTS,
             repeats=DEFAULT_REPEATS, timeout=DEFAULT_TIMEOUT):
    """Run compiled test binary at multiple thread counts; return success/message dict."""

    if not Path(executable).is_file():
        return {
            "success": False,
            "message": "Executable not found: " + executable,
            "failures": [],
            "runs": 0,
            "passed": 0,
        }

    failures = []
    total_runs = 0

    for threads in thread_counts:
        for repeat in range(1, repeats + 1):
            total_runs += 1

            env = os.environ.copy()
            env["OMP_NUM_THREADS"] = str(threads)
            env["OMP_DYNAMIC"] = "FALSE"

            try:
                proc = subprocess.run(
                    [executable],
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    env=env,
                )

                failed = proc.returncode != 0 or "FAILED" in proc.stdout

                if failed:
                    output = proc.stdout + proc.stderr
                    failures.append({
                        "threads": threads,
                        "repeat": repeat,
                        "returncode": proc.returncode,
                        "output": output.strip()[:800],
                    })

            except subprocess.TimeoutExpired:
                failures.append({
                    "threads": threads,
                    "repeat": repeat,
                    "returncode": None,
                    "output": "Timed out after " + str(timeout) + "s",
                })

            except OSError as exc:
                failures.append({
                    "threads": threads,
                    "repeat": repeat,
                    "returncode": None,
                    "output": "OS error: " + str(exc),
                })

    passed = total_runs - len(failures)

    if not failures:
        return {
            "success": True,
            "message": "All " + str(total_runs) + " runs passed.",
            "failures": [],
            "runs": total_runs,
            "passed": total_runs,
        }

    first = failures[0]

    if first["returncode"] is None:
        reason = first["output"]
    else:
        reason = "exit " + str(first["returncode"])
        for line in first["output"].splitlines():
            if "FAILED" in line:
                reason = line.strip()
                break

    message = (str(len(failures)) + "/" + str(total_runs) + " runs failed. "
               + "threads=" + str(first["threads"])
               + ", repeat=" + str(first["repeat"])
               + ": " + reason)

    return {
        "success": False,
        "message": message,
        "failures": failures,
        "runs": total_runs,
        "passed": passed,
    }


def save_validation_result(kernel, result, output_dir="results/validation"):
    """Save validation result dict as JSON to results/validation/."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = out / (kernel + "_" + stamp + ".json")
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return str(path)


class KernelValidator:
    """Callable validator for M3's run_feedback_loop(validator=...) contract."""

    def __init__(self, thread_counts=DEFAULT_THREAD_COUNTS,
                 repeats=DEFAULT_REPEATS, timeout=DEFAULT_TIMEOUT):
        self.thread_counts = thread_counts
        self.repeats = repeats
        self.timeout = timeout

    def __call__(self, executable):
        return validate(executable, self.thread_counts, self.repeats, self.timeout)
