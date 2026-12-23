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
    """
    Run a compiled test executable at multiple thread counts and repeat counts.

    Checks exit code and absence of "FAILED" in stdout.  Running at several
    thread counts exposes race conditions that only appear under parallelism;
    multiple repeats per thread count catch nondeterministic failures.

    Returns a dict compatible with M3's run_feedback_loop() contract:
      success (bool), message (str)
    plus diagnostic extras:
      failures (list), runs (int), passed (int)
    """
    if not Path(executable).is_file():
        return {
            "success": False,
            "message": f"Executable not found: {executable}",
            "failures": [],
            "runs": 0,
            "passed": 0,
        }

    failures = []
    total_runs = 0

    for threads in thread_counts:
        for repeat in range(1, repeats + 1):
            total_runs += 1
            env = {
                **os.environ,
                "OMP_NUM_THREADS": str(threads),
                "OMP_DYNAMIC": "FALSE",
            }

            try:
                proc = subprocess.run(
                    [executable],
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    env=env,
                )

                if proc.returncode != 0 or "FAILED" in proc.stdout:
                    output = (proc.stdout + proc.stderr).strip()
                    failures.append({
                        "threads": threads,
                        "repeat": repeat,
                        "returncode": proc.returncode,
                        "output": output[:800],
                    })

            except subprocess.TimeoutExpired:
                failures.append({
                    "threads": threads,
                    "repeat": repeat,
                    "returncode": None,
                    "output": f"Timed out after {timeout}s",
                })

            except OSError as exc:
                failures.append({
                    "threads": threads,
                    "repeat": repeat,
                    "returncode": None,
                    "output": f"OS error: {exc}",
                })

    passed = total_runs - len(failures)

    if not failures:
        return {
            "success": True,
            "message": (
                f"All {total_runs} runs passed "
                f"({len(thread_counts)} thread counts × {repeats} repeats)."
            ),
            "failures": [],
            "runs": total_runs,
            "passed": total_runs,
        }

    first = failures[0]
    if first["returncode"] is None:
        reason = first["output"]
    else:
        reason = f"exit {first['returncode']}"
        for line in first["output"].splitlines():
            if "FAILED" in line:
                reason = line.strip()
                break

    summary = (
        f"{len(failures)}/{total_runs} runs failed. "
        f"First failure: threads={first['threads']}, repeat={first['repeat']}, "
        f"reason: {reason}"
    )

    return {
        "success": False,
        "message": summary,
        "failures": failures,
        "runs": total_runs,
        "passed": passed,
    }


def save_validation_result(kernel, result, output_dir="results/validation"):
    """Persist a validation result dict to results/validation/{kernel}_{ts}.json."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = out / f"{kernel}_{stamp}.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return str(path)


class KernelValidator:
    """
    Callable validator compatible with M3's run_feedback_loop().

    Bind once, pass as the validator= argument:
        v = KernelValidator()
        result = run_feedback_loop("array_sum", validator=v)

    Customise thread_counts, repeats and timeout at construction time.
    """

    def __init__(
        self,
        thread_counts=DEFAULT_THREAD_COUNTS,
        repeats=DEFAULT_REPEATS,
        timeout=DEFAULT_TIMEOUT,
    ):
        self.thread_counts = thread_counts
        self.repeats = repeats
        self.timeout = timeout

    def __call__(self, executable):
        return validate(executable, self.thread_counts, self.repeats, self.timeout)
