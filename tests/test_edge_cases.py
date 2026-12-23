"""
M4 negative / edge-case tests for src/validator.py.

Covers the failure modes that the execution plan specifically calls out:
  - Incorrect reductions (wrong numerical output)
  - Unsafe prefix sums (loop-carried dependency violated under parallelism)
  - Out-of-bounds / memory errors exposed by crash exit codes
  - Race conditions on histogram (conflicting writes)
  - Thread-count boundary: single-threaded path still validated
  - Empty thread_counts list
  - Custom thread_counts and repeat count reach expected run total
  - Validator is deterministic (same input → same output)
  - Failure details contain per-run metadata (threads, repeat, returncode, output)

Real compilation tests are gated behind a GCC availability check.
"""

import subprocess
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from src.validator import validate, KernelValidator
from src.compiler import compile_kernel


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _proc(returncode=0, stdout="All tests PASSED\n", stderr=""):
    return subprocess.CompletedProcess(
        args=[], returncode=returncode, stdout=stdout, stderr=stderr
    )


def _fake_validate(return_value=None, side_effect=None,
                   thread_counts=(1,), repeats=1, timeout=30):
    """Run validate() with Path.is_file mocked to True (no real file needed)."""
    is_file_patch = patch("src.validator.Path.is_file", return_value=True)
    if side_effect is not None:
        run_patch = patch("src.validator.subprocess.run", side_effect=side_effect)
    else:
        run_patch = patch("src.validator.subprocess.run", return_value=return_value or _proc())

    with is_file_patch, run_patch:
        return validate("/fake/binary", thread_counts=thread_counts,
                        repeats=repeats, timeout=timeout)


# ---------------------------------------------------------------------------
# Incorrect reduction (wrong numerical result)
# ---------------------------------------------------------------------------

def test_incorrect_reduction_detected():
    """Binary that outputs wrong reduction answer must fail."""
    stdout = "Single element: PASSED\nFAILED: incorrect reduction result\n"
    result = _fake_validate(return_value=_proc(returncode=1, stdout=stdout))
    assert result["success"] is False
    assert any("FAILED" in f["output"] for f in result["failures"])


def test_incorrect_reduction_in_stdout_only():
    """Exit code 0 but 'FAILED' in stdout still triggers failure."""
    result = _fake_validate(
        return_value=_proc(returncode=0, stdout="FAILED: sum mismatch\n"),
        thread_counts=(4,),
    )
    assert result["success"] is False


# ---------------------------------------------------------------------------
# Unsafe prefix sum (loop-carried dependency violated at > 1 thread)
# ---------------------------------------------------------------------------

def test_unsafe_prefix_sum_passes_at_1_thread_fails_at_4():
    """
    Simulates an unsafe parallel prefix-sum: 1 thread passes,
    4 threads produces a wrong result.  Validator must catch the
    failure that only appears under parallelism.
    """
    def thread_aware_run(cmd, **kwargs):
        threads = int(kwargs["env"]["OMP_NUM_THREADS"])
        if threads > 1:
            return _proc(returncode=1, stdout="FAILED: prefix sum mismatch\n")
        return _proc()

    result = _fake_validate(side_effect=thread_aware_run, thread_counts=(1, 4), repeats=1)
    assert result["success"] is False
    failed_threads = [f["threads"] for f in result["failures"]]
    assert 4 in failed_threads
    assert 1 not in failed_threads


# ---------------------------------------------------------------------------
# Out-of-bounds / memory error (non-zero exit, possibly with stderr)
# ---------------------------------------------------------------------------

def test_out_of_bounds_access_detected():
    """Segfault or bad-access exit code is treated as a failure."""
    # Exit code -11 (SIGSEGV on POSIX) or non-zero returncode on Windows
    result = _fake_validate(
        return_value=_proc(returncode=-11, stdout="", stderr="Segmentation fault"),
    )
    assert result["success"] is False
    assert result["failures"][0]["returncode"] == -11


# ---------------------------------------------------------------------------
# Race condition on histogram (conflicting writes without atomics)
# ---------------------------------------------------------------------------

def test_race_condition_detected_at_high_thread_count():
    """
    Histogram with a race condition: passes at 1 thread, fails at 8 threads.
    """
    def race_run(cmd, **kwargs):
        threads = int(kwargs["env"]["OMP_NUM_THREADS"])
        if threads >= 8:
            return _proc(returncode=1, stdout="FAILED: histogram mismatch\n")
        return _proc()

    result = _fake_validate(
        side_effect=race_run, thread_counts=(1, 2, 4, 8), repeats=1
    )
    assert result["success"] is False
    failed = [f["threads"] for f in result["failures"]]
    assert 8 in failed
    assert 1 not in failed


# ---------------------------------------------------------------------------
# Thread-count boundary: single-threaded path still validated
# ---------------------------------------------------------------------------

def test_single_thread_validation_included():
    """thread_counts=(1,) is a valid configuration and must be exercised."""
    result = _fake_validate(thread_counts=(1,), repeats=1)
    assert result["success"] is True
    assert result["runs"] == 1


# ---------------------------------------------------------------------------
# Empty thread_counts
# ---------------------------------------------------------------------------

def test_empty_thread_counts_returns_success_with_zero_runs():
    """No thread counts → nothing to test → vacuous success."""
    with patch("src.validator.Path.is_file", return_value=True):
        result = validate("/fake/binary", thread_counts=(), repeats=1)
    assert result["success"] is True
    assert result["runs"] == 0


# ---------------------------------------------------------------------------
# Custom thread_counts and repeat count
# ---------------------------------------------------------------------------

def test_custom_thread_and_repeat_count_reaches_expected_total():
    call_count = [0]

    def counter(cmd, **kwargs):
        call_count[0] += 1
        return _proc()

    result = _fake_validate(side_effect=counter, thread_counts=(1, 2, 4), repeats=5)
    assert result["runs"] == 15      # 3 thread counts × 5 repeats
    assert call_count[0] == 15


# ---------------------------------------------------------------------------
# Determinism: same input, same output
# ---------------------------------------------------------------------------

def test_validator_is_deterministic():
    with patch("src.validator.Path.is_file", return_value=True), \
         patch("src.validator.subprocess.run", return_value=_proc()):
        r1 = validate("/fake/binary", thread_counts=(1, 4), repeats=2)
        r2 = validate("/fake/binary", thread_counts=(1, 4), repeats=2)
    assert r1["success"] == r2["success"]
    assert r1["runs"] == r2["runs"]


# ---------------------------------------------------------------------------
# Failure detail schema
# ---------------------------------------------------------------------------

def test_failure_entries_have_required_fields():
    result = _fake_validate(
        return_value=_proc(returncode=1, stdout="FAILED: oops"),
        thread_counts=(4,),
    )
    assert result["failures"]
    for entry in result["failures"]:
        assert "threads" in entry
        assert "repeat" in entry
        assert "returncode" in entry
        assert "output" in entry


def test_failure_message_includes_first_failure_threads():
    result = _fake_validate(
        return_value=_proc(returncode=1, stdout="FAILED: wrong output"),
        thread_counts=(2,),
    )
    assert "threads=2" in result["message"]


# ---------------------------------------------------------------------------
# KernelValidator forwards custom parameters
# ---------------------------------------------------------------------------

def test_kernel_validator_uses_custom_thread_counts():
    seen = []

    def capture(cmd, **kwargs):
        seen.append(kwargs["env"]["OMP_NUM_THREADS"])
        return _proc()

    v = KernelValidator(thread_counts=(3, 6), repeats=1)
    with patch("src.validator.Path.is_file", return_value=True), \
         patch("src.validator.subprocess.run", side_effect=capture):
        v("/fake/binary")

    assert seen == ["3", "6"]


def test_kernel_validator_uses_custom_repeats():
    call_count = [0]

    def counter(cmd, **kwargs):
        call_count[0] += 1
        return _proc()

    v = KernelValidator(thread_counts=(1,), repeats=7)
    with patch("src.validator.Path.is_file", return_value=True), \
         patch("src.validator.subprocess.run", side_effect=counter):
        v("/fake/binary")

    assert call_count[0] == 7


# ---------------------------------------------------------------------------
# Real compilation negative tests (require GCC)
# ---------------------------------------------------------------------------

def gcc_available():
    try:
        subprocess.run(["gcc", "--version"], capture_output=True, timeout=5)
        return True
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


requires_gcc = pytest.mark.skipif(
    not gcc_available(), reason="GCC not available"
)


@requires_gcc
def test_broken_c_binary_fails_validation():
    """
    Compile a C program whose _omp function always returns the wrong answer,
    then confirm the validator rejects it.
    """
    kernel_name = "array_sum"

    with tempfile.TemporaryDirectory() as tmpdir:
        broken_omp = Path(tmpdir) / "array_sum_omp.c"
        broken_omp.write_text(
            '#include "../benchmarks/common/array_sum.h"\n'
            "double array_sum_omp(const double *input, size_t n) {\n"
            "    return -99999.0;  /* always wrong */\n"
            "}\n",
            encoding="utf-8",
        )

        binary = Path(tmpdir) / "broken.exe"
        comp_cmd = [
            "gcc", "-O3", "-fopenmp",
            f"tests/test_{kernel_name}.c",
            f"benchmarks/sequential/{kernel_name}.c",
            str(broken_omp),
            "-lm",
            "-o", str(binary),
        ]

        result = subprocess.run(comp_cmd, capture_output=True, text=True)
        if result.returncode != 0:
            pytest.skip(f"Could not compile broken binary: {result.stderr}")

        v = KernelValidator(thread_counts=(1,), repeats=1)
        val = v(str(binary))

    assert val["success"] is False, (
        "Validator should have rejected the broken reduction implementation"
    )
