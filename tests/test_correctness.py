"""
M4 correctness tests for src/validator.py.

Tests cover:
  - Passing and failing executables (exit code and FAILED-in-output paths)
  - Timeout and OS-error handling
  - Missing executable guard
  - Multi-thread and multi-repeat coverage
  - Nondeterminism detection (failure on second run at a specific thread count)
  - KernelValidator callable contract (compatible with M3 run_feedback_loop)
  - save_validation_result writes a readable JSON file

Real compilation tests (parametrized over all six kernels) are gated behind a
GCC availability check so the suite stays runnable in environments without GCC.
"""

import json
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from src.validator import validate, save_validation_result, KernelValidator
from src.compiler import compile_kernel


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _proc(returncode=0, stdout="All tests PASSED\n", stderr=""):
    return subprocess.CompletedProcess(
        args=[], returncode=returncode, stdout=stdout, stderr=stderr
    )


def _fake_validate(return_value=None, side_effect=None,
                   thread_counts=(1,), repeats=1, timeout=30, **kw):
    """Run validate() with Path.is_file mocked to True (no real file needed)."""
    is_file_patch = patch("src.validator.Path.is_file", return_value=True)
    if side_effect is not None:
        run_patch = patch("src.validator.subprocess.run", side_effect=side_effect)
    else:
        run_patch = patch("src.validator.subprocess.run", return_value=return_value or _proc())

    with is_file_patch, run_patch:
        return validate("/fake/binary", thread_counts=thread_counts,
                        repeats=repeats, timeout=timeout, **kw)


# ---------------------------------------------------------------------------
# Unit tests (mocked filesystem + subprocess)
# ---------------------------------------------------------------------------

def test_missing_executable_returns_failure():
    result = validate("/nonexistent/binary_xyz")
    assert result["success"] is False
    assert "not found" in result["message"].lower()
    assert result["runs"] == 0


def test_passing_exit_zero_succeeds():
    result = _fake_validate(return_value=_proc(returncode=0, stdout="All tests PASSED\n"))
    assert result["success"] is True
    assert result["runs"] == 1
    assert result["passed"] == 1
    assert not result["failures"]


def test_nonzero_exit_code_fails():
    result = _fake_validate(
        return_value=_proc(returncode=1, stdout="FAILED: wrong output"),
    )
    assert result["success"] is False
    assert result["runs"] == 1
    assert result["passed"] == 0
    assert len(result["failures"]) == 1
    assert result["failures"][0]["returncode"] == 1


def test_failed_in_stdout_fails_even_with_exit_zero():
    result = _fake_validate(
        return_value=_proc(returncode=0, stdout="FAILED: race condition\n"),
        thread_counts=(4,),
    )
    assert result["success"] is False
    assert "FAILED" in result["failures"][0]["output"]


def test_timeout_reported_as_failure():
    result = _fake_validate(
        side_effect=subprocess.TimeoutExpired(cmd="x", timeout=5),
        timeout=5,
    )
    assert result["success"] is False
    assert result["failures"][0]["returncode"] is None
    assert "Timed out" in result["failures"][0]["output"]


def test_os_error_reported_as_failure():
    result = _fake_validate(
        side_effect=OSError("permission denied"),
    )
    assert result["success"] is False
    assert result["failures"][0]["returncode"] is None
    assert "OS error" in result["failures"][0]["output"]


def test_all_thread_counts_are_tested():
    thread_counts = (1, 2, 4, 8)
    calls_seen = []

    def capture_run(cmd, **kwargs):
        calls_seen.append(kwargs["env"]["OMP_NUM_THREADS"])
        return _proc()

    _fake_validate(side_effect=capture_run, thread_counts=thread_counts, repeats=1)
    assert calls_seen == [str(t) for t in thread_counts]


def test_omp_dynamic_is_disabled():
    seen_envs = []

    def capture(cmd, **kwargs):
        seen_envs.append(kwargs["env"])
        return _proc()

    _fake_validate(side_effect=capture, thread_counts=(4,), repeats=1)
    assert seen_envs[0]["OMP_DYNAMIC"] == "FALSE"


def test_repeats_per_thread_count():
    call_count = []

    def counter(cmd, **kwargs):
        call_count.append(1)
        return _proc()

    result = _fake_validate(side_effect=counter, thread_counts=(1, 4), repeats=3)
    assert result["runs"] == 6   # 2 thread counts × 3 repeats
    assert len(call_count) == 6


def test_nondeterminism_detected_across_repeats():
    """Passes on first run per thread count, fails on second — catches race conditions."""
    call_count = [0]

    def flaky(cmd, **kwargs):
        call_count[0] += 1
        if call_count[0] % 2 == 0:
            return _proc(returncode=1, stdout="FAILED: data race")
        return _proc()

    result = _fake_validate(side_effect=flaky, thread_counts=(4,), repeats=4)
    assert result["success"] is False
    assert result["passed"] < result["runs"]


def test_failure_message_contains_first_failed_line():
    result = _fake_validate(
        return_value=_proc(
            returncode=1,
            stdout="Repeated values: PASSED\nFAILED: incorrect reduction\nmore output",
        ),
    )
    assert "FAILED: incorrect reduction" in result["message"]


def test_success_message_reports_counts():
    result = _fake_validate(thread_counts=(1, 2, 4), repeats=2)
    assert result["success"] is True
    assert "6" in result["message"]    # 3 × 2 = 6 total runs


# ---------------------------------------------------------------------------
# KernelValidator callable contract
# ---------------------------------------------------------------------------

def test_kernel_validator_is_callable():
    v = KernelValidator(thread_counts=(1,), repeats=1)
    with patch("src.validator.Path.is_file", return_value=True), \
         patch("src.validator.subprocess.run", return_value=_proc()):
        result = v("/fake/binary")
    assert isinstance(result, dict)
    assert isinstance(result["success"], bool)
    assert isinstance(result["message"], str)


def test_kernel_validator_success_true():
    v = KernelValidator(thread_counts=(1, 4), repeats=1)
    with patch("src.validator.Path.is_file", return_value=True), \
         patch("src.validator.subprocess.run", return_value=_proc()):
        result = v("/fake/binary")
    assert result["success"] is True


def test_kernel_validator_failure_propagated():
    v = KernelValidator(thread_counts=(8,), repeats=1)
    with patch("src.validator.Path.is_file", return_value=True), \
         patch("src.validator.subprocess.run",
               return_value=_proc(returncode=1, stdout="FAILED: race\n")):
        result = v("/fake/binary")
    assert result["success"] is False


# ---------------------------------------------------------------------------
# save_validation_result
# ---------------------------------------------------------------------------

def test_save_validation_result_creates_json():
    result = {
        "success": True,
        "message": "All 12 runs passed.",
        "failures": [],
        "runs": 12,
        "passed": 12,
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        path = save_validation_result("array_sum", result, output_dir=tmpdir)
        assert Path(path).is_file()
        loaded = json.loads(Path(path).read_text(encoding="utf-8"))
    assert loaded["success"] is True
    assert loaded["runs"] == 12


def test_save_validation_result_creates_output_dir():
    result = {"success": False, "message": "fail", "failures": [], "runs": 1, "passed": 0}
    with tempfile.TemporaryDirectory() as tmpdir:
        nested = Path(tmpdir) / "deep" / "results"
        path = save_validation_result("vector_add", result, output_dir=str(nested))
        assert Path(path).is_file()


def test_save_validation_result_filename_contains_kernel():
    result = {"success": True, "message": "ok", "failures": [], "runs": 4, "passed": 4}
    with tempfile.TemporaryDirectory() as tmpdir:
        path = save_validation_result("histogram", result, output_dir=tmpdir)
        assert "histogram" in Path(path).name


# ---------------------------------------------------------------------------
# Real compilation + validation (requires GCC)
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
@pytest.mark.parametrize("kernel", [
    "array_sum",
    "vector_add",
    "matrix_multiply",
    "moving_average",
    "prefix_sum",
    "histogram",
])
def test_v1_sequential_kernel_passes_validation(kernel):
    """Every V1 sequential kernel must pass the validator at all thread counts."""
    comp = compile_kernel(kernel, "V1")
    assert comp["success"], f"V1 compilation failed for {kernel}: {comp['stderr']}"

    v = KernelValidator(thread_counts=(1, 2, 4), repeats=2)
    result = v(comp["executable"])

    assert result["success"], (
        f"Validator failed for V1 {kernel}: {result['message']}"
    )


@requires_gcc
@pytest.mark.parametrize("kernel", [
    "array_sum",
    "vector_add",
    "matrix_multiply",
    "moving_average",
    "prefix_sum",
    "histogram",
])
def test_v3_manual_openmp_passes_validation(kernel):
    """Every hand-written V3 OpenMP kernel must pass the validator."""
    comp = compile_kernel(kernel, "V3")
    assert comp["success"], f"V3 compilation failed for {kernel}: {comp['stderr']}"

    v = KernelValidator(thread_counts=(1, 2, 4, 8), repeats=2)
    result = v(comp["executable"])

    assert result["success"], (
        f"Validator failed for V3 {kernel}: {result['message']}"
    )
