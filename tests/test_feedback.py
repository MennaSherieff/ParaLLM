import json
from types import SimpleNamespace
from unittest.mock import Mock, patch
import pytest
from src import llm

from src.feedback import (
    build_diagnostics,
    save_logs,
    run_feedback_loop
)


# Test 1: Generation failure
def test_generation_diagnostics():

    candidate = SimpleNamespace(
        ok=False,
        reason="Invalid function name",
        warnings=["Wrong signature"]
    )

    result = build_diagnostics(candidate)

    assert "Generation failed" in result
    assert "Invalid function name" in result
    assert "Wrong signature" in result


# Test 2: Compilation failure
def test_compilation_diagnostics():

    candidate = SimpleNamespace(ok=True)

    compilation = {
        "success": False,
        "stderr": "Missing semicolon"
    }

    result = build_diagnostics(candidate, compilation)

    assert "Compilation failed" in result
    assert "Missing semicolon" in result


# Test 3: Validation failure
def test_validation_diagnostics():

    candidate = SimpleNamespace(ok=True)

    compilation = {
        "success": True
    }

    validation = {
        "success": False,
        "message": "Output mismatch"
    }

    result = build_diagnostics(
        candidate,
        compilation,
        validation
    )

    assert "Validation failed" in result
    assert "Output mismatch" in result


# Test 4: No errors
def test_no_diagnostics():

    candidate = SimpleNamespace(ok=True)

    compilation = {
        "success": True
    }

    validation = {
        "success": True,
        "message": "All tests passed"
    }

    result = build_diagnostics(
        candidate,
        compilation,
        validation
    )

    assert result == ""


# Test 5: Save logs
def test_save_logs(tmp_path, monkeypatch):

    monkeypatch.chdir(tmp_path)

    logs = [
        {
            "attempt": 1,
            "version": "V4",
            "compiled": False
        },
        {
            "attempt": 2,
            "version": "V5",
            "compiled": True
        }
    ]

    file_path = save_logs(
        "array_sum",
        "test_run",
        logs
    )

    with open(file_path, "r", encoding="utf-8") as file:
        saved_logs = json.load(file)

    assert saved_logs == logs
    assert len(saved_logs) == 2

# Shared mock candidate
@pytest.fixture
def candidate():

    return SimpleNamespace(
        ok=True,
        code="mock C code",
        files={"c": "candidate.c"},
        generation_id=1,
        model="test-model",
        run_id="test-run",
        reason=None,
        warnings=[]
    )


# Successful compilation result
@pytest.fixture
def successful_compilation():

    return {
        "success": True,
        "returncode": 0,
        "stdout": "",
        "stderr": "",
        "executable": "test.exe"
    }


# Test 6: Successful first attempt
def test_first_attempt_success(candidate, successful_compilation):

    validator = Mock(return_value={
        "success": True,
        "message": "All tests passed"
    })

    with patch("src.feedback.llm.generate", return_value=candidate), \
         patch("src.feedback.llm.repair") as repair, \
         patch("src.feedback.compile_kernel",
               return_value=successful_compilation), \
         patch("src.feedback.save_logs"):

        result = run_feedback_loop(
            "array_sum",
            validator=validator
        )

        assert result["success"] is True
        assert result["attempts"] == 1
        assert result["version"] == "V4"
        assert result["fallback"] is False

        repair.assert_not_called()
        validator.assert_called_once_with("test.exe")


# Test 7: Compilation failure followed by repair
def test_compilation_repair(candidate, successful_compilation):

    failed_compilation = {
        "success": False,
        "returncode": 1,
        "stderr": "Syntax error",
        "executable": None
    }

    validator = Mock(return_value={
        "success": True,
        "message": "All tests passed"
    })

    with patch("src.feedback.llm.generate", return_value=candidate), \
         patch("src.feedback.llm.repair",
               return_value=candidate) as repair, \
         patch("src.feedback.compile_kernel") as compiler, \
         patch("src.feedback.save_logs"):

        compiler.side_effect = [
            failed_compilation,
            successful_compilation
        ]

        result = run_feedback_loop(
            "array_sum",
            validator=validator
        )

        assert result["success"] is True
        assert result["attempts"] == 2
        assert result["version"] == "V5"
        assert result["fallback"] is False

        repair.assert_called_once()
        assert "Syntax error" in repair.call_args.args[3]


# Test 8: Validation failure followed by repair
def test_validation_repair(candidate, successful_compilation):

    validator = Mock()

    validator.side_effect = [
        {
            "success": False,
            "message": "Output mismatch"
        },
        {
            "success": True,
            "message": "All tests passed"
        }
    ]

    with patch("src.feedback.llm.generate", return_value=candidate), \
         patch("src.feedback.llm.repair",
               return_value=candidate) as repair, \
         patch("src.feedback.compile_kernel",
               return_value=successful_compilation), \
         patch("src.feedback.save_logs"):

        result = run_feedback_loop(
            "array_sum",
            validator=validator
        )

        assert result["success"] is True
        assert result["attempts"] == 2
        assert result["version"] == "V5"
        assert result["stage"] == "validated"

        assert validator.call_count == 2
        repair.assert_called_once()
        assert "Output mismatch" in repair.call_args.args[3]

# Test 9: Maximum attempts and sequential fallback
def test_max_attempts_fallback(candidate, successful_compilation):

    failed_compilation = {
        "success": False,
        "returncode": 1,
        "stderr": "Syntax error",
        "executable": None
    }

    validator = Mock()

    with patch("src.feedback.llm.generate", return_value=candidate), \
         patch("src.feedback.llm.repair",
               return_value=candidate) as repair, \
         patch("src.feedback.compile_kernel") as compiler, \
         patch("src.feedback.save_logs"):

        compiler.side_effect = [
            failed_compilation,
            failed_compilation,
            failed_compilation,
            successful_compilation
        ]

        result = run_feedback_loop(
            "array_sum",
            validator=validator
        )

        assert result["success"] is False
        assert result["fallback"] is True
        assert result["fallback_compiled"] is True
        assert result["attempts"] == 3
        assert result["version"] == "V1"

        assert repair.call_count == 2
        assert compiler.call_count == 4

        compiler.assert_called_with("array_sum", "V1")
        validator.assert_not_called()


# Tests 10-11: API error and LLM timeout
@pytest.mark.parametrize("reason", [llm.API_ERROR, llm.TIMEOUT])
def test_llm_failure(candidate, successful_compilation, reason):

    candidate.ok = False
    candidate.reason = reason

    with patch("src.feedback.llm.generate", return_value=candidate), \
         patch("src.feedback.llm.repair") as repair, \
         patch("src.feedback.compile_kernel",
               return_value=successful_compilation) as compiler, \
         patch("src.feedback.save_logs"):

        result = run_feedback_loop(
            "array_sum",
            validator=Mock()
        )

        assert result["success"] is False
        assert result["fallback"] is True
        assert result["attempts"] == 1
        assert result["version"] == "V1"

        repair.assert_not_called()
        compiler.assert_called_once_with("array_sum", "V1")


# Tests 12-13: Missing compiler and compilation timeout
@pytest.mark.parametrize("error", [
    "Compiler not found.",
    "Compilation timed out."
])
def test_compiler_failure(candidate, error):

    failed_compilation = {
        "success": False,
        "returncode": None,
        "stderr": error,
        "executable": None
    }

    with patch("src.feedback.llm.generate", return_value=candidate), \
         patch("src.feedback.llm.repair") as repair, \
         patch("src.feedback.compile_kernel",
               return_value=failed_compilation), \
         patch("src.feedback.save_logs"):

        result = run_feedback_loop(
            "array_sum",
            validator=Mock()
        )

        assert result["success"] is False
        assert result["stage"] == "compiler_error"
        assert result["attempts"] == 1
        assert error in result["diagnostics"]

        repair.assert_not_called()