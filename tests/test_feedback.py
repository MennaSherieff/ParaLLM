from pathlib import Path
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

def replay(tmp_path, *responses, **options):
    """Use M2 and GCC offline. Mock M4 only, without executing generated code."""
    client = llm.ReplayClient(list(responses))
    validator = options.pop("validator", Mock(return_value={"success": True, "message": "OK"}))
    return run_feedback_loop("array_sum", client=client, generated_dir=tmp_path,
                             validator=validator, **options)


def fixture_text(name):
    return Path(f"tests/fixtures/llm/{name}.txt").read_text(encoding="utf-8")


def test_repeat_kernel_in_same_process(tmp_path):
    good = fixture_text("good")
    first = replay(tmp_path, good)
    second = replay(tmp_path, good)
    assert first["run_id"] != second["run_id"]
    for key in ("executable", "log_file"):
        assert first[key] != second[key]
        assert all(Path(r[key]).is_file() for r in (first, second))


def test_shared_run_keeps_models_and_generations(tmp_path):
    good = fixture_text("good")
    results = [
        replay(tmp_path, good, run_id="trial", model=model, generation_id=gen)
        for model, gen in [("qwen2.5-coder:1.5b", 1), ("qwen2.5-coder:1.5b", 2),
                           ("qwen2.5-coder:3b", 1)]
    ]
    assert len({r["log_file"] for r in results}) == 3
    for result in results:
        entry = json.loads(Path(result["log_file"]).read_text(encoding="utf-8"))[0]
        for key in ("model", "generation_id", "run_id", "executable"):
            assert entry[key] == result[key]


def test_both_v5_builds_survive(tmp_path):
    fixed = fixture_text("fixed_repair")
    validator = Mock(side_effect=[
        {"success": False, "message": "Mismatch 1"},
        {"success": False, "message": "Mismatch 2"},
        {"success": True, "message": "OK"}
    ])
    result = replay(tmp_path, fixture_text("good"), fixed, fixed, validator=validator)
    entries = json.loads(Path(result["log_file"]).read_text(encoding="utf-8"))
    assert [e["version"] for e in entries] == ["V4", "V5", "V5"]
    assert [e["validated"] for e in entries] == [False, False, True]
    assert len({e["executable"] for e in entries}) == 3
    assert all(Path(e["executable"]).is_file() for e in entries)


def test_duplicate_explicit_generation_is_protected(tmp_path):
    good = fixture_text("good")
    first = replay(tmp_path, good, run_id="duplicate")
    with pytest.raises(FileExistsError):
        replay(tmp_path, good, run_id="duplicate")
    assert Path(first["executable"]).exists()


def test_validator_contract(tmp_path):
    with pytest.raises(ValueError, match="Validator must return"):
        replay(tmp_path, fixture_text("good"), validator=Mock(return_value={"success": "False"}))
