import json
import re
from pathlib import Path
from uuid import uuid4

from src import llm
from src.compiler import compile_kernel


def build_diagnostics(candidate, compilation=None, validation=None):

    # Generation failure
    if not candidate.ok:

        warnings = "\n".join(candidate.warnings)

        return (
            f"Generation failed: {candidate.reason}\n"
            f"Warnings: {warnings}"
        )

    # Compilation failure
    if compilation is not None and not compilation["success"]:

        return (
            "Compilation failed:\n"
            f"{compilation['stderr']}"
        )

    # Validation failure
    if validation is not None and not validation["success"]:

        return (
            "Validation failed:\n"
            f"{validation['message']}"
        )

    return ""


def save_logs(kernel, run_id, logs):

    log_dir = Path("build/logs")

    log_dir.mkdir(parents=True, exist_ok=True)

    log_file = log_dir / f"{kernel}_{run_id}.json"

    with open(log_file, "w", encoding="utf-8") as file:

        json.dump(logs, file, indent=4)

    return str(log_file)


def run_feedback_loop(kernel, client=None, generated_dir=None, validator=None,
                      *, run_id=None, generation_id=1, model=None):
    """Pass a validator(executable) returning success (bool) and message (str).
    M4 can bind reference data and test cases using a closure or functools.partial.
    Use a fresh run_id when repeating the same kernel, model and generation.
    """
    run_id = run_id or uuid4().hex[:16]
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", run_id):
        raise ValueError("Use a simple run_id without path separators.")

    # Read original sequential code
    source_file = Path(f"benchmarks/sequential/{kernel}.c")
    source_code = source_file.read_text(encoding="utf-8")

    # Maximum number of attempts
    max_attempts = min(3, llm.load_config()["feedback"]["max_attempts"])
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive.")

    # Logging
    logs = []

    # Generate first candidate
    candidate = llm.generate(
        kernel,
        source_code,
        generation_id=generation_id,
        run_id=run_id,
        model=model,
        client=client,
        generated_dir=generated_dir
    )

    # A new log per invocation, including calls using separate temporary M2 roots.
    model_name = re.sub(r"[^A-Za-z0-9._-]", "_", candidate.model)
    log_id = f"{run_id}_{model_name}_gen{generation_id}_{uuid4().hex[:8]}"
    metadata = {"kernel": kernel, "run_id": run_id, "model": candidate.model,
                "generation_id": generation_id}

    for attempt in range(1, max_attempts + 1):

        version = "V4" if attempt == 1 else "V5"

        print(f"\nAttempt {attempt} - {version}")

        # Check generation
        if not candidate.ok:

            diagnostics = build_diagnostics(candidate)

            # Logging: Generation failure
            logs.append({
                **metadata,
                "attempt": attempt,
                "version": version,
                "stage": "generation",
                "compiled": None,
                "reason": candidate.reason,
                "diagnostics": diagnostics
            })

            log_file = save_logs(kernel, log_id, logs)

            # API error or LLM timeout
            if candidate.reason in (llm.API_ERROR, llm.TIMEOUT):

                print("LLM service unavailable.")
                print(diagnostics)

                break
        else:

            # Compile candidate
            compilation = compile_kernel(
                kernel,
                version,
                candidate_file=candidate.files["c"]
            )

            # Logging: Compilation result
            logs.append({
                **metadata,
                "attempt": attempt,
                "version": version,
                "stage": "compilation",
                "candidate_file": str(candidate.files["c"]),
                "executable": compilation["executable"],
                "compiled": compilation["success"],
                "returncode": compilation["returncode"],
                "diagnostics": compilation["stderr"]
            })

            log_file = save_logs(kernel, log_id, logs)

            # Compilation successful
            if compilation["success"]:

                # Check validator availability
                if validator is None:
                    raise ValueError("Validator is required.")

                # Call M4 validator
                validation = validator(
                    compilation["executable"]
                )

                if (not isinstance(validation, dict)
                        or not isinstance(validation.get("success"), bool)
                        or not isinstance(validation.get("message"), str)):
                    raise ValueError("Validator must return success (bool) and message (str).")

                # Logging validation result
                logs[-1]["stage"] = "validation"
                logs[-1]["validated"] = validation["success"]
                logs[-1]["validation_message"] = validation["message"]

                log_file = save_logs(kernel, log_id, logs)

                # Validation successful
                if validation["success"]:

                    return {
                        **metadata,
                        "log_file": log_file,
                        "success": True,
                        "stage": "validated",
                        "attempts": attempt,
                        "version": version,
                        "fallback": False,
                        "source_code": candidate.code,
                        "executable": compilation["executable"]
                    }

                # Validation failed
                diagnostics = build_diagnostics(
                    candidate,
                    compilation,
                    validation
                )

            else:

                # Compilation failed
                diagnostics = build_diagnostics(
                    candidate,
                    compilation
                )

                # Compiler missing or timeout
                if compilation["returncode"] is None:

                    return {
                        **metadata,
                        "log_file": log_file,
                        "source_code": source_code,
                        "success": False,
                        "stage": "compiler_error",
                        "attempts": attempt,
                        "version": version,
                        "fallback": False,
                        "executable": None,
                        "diagnostics": diagnostics
                    }

        # Repair candidate if attempts remain
        if attempt < max_attempts:

            print("Requesting repair...")

            candidate = llm.repair(
                kernel,
                source_code,
                candidate.code or "",
                diagnostics,
                attempt + 1,
                generation_id=candidate.generation_id,
                model=candidate.model,
                run_id=candidate.run_id,
                client=client,
                generated_dir=generated_dir
            )

    # All attempts failed
    print("\nNo successful parallel candidate.")
    print("Falling back to sequential code...")

    fallback = compile_kernel(kernel, "V1")

    # Logging: Sequential fallback
    logs.append({
        **metadata,
        "executable": fallback["executable"],
        "version": "V1",
        "stage": "fallback",
        "compiled": fallback["success"],
        "returncode": fallback["returncode"],
        "diagnostics": fallback["stderr"]
    })

    log_file = save_logs(kernel, log_id, logs)

    return {
        **metadata,
        "log_file": log_file,
        "success": False,
        "stage": "fallback",
        "attempts": attempt,
        "version": "V1",
        "fallback": True,
        "fallback_compiled": fallback["success"],
        "source_code": source_code,
        "executable": fallback["executable"],
        "diagnostics": diagnostics,
        "fallback_error": fallback["stderr"]
    }
