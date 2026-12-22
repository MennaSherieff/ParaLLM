from pathlib import Path
from src import llm
from src.compiler import compile_kernel
import json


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


def run_feedback_loop(kernel, client=None, generated_dir=None, validator=None):

    # Read original sequential code
    source_file = Path(f"benchmarks/sequential/{kernel}.c")
    source_code = source_file.read_text(encoding="utf-8")

    # Maximum number of attempts
    max_attempts = 3

    # Logging
    logs = []

    # Generate first candidate
    candidate = llm.generate(
        kernel,
        source_code,
        generation_id=1,
        client=client,
        generated_dir=generated_dir
    )

    for attempt in range(1, max_attempts + 1):

        version = "V4" if attempt == 1 else "V5"

        print(f"\nAttempt {attempt} - {version}")

        # Check generation
        if not candidate.ok:

            diagnostics = build_diagnostics(candidate)

            # Logging: Generation failure
            logs.append({
                "attempt": attempt,
                "version": version,
                "stage": "generation",
                "compiled": False,
                "reason": candidate.reason,
                "diagnostics": diagnostics
            })

            save_logs(kernel, candidate.run_id, logs)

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
                "attempt": attempt,
                "version": version,
                "stage": "compilation",
                "compiled": compilation["success"],
                "returncode": compilation["returncode"],
                "diagnostics": compilation["stderr"]
            })

            save_logs(kernel, candidate.run_id, logs)

            # Compilation successful
            # Compilation successful
            if compilation["success"]:

                # Check validator availability
                if validator is None:
                    raise ValueError("Validator is required.")

                # Call M4 validator
                validation = validator(
                    compilation["executable"]
                )

                # Logging validation result
                logs[-1]["validated"] = validation["success"]
                logs[-1]["validation_message"] = validation["message"]

                save_logs(kernel, candidate.run_id, logs)

                # Validation successful
                if validation["success"]:

                    return {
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
        "version": "V1",
        "stage": "fallback",
        "compiled": fallback["success"],
        "returncode": fallback["returncode"],
        "diagnostics": fallback["stderr"]
    })

    save_logs(kernel, candidate.run_id, logs)

    return {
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

