import subprocess
from tempfile import mkdtemp
from pathlib import Path


def get_compile_flags(version, threads=4):

    if version == "V1":
        return ["-O3"]

    elif version == "V2":
        if not isinstance(threads, int) or isinstance(threads, bool) or threads < 1:
            raise ValueError("Threads must be a positive integer.")

        return ["-O3", f"-ftree-parallelize-loops={threads}"]

    elif version in ["V3", "V4", "V5"]:
        return ["-O3", "-fopenmp"]

    else:
        raise ValueError(f"Unsupported version: {version}")


# Execute compilation command
def compile_code(command, timeout=30):

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout
        )

        return {
            "success": result.returncode == 0,
            "returncode": result.returncode,
            "stdout": result.stdout,
            "stderr": result.stderr
        }

    # Handle compilation timeout
    except subprocess.TimeoutExpired:
        return {
            "success": False,
            "returncode": None,
            "stdout": "",
            "stderr": "Compilation timed out."
        }

    # Handle missing compiler
    except FileNotFoundError:
        return {
            "success": False,
            "returncode": None,
            "stdout": "",
            "stderr": "Compiler not found."
        }


def compile_kernel(kernel, version, threads=4, candidate_file=None):

    flags = get_compile_flags(version, threads)

    # Define source files
    test_file = f"tests/test_{kernel}.c"
    sequential_file = f"benchmarks/sequential/{kernel}.c"
    parallel_file = f"benchmarks/manual_openmp/{kernel}_omp.c"

    # Create output directory
    Path("build").mkdir(exist_ok=True)

    # Define output files
    name = f"{kernel}_{version}"

    if version == "V2":
        name += f"_t{threads}"

    # Keep each build separate, even when V5 is repaired twice.
    directory = Path(mkdtemp(prefix=f"{name}_", dir="build"))
    output_file = str(directory / f"{name}.exe")
    object_file = str(directory / f"{name}.o")
    report = directory / "parloops.txt" if version == "V2" else None

    # V1: Sequential
    # V2: GCC Automatic Parallelization
    if version in ["V1", "V2"]:

        # The driver must never inherit automatic loop parallelization.
        if report is not None:
            flags.append(f"-fdump-tree-parloops-details={report}")

        # Step 1: Compile kernel separately
        command = [
            "gcc",
            *flags,
            f"-D{kernel}_seq={kernel}_omp",
            "-c",
            sequential_file,
            "-o",
            object_file
        ]

        result = compile_code(command)

        kernel_result = result
        result["report"] = str(report) if report and report.is_file() else None
        if not result["success"]:
            result["executable"] = None
            return result

        # Step 2: Link with test and reference
        command = [
            "gcc",
            "-O3",
            test_file,
            sequential_file,
            object_file
        ]

        if version == "V2":
            command.append("-lgomp")

        command.extend(["-lm", "-o", output_file])

    # V3: Manual OpenMP
    elif version == "V3":

        command = [
            "gcc",
            *flags,
            test_file,
            sequential_file,
            parallel_file,
            "-lm",
            "-o",
            output_file
        ]

    # V4: LLM Generated
    # V5: LLM Repaired
    elif version in ["V4", "V5"]:

        if candidate_file is None:
            raise ValueError("Candidate file is required.")

        if not Path(candidate_file).is_file():
            raise FileNotFoundError(
                f"Candidate file not found: {candidate_file}"
            )

        command = [
            "gcc",
            *flags,
            "-I",
            "benchmarks/sequential",
            test_file,
            sequential_file,
            str(candidate_file),
            "-lm",
            "-o",
            output_file
        ]

    # Execute final compilation/linking
    result = compile_code(command)

    if version in ("V1", "V2"):
        result["stdout"] = kernel_result["stdout"] + result["stdout"]
        result["stderr"] = kernel_result["stderr"] + result["stderr"]
    result["report"] = str(report) if report and report.is_file() else None
    result["executable"] = output_file if result["success"] else None

    return result
