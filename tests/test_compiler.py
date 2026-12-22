import pytest
import subprocess
from pathlib import Path
from unittest.mock import patch
from src import llm
from src.compiler import get_compile_flags, compile_code, compile_kernel
def test_v1_flags():
    flags = get_compile_flags("V1")

    assert flags == ["-O3"]


def test_v2_flags():
    flags = get_compile_flags("V2", threads=8)

    assert flags == ["-O3", "-ftree-parallelize-loops=8"]


def test_openmp_flags():
    for version in ["V3", "V4", "V5"]:

        flags = get_compile_flags(version)

        assert flags == ["-O3", "-fopenmp"]

def test_invalid_version():

    with pytest.raises(ValueError):
        get_compile_flags("V10")


def test_invalid_threads():

    with pytest.raises(ValueError):
        get_compile_flags("V2", threads=0)


def test_missing_compiler():

    with patch("src.compiler.subprocess.run") as mock_run:

        mock_run.side_effect = FileNotFoundError

        result = compile_code(["gcc", "test.c"])

        assert result["success"] is False
        assert result["returncode"] is None
        assert result["stderr"] == "Compiler not found."


def test_timeout():

    with patch("src.compiler.subprocess.run") as mock_run:

        mock_run.side_effect = subprocess.TimeoutExpired(
            cmd="gcc",
            timeout=30
        )

        result = compile_code(["gcc", "test.c"])

        assert result["success"] is False
        assert result["returncode"] is None
        assert result["stderr"] == "Compilation timed out."

def test_successful_compilation(tmp_path):

    source = tmp_path / "valid.c"
    output = tmp_path / "valid.exe"

    source.write_text(
        "int main() { return 0; }",
        encoding="utf-8"
    )

    result = compile_code([
        "gcc", str(source), "-o", str(output)
    ])

    assert result["success"] is True
    assert result["returncode"] == 0
    assert output.exists()

def test_failed_compilation(tmp_path):

    source = tmp_path / "broken.c"
    output = tmp_path / "broken.exe"

    source.write_text(
        "int main() { int x = 10 return 0; }",
        encoding="utf-8"
    )

    result = compile_code([
        "gcc", str(source), "-o", str(output)
    ])

    assert result["success"] is False
    assert result["returncode"] != 0
    assert result["stderr"] != ""
    assert not output.exists()

@pytest.mark.parametrize("version", ["V1", "V2", "V3"])
def test_kernel_compilation(version):

    result = compile_kernel("array_sum", version)

    assert result["success"] is True
    assert result["returncode"] == 0
    assert Path(result["executable"]).exists()

def test_llm_compilation(tmp_path):

    kernel = "array_sum"

    source = Path(
        "benchmarks/sequential/array_sum.c"
    ).read_text(encoding="utf-8")

    bad = Path(
        "generated/b03_model_comparison/"
        "seed1_smoke_20261216/"
        "qwen2.5-coder_1.5b/response_raw.txt"
    ).read_text(encoding="utf-8")

    fixed = Path(
        "tests/fixtures/llm/fixed_repair.txt"
    ).read_text(encoding="utf-8")

    client = llm.ReplayClient([bad, fixed])

    # V4: First generation
    v4 = llm.generate(
        kernel,
        source,
        1,
        client=client,
        run_id="offline-test",
        generated_dir=tmp_path
    )

    assert v4.ok

    result = compile_kernel(
        kernel,
        "V4",
        candidate_file=v4.files["c"]
    )

    assert result["success"] is False
    assert result["returncode"] not in (0, None)
    assert result["stderr"] != ""

    # V5: Repair
    v5 = llm.repair(
        kernel,
        source,
        v4.code,
        result["stderr"],
        2,
        generation_id=v4.generation_id,
        model=v4.model,
        run_id=v4.run_id,
        client=client,
        generated_dir=tmp_path
    )

    assert v5.ok

    result = compile_kernel(
        kernel,
        "V5",
        candidate_file=v5.files["c"]
    )

    assert result["success"] is True
    assert Path(result["executable"]).exists()

@pytest.mark.parametrize("version", ["V4", "V5"])
def test_missing_candidate(version):

    with pytest.raises(ValueError):
        compile_kernel("array_sum", version)
        

def test_v2_separate_reports():
    results = [compile_kernel("array_sum", "V2", threads=4) for _ in range(2)]
    assert all(r["success"] for r in results), results
    reports = [Path(r["report"]) for r in results]
    assert reports[0] != reports[1]
    assert all(p.stat().st_size > 0 for p in reports)
    assert all(Path(r["executable"]).exists() for r in results)
