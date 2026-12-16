"""REAL-model tests (load a real Ollama model). Skipped unless PARALLM_REAL_OLLAMA=1.

Run:  PARALLM_REAL_OLLAMA=1 python -m pytest -v tests/test_llm_real.py
They only test llm.py (generation + LLM-side checks). No compilation, no validation.
"""
import os
import sys
from pathlib import Path

import pytest
import requests

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src import llm  # noqa: E402

MODEL = os.environ.get("PARALLM_REAL_MODEL", "qwen2.5-coder:1.5b")

pytestmark = pytest.mark.skipif(os.environ.get("PARALLM_REAL_OLLAMA") != "1",
                                reason="real Ollama test; set PARALLM_REAL_OLLAMA=1 to run")


def _ollama_up() -> bool:
    try:
        return requests.get(llm.load_config()["llm"]["host"] + "/api/version", timeout=5).ok
    except requests.RequestException:
        return False


@pytest.fixture(autouse=True)
def fresh_state():
    llm._loaded.clear(); llm._info_cache.clear()
    if not _ollama_up():
        pytest.skip("Ollama is not running")
    yield


def test_real_generate_b03(tmp_path):
    src = (REPO / "benchmarks" / "sequential" / "array_sum.c").read_text(encoding="utf-8")
    c = llm.generate("array_sum", src, 1, model=MODEL, run_id="real-test", generated_dir=tmp_path)
    assert c.api_error is None, c.api_error
    assert c.code is not None and "array_sum_omp" in c.code
    assert c.model_digest and len(c.model_digest) == 64
    assert c.ollama_version and c.load_s > 0 and c.gen_s and c.gen_s > 0 and c.out_tokens
    assert Path(c.files["json"]).exists()


def test_real_unknown_model_gives_api_error(tmp_path):
    src = (REPO / "benchmarks" / "sequential" / "array_sum.c").read_text(encoding="utf-8")
    c = llm.generate("array_sum", src, 1, model="parallm-no-such-model:0b", run_id="real-test",
                     generated_dir=tmp_path)
    assert c.reason == llm.API_ERROR and c.api_error
