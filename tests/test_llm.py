"""Unit tests for src/llm.py with a fake Ollama (no real model is loaded).

Run from the repository root:  python -m pytest -v tests/test_llm.py
"""
import json
import sys
import time
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src import llm  # noqa: E402

FIX = REPO / "tests" / "fixtures" / "llm"
SOURCE = (REPO / "benchmarks" / "sequential" / "array_sum.c").read_text(encoding="utf-8")
MODEL = "qwen2.5-coder:1.5b"


def answer(name: str) -> str:
    return (FIX / name).read_text(encoding="utf-8")


class FakeOllama:
    """Same methods as OllamaClient, but returns fixed answers and records every call."""
    host = "fake://ollama"

    def __init__(self, responses=None, load_error=None, timeout_on_generate=False, reload_ns=0,
                 real_load_reply=False):
        self.responses = list(responses or [])
        self.load_error = load_error
        self.timeout_on_generate = timeout_on_generate
        self.reload_ns = reload_ns
        self.real_load_reply = real_load_reply
        self.calls = []

    def version(self):
        return "0.0.0-fake"

    def model_info(self, model):  # noqa: ARG002
        return {"model_id": "fakeid" + "0" * 58, "model_digest": "29d8c98fa6b0" + "0" * 52}

    def load(self, model, options):
        self.calls.append(("load", model, dict(options)))
        if self.load_error:
            return {"error": self.load_error}
        if self.real_load_reply:
            # exactly what Ollama 0.40.22 returns for a load-only call: no load_duration
            time.sleep(0.05)
            return {"model": model, "response": "", "done": True, "done_reason": "load"}
        return {"response": "", "done": True, "load_duration": 11_500_000_000}

    def generate(self, model, prompt, options):
        self.calls.append(("generate", model, dict(options), prompt))
        if self.timeout_on_generate:
            raise llm.LLMTimeout("read timed out after 600 s")
        r = self.responses.pop(0)
        if isinstance(r, dict):
            return r
        return {"response": r, "done": True, "done_reason": "stop", "load_duration": self.reload_ns,
                "prompt_eval_count": 591, "prompt_eval_duration": 200_000_000,
                "eval_count": 88, "eval_duration": 1_300_000_000}


@pytest.fixture(autouse=True)
def fresh_state():
    """Each test starts as a new process: nothing loaded, nothing cached."""
    llm._loaded.clear()
    llm._info_cache.clear()
    yield


@pytest.fixture
def cfg():
    return llm.load_config()


def gen(tmp_path, cfg, fake, generation_id=1, run_id="test-run") -> Any:
    return llm.generate("array_sum", SOURCE, generation_id, model=MODEL, client=fake, run_id=run_id,
                        config=cfg, generated_dir=tmp_path)


# ------------------------------------------------------------------ extraction & format

def test_good_answer_is_accepted(tmp_path, cfg):
    c = gen(tmp_path, cfg, FakeOllama([answer("good.txt")]))
    assert c.ok and c.reason is None
    assert c.checks == {"format": "pass", "function_name": "pass", "signature": "pass",
                        "forbidden_calls": "pass", "analysis_position": "pass"}
    assert c.warnings == []
    assert "reduction(+:sum)" in c.code


def test_text_outside_block_is_only_a_warning(tmp_path, cfg):
    c = gen(tmp_path, cfg, FakeOllama([answer("text_outside.txt")]))
    assert c.ok
    assert c.checks["format"] == "warn"
    assert "text outside code block" in c.warnings
    assert "Here is" not in c.code


def test_two_blocks_selects_the_block_with_the_expected_function(tmp_path, cfg):
    c = gen(tmp_path, cfg, FakeOllama([answer("two_blocks.txt")]))
    assert c.ok
    assert "array_sum_omp" in c.code and "unused_helper" not in c.code
    assert "2 code blocks" in c.warnings


def test_two_blocks_both_defining_the_function_are_rejected(tmp_path, cfg):
    c = gen(tmp_path, cfg, FakeOllama([answer("ambiguous.txt")]))
    assert not c.ok and c.reason == llm.AMBIGUOUS
    assert c.code is None
    assert "c" not in c.files                     # nothing for Member 3 to compile


def test_no_code_block(tmp_path, cfg):
    c = gen(tmp_path, cfg, FakeOllama([answer("no_code.txt")]))
    assert c.reason == llm.NO_CODE and c.code is None
    assert Path(c.files["raw"]).read_text(encoding="utf-8") == answer("no_code.txt")


def test_truncated_answer_is_extracted_with_warning(tmp_path, cfg):
    fake = FakeOllama([{"response": answer("truncated.txt"), "done": True, "done_reason": "length",
                        "eval_count": 2048, "eval_duration": 10**9}])
    c = gen(tmp_path, cfg, fake)
    assert "unclosed code fence (answer may be truncated)" in c.warnings
    assert "answer stopped at num_predict (truncated)" in c.warnings


# ------------------------------------------------------------------ rule checks

def test_wrong_function_name(tmp_path, cfg):
    c = gen(tmp_path, cfg, FakeOllama([answer("wrong_name.txt")]))
    assert c.reason == llm.BAD_NAME and c.checks["function_name"] == "fail"


def test_wrong_signature(tmp_path, cfg):
    c = gen(tmp_path, cfg, FakeOllama([answer("wrong_signature.txt")]))
    assert c.reason == llm.BAD_SIGNATURE and c.checks["signature"] == "fail"
    assert any("int n" in w for w in c.warnings)


@pytest.mark.parametrize("fixture, call", [("forbidden_main.txt", "main"), ("forbidden_system.txt", "system")])
def test_forbidden_calls_are_rejected(tmp_path, cfg, fixture, call):
    c = gen(tmp_path, cfg, FakeOllama([answer(fixture)]))
    assert c.reason == llm.FORBIDDEN and c.checks["forbidden_calls"] == "fail"
    assert any(call in w for w in c.warnings)


def test_forbidden_words_inside_comments_are_ignored(tmp_path, cfg):
    c = gen(tmp_path, cfg, FakeOllama([answer("forbidden_word_in_comment.txt")]))
    assert c.ok and c.checks["forbidden_calls"] == "pass"


EXPECTED = {"ret": "double", "params": ["const double *input", "size_t n"]}
BODY = "(const double *input, size_t n) {\n    return 0.0;\n}\n"


def test_return_type_on_its_own_line_is_accepted():
    reason, checks, _ = llm.check_code("/* ANALYSIS: x */\ndouble\narray_sum_omp" + BODY, "array_sum", EXPECTED)
    assert reason is None and checks["signature"] == "pass"


def test_wrong_return_type_is_rejected():
    reason, checks, _ = llm.check_code("/* ANALYSIS: x */\nfloat array_sum_omp" + BODY, "array_sum", EXPECTED)
    assert reason == llm.BAD_SIGNATURE and checks["signature"] == "fail"


def test_signature_check_reads_every_member1_header():
    names = ["array_sum", "histogram", "matrix_multiply", "moving_average", "prefix_sum", "vector_add"]
    sigs = {k: llm.expected_signature(k) for k in names}
    assert sigs["array_sum"] == {"ret": "double", "params": ["const double *input", "size_t n"]}
    assert sigs["histogram"]["params"] == ["const unsigned char *input", "size_t *histogram", "size_t n"]
    assert all(s["ret"] in ("void", "double") for s in sigs.values())


# ------------------------------------------------------------------ real answers from the B03 smoke test

def test_real_1_5b_answer_with_stray_line_passes_llm_checks(tmp_path, cfg):
    """llm.py cannot see the stray 'c' line; the compiler (Member 3) must catch it."""
    c = gen(tmp_path, cfg, FakeOllama([answer("real_1.5b_stray_c.txt")]))
    assert c.ok
    assert c.code.startswith("c\n")
    assert "ANALYSIS comment missing" in c.warnings


def test_real_3b_answer_analysis_inside_function_is_warning(tmp_path, cfg):
    c = gen(tmp_path, cfg, FakeOllama([answer("real_3b_analysis_inside.txt")]))
    assert c.ok and c.checks["analysis_position"] == "warn"
    assert "ANALYSIS comment not at top" in c.warnings


def test_real_7b_answer_analysis_at_bottom_is_warning(tmp_path, cfg):
    c = gen(tmp_path, cfg, FakeOllama([answer("real_7b_analysis_bottom.txt")]))
    assert c.ok and c.checks["analysis_position"] == "warn"


# ------------------------------------------------------------------ API errors

def test_api_error_on_generate_is_saved(tmp_path, cfg):
    c = gen(tmp_path, cfg, FakeOllama([{"error": "model 'x' not found"}]))
    assert c.reason == llm.API_ERROR and c.api_error == "model 'x' not found"
    saved = json.loads(Path(c.files["json"]).read_text(encoding="utf-8"))
    assert saved["api_error"] == "model 'x' not found"


def test_api_error_on_load_does_not_call_generate(tmp_path, cfg):
    fake = FakeOllama([], load_error="unable to allocate CUDA_Host buffer")
    c = gen(tmp_path, cfg, fake)
    assert c.reason == llm.API_ERROR and "CUDA_Host" in c.api_error
    assert [k[0] for k in fake.calls] == ["load"]


def test_timeout(tmp_path, cfg):
    c = gen(tmp_path, cfg, FakeOllama([], timeout_on_generate=True))
    assert c.reason == llm.TIMEOUT and "timed out" in c.api_error


# ------------------------------------------------------------------ timing & metadata

def test_metadata_and_separate_load_time(tmp_path, cfg):
    c = gen(tmp_path, cfg, FakeOllama([answer("good.txt")]))
    assert c.load_s == 11.5                 # from the separate load call
    assert c.gen_s == 1.3 and c.prompt_eval_s == 0.2
    assert c.out_tokens == 88 and c.prompt_tokens == 591 and c.tok_per_s == round(88 / 1.3, 2)
    assert c.seed == cfg["llm"]["seeds"][0] and c.temperature == cfg["llm"]["temperature"]
    assert c.num_ctx == cfg["llm"]["num_ctx"] and c.num_predict == cfg["llm"]["num_predict"]
    assert c.model_digest.startswith("29d8c98fa6b0") and c.ollama_version == "0.0.0-fake"
    assert len(c.prompt_sha256) == 64 and c.prompt_file == cfg["llm"]["prompt_file"]


def test_load_time_is_measured_when_ollama_does_not_report_it(tmp_path, cfg):
    c = gen(tmp_path, cfg, FakeOllama([answer("good.txt")], real_load_reply=True))
    assert 0.04 <= c.load_s < 1.0          # our own timer around the load call
    assert c.gen_s == 1.3                   # generation time is separate


def test_model_is_loaded_only_once_per_process(tmp_path, cfg):
    fake = FakeOllama([answer("good.txt"), answer("good.txt")])
    c1 = gen(tmp_path, cfg, fake, generation_id=1)
    c2 = gen(tmp_path, cfg, fake, generation_id=2)
    assert [k[0] for k in fake.calls] == ["load", "generate", "generate"]
    assert c1.load_s == 11.5 and c2.load_s == 0.0


def test_reload_during_generation_goes_to_load_time(tmp_path, cfg):
    c = gen(tmp_path, cfg, FakeOllama([answer("good.txt")], reload_ns=3_000_000_000))
    assert c.load_s == 14.5 and c.gen_s == 1.3
    assert "model reloaded during generation" in c.warnings


def test_each_generation_uses_its_own_seed(tmp_path, cfg):
    fake = FakeOllama([answer("good.txt")] * 3)
    seeds = [gen(tmp_path, cfg, fake, generation_id=g).seed for g in (1, 2, 3)]
    assert seeds == cfg["llm"]["seeds"]
    with pytest.raises(ValueError):
        gen(tmp_path, cfg, fake, generation_id=4)


def test_prompt_is_fully_filled(tmp_path, cfg):
    fake = FakeOllama([answer("good.txt")])
    gen(tmp_path, cfg, fake)
    prompt = fake.calls[1][3]
    assert "{{" not in prompt and "array_sum_omp" in prompt and "array_sum_seq" in prompt
    assert SOURCE.strip() in prompt


# ------------------------------------------------------------------ saving attempts, V4 / V5

def test_saved_files_and_v4_label(tmp_path, cfg):
    c = gen(tmp_path, cfg, FakeOllama([answer("real_1.5b_stray_c.txt")]))
    d = tmp_path / "test-run" / "qwen2.5-coder_1.5b" / "array_sum" / "gen1"
    assert Path(c.files["c"]) == d / "attempt1.c"
    assert c.version == "V4" and c.attempt == 1 and c.parent is None
    # V4 code is saved exactly as extracted (stray line kept), raw answer exactly as received
    assert (d / "attempt1.c").read_bytes().decode("utf-8") == c.code
    assert (d / "attempt1.raw.txt").read_text(encoding="utf-8") == answer("real_1.5b_stray_c.txt")
    assert json.loads((d / "attempt1.json").read_text(encoding="utf-8"))["version"] == "V4"


def test_repair_flow_keeps_v4_unchanged(tmp_path, cfg):
    fake = FakeOllama([answer("real_1.5b_stray_c.txt"), answer("fixed_repair.txt")])
    v4 = gen(tmp_path, cfg, fake)
    v4_bytes = {k: Path(p).read_bytes() for k, p in v4.files.items()}
    error = "array_sum_omp.c:1:2: error: expected ';' before 'typedef'"
    v5: Any = llm.repair("array_sum", SOURCE, v4.code, error, 2, generation_id=1, model=MODEL, client=fake,
                    run_id="test-run", config=cfg, generated_dir=tmp_path)
    assert v5.ok and v5.version == "V5-repair1" and v5.attempt == 2
    assert v5.parent == v4.files["json"]
    assert v5.checks["fix_position"] == "pass" and "analysis_position" not in v5.checks
    assert not v5.code.startswith("c\n")
    # V4 files are byte-for-byte unchanged, and V4 still records its own result
    assert {k: Path(p).read_bytes() for k, p in v4.files.items()} == v4_bytes
    # the repair prompt carried the original code, the failed code, the error and the attempt number
    repair_prompt = fake.calls[-1][3]
    assert error in repair_prompt and v4.code.strip() in repair_prompt and "attempt 2 of 3" in repair_prompt


def test_repair_attempt_3_is_allowed_and_4_is_refused_without_calling_model(tmp_path, cfg):
    fake = FakeOllama([answer("good.txt"), answer("fixed_repair.txt")])
    gen(tmp_path, cfg, fake)
    c3 = llm.repair("array_sum", SOURCE, "bad", "err", 3, generation_id=1, model=MODEL, client=fake,
                    run_id="test-run", config=cfg, generated_dir=tmp_path)
    assert c3.version == "V5-repair2"
    n_calls = len(fake.calls)
    c4 = llm.repair("array_sum", SOURCE, "bad", "err", 4, generation_id=1, model=MODEL, client=fake,
                    run_id="test-run", config=cfg, generated_dir=tmp_path)
    assert c4.reason == llm.MAX_ATTEMPTS and not c4.ok
    assert len(fake.calls) == n_calls              # model was not called
    with pytest.raises(ValueError):
        llm.repair("array_sum", SOURCE, "bad", "err", 1, generation_id=1, model=MODEL, client=fake,
                   run_id="test-run", config=cfg, generated_dir=tmp_path)


def test_attempts_are_never_overwritten(tmp_path, cfg):
    fake = FakeOllama([answer("good.txt"), answer("good.txt")])
    gen(tmp_path, cfg, fake, run_id="run-A")
    with pytest.raises(FileExistsError):
        gen(tmp_path, cfg, fake, run_id="run-A")
    # a new run id is a new folder: the old run is kept
    llm._loaded.clear()
    fake.responses = [answer("good.txt")]
    gen(tmp_path, cfg, fake, run_id="run-B")
    assert (tmp_path / "run-A").exists() and (tmp_path / "run-B").exists()


# ------------------------------------------------------------------ audit additions

def test_agreed_five_argument_repair_call_works(tmp_path, cfg):
    """repair(kernel_name, source_code, failed_code, diagnostics, attempt) without keywords."""
    fake = FakeOllama([answer("fixed_repair.txt")])
    c = llm.repair("array_sum", SOURCE, "broken", "error text", 2, model=MODEL, client=fake,
                   run_id="test-run", config=cfg, generated_dir=tmp_path)
    assert c.ok and c.generation_id == 1 and c.version == "V5-repair1"
    assert "generation_id not given; assumed 1" in c.warnings


def test_both_prompt_hashes_and_exact_prompt_are_recorded(tmp_path, cfg):
    import hashlib
    fake = FakeOllama([answer("good.txt"), answer("fixed_repair.txt")])
    v4 = gen(tmp_path, cfg, fake)
    v5 = llm.repair("array_sum", SOURCE, v4.code, "err", 2, generation_id=1, model=MODEL, client=fake,
                    run_id="test-run", config=cfg, generated_dir=tmp_path)
    h = lambda rel: hashlib.sha256((REPO / rel).read_text(encoding="utf-8").encode()).hexdigest()
    for c in (v4, v5):
        assert c.prompt_sha256 == h(cfg["llm"]["prompt_file"])
        assert c.repair_prompt_sha256 == h(cfg["llm"]["repair_prompt_file"])
        sent = Path(c.files["prompt"]).read_text(encoding="utf-8")
        assert c.filled_prompt_sha256 == hashlib.sha256(sent.encode()).hexdigest()
    assert v4.prompt_file == cfg["llm"]["prompt_file"] and v5.prompt_file == cfg["llm"]["repair_prompt_file"]
    assert fake.calls[1][3] == Path(v4.files["prompt"]).read_text(encoding="utf-8")


def test_existing_attempt_is_detected_before_calling_the_model(tmp_path, cfg):
    fake = FakeOllama([answer("good.txt"), answer("good.txt")])
    gen(tmp_path, cfg, fake, run_id="run-X")
    n = len(fake.calls)
    with pytest.raises(FileExistsError):
        gen(tmp_path, cfg, fake, run_id="run-X")
    assert len(fake.calls) == n                      # no wasted model call


def test_checks_scope_says_not_compiled_not_validated(tmp_path, cfg):
    c = gen(tmp_path, cfg, FakeOllama([answer("good.txt")]))
    saved = json.loads(Path(c.files["json"]).read_text(encoding="utf-8"))
    assert "Not compiled and not validated" in saved["checks_scope"]
    assert "compiled" not in saved and "validated" not in saved   # no compile/validation fields from M2


def test_optional_model_hardware_and_host_come_from_config(tmp_path, cfg):
    import copy
    c2 = copy.deepcopy(cfg)
    c2["llm"]["optional_models"] = [{"name": "qwen2.5-coder:14b", "host": "https://example.invalid",
                                     "hardware": "Colab T4"}]
    entry = llm.model_entry(c2["llm"], "qwen2.5-coder:14b")
    assert entry["host"] == "https://example.invalid"
    c = llm.generate("array_sum", SOURCE, 1, model="qwen2.5-coder:14b", client=FakeOllama([answer("good.txt")]),
                     run_id="test-run", config=c2, generated_dir=tmp_path)
    assert c.hardware == "Colab T4" and c.host == FakeOllama.host
    assert llm.model_entry(cfg["llm"], "qwen2.5-coder:7b")["hardware"].startswith("local laptop")


def test_api_error_attempt_is_saved_not_discarded(tmp_path, cfg):
    c = gen(tmp_path, cfg, FakeOllama([], load_error="unable to allocate CUDA_Host buffer"))
    assert Path(c.files["json"]).exists() and Path(c.files["raw"]).read_text(encoding="utf-8") == ""
    assert "c" not in c.files


def test_replay_client_works_offline_and_is_labelled(tmp_path, cfg):
    """No Ollama: replay the real 1.5B answer (fails to compile), then a fixed answer."""
    client = llm.ReplayClient([answer("real_1.5b_stray_c.txt"), answer("fixed_repair.txt")])
    v4 = llm.generate("array_sum", SOURCE, 1, model=MODEL, client=client, run_id="offline",
                      config=cfg, generated_dir=tmp_path)
    v5 = llm.repair("array_sum", SOURCE, v4.code, "error: expected ';'", 2, generation_id=1, model=MODEL,
                    client=client, run_id="offline", config=cfg, generated_dir=tmp_path)
    assert v4.ok and v5.ok and v5.version == "V5-repair1"
    assert v4.host == "replay://offline" and v4.ollama_version == "replay" and v4.gen_s is None
    c3 = llm.repair("array_sum", SOURCE, "x", "y", 3, generation_id=1, model=MODEL, client=client,
                    run_id="offline", config=cfg, generated_dir=tmp_path)
    assert c3.reason == llm.API_ERROR and "no more answers" in c3.api_error
