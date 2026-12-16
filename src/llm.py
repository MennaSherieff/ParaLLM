"""ParaLLM LLM engine (Member 2).

Turns a sequential C kernel into an OpenMP candidate with one local LLM (Ollama),
checks the answer against simple rules and saves every attempt.

Public interface (used by Member 3's feedback loop):

    generate(kernel_name, source_code, generation_id, *, ...) -> Candidate   # attempt 1 = V4
    repair(kernel_name, source_code, failed_code, diagnostics, attempt, *, generation_id, ...)
                                                                -> Candidate   # attempt 2..3 = V5

This module does NOT compile or validate code. That is the job of Members 3 and 4.
`Candidate.ok` only means "the answer passed the LLM-side checks", not "it is correct".

Saved files (never overwritten; a new run_id gives a new folder):
    generated/<run_id>/<model>/<kernel>/gen<g>/attempt<a>.prompt.txt  exact prompt sent
    generated/<run_id>/<model>/<kernel>/gen<g>/attempt<a>.raw.txt     full model answer
    generated/<run_id>/<model>/<kernel>/gen<g>/attempt<a>.c           extracted code (if any)
    generated/<run_id>/<model>/<kernel>/gen<g>/attempt<a>.json        the Candidate
attempt1 = V4 (first answer), attempt2 = V5-repair1, attempt3 = V5-repair2.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config.json"
HEADER_DIR = REPO_ROOT / "benchmarks" / "common"

# One run id per Python process, so generate() and the following repair() calls
# of the same pipeline run land in the same folder.
RUN_ID = time.strftime("%Y%m%d-%H%M%S")

# Ollama reports a small load_duration even when the model is already in memory.
# Above this value we treat it as a real (re)load.
RELOAD_THRESHOLD_S = 0.5

# Rejection reasons
API_ERROR = "api_error"
TIMEOUT = "timeout"
NO_CODE = "no_code"
AMBIGUOUS = "ambiguous_output"
BAD_NAME = "bad_function_name"
BAD_SIGNATURE = "bad_signature"
FORBIDDEN = "forbidden_code"
MAX_ATTEMPTS = "max_attempts_exceeded"

CHECKS_SCOPE = ("LLM-side checks only (format, name, signature, forbidden calls). "
                "Not compiled and not validated: that is Member 3 / Member 4.")

FORBIDDEN_CALLS = ("main", "system", "popen", "execl", "execlp", "execle", "execv", "execvp",
                   "execve", "fork", "fopen", "freopen", "remove", "unlink", "rename", "socket",
                   "connect", "kill")
PRINT_CALLS = ("printf", "fprintf", "puts", "fputs", "putchar", "perror")


# --------------------------------------------------------------------------- data

@dataclass
class Candidate:
    """Everything about ONE attempt (the 'receipt'). Saved as attemptN.json."""
    # documented interface
    code: Optional[str]
    ok: bool
    reason: Optional[str]
    model: str
    attempt: int
    generation_id: int
    seconds: float
    files: dict = field(default_factory=dict)
    # identity
    kernel: str = ""
    version: str = ""                 # "V4" | "V5-repair1" | "V5-repair2"
    parent: Optional[str] = None      # repairs: path of the failed attempt's json
    run_id: str = ""
    timestamp: str = ""
    # reproducibility
    model_digest: Optional[str] = None     # weights blob sha256
    model_id: Optional[str] = None         # Ollama manifest digest (the ID in `ollama list`)
    ollama_version: Optional[str] = None
    seed: Optional[int] = None
    temperature: Optional[float] = None
    num_ctx: Optional[int] = None
    num_predict: Optional[int] = None
    prompt_file: str = ""                  # template used for THIS attempt
    prompt_sha256: str = ""                # sha256 of prompts/parallelize.txt (template)
    repair_prompt_sha256: str = ""         # sha256 of prompts/repair.txt (template)
    filled_prompt_sha256: str = ""         # sha256 of the exact text sent to the model
    host: str = ""                         # Ollama host that answered
    hardware: str = ""                     # e.g. "local laptop" or "Colab T4" (from config)
    # timing
    load_s: float = 0.0
    prompt_eval_s: Optional[float] = None
    gen_s: Optional[float] = None
    prompt_tokens: Optional[int] = None
    out_tokens: Optional[int] = None
    tok_per_s: Optional[float] = None
    done_reason: Optional[str] = None
    free_ram_gb: Optional[float] = None
    # errors and checks
    api_error: Optional[str] = None
    checks: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    checks_scope: str = CHECKS_SCOPE

    def to_dict(self) -> dict:
        return asdict(self)


class LLMTimeout(Exception):
    """The model did not answer within timeout_seconds."""


# --------------------------------------------------------------------------- client

class OllamaClient:
    """The only part that talks to Ollama. Tests replace it with a fake."""

    def __init__(self, host: str, timeout: float):
        self.host = host.rstrip("/")
        self.timeout = timeout

    def _post(self, path: str, payload: dict) -> dict:
        try:
            r = requests.post(self.host + path, json=payload, timeout=self.timeout)
        except requests.Timeout as e:
            raise LLMTimeout(str(e)) from e
        except requests.RequestException as e:
            return {"error": f"connection failed: {e}"}
        try:
            data = r.json()
        except ValueError:
            return {"error": f"HTTP {r.status_code}: {r.text[:500]}"}
        if r.status_code >= 400 and "error" not in data:
            data["error"] = f"HTTP {r.status_code}"
        return data

    def version(self) -> Optional[str]:
        try:
            return requests.get(self.host + "/api/version", timeout=30).json().get("version")
        except (requests.RequestException, ValueError):
            return None

    def model_info(self, model: str) -> dict:
        """Return {'model_id': manifest digest, 'model_digest': weights blob digest}."""
        info: dict = {"model_id": None, "model_digest": None}
        try:
            tags = requests.get(self.host + "/api/tags", timeout=30).json().get("models", [])
            for m in tags:
                if m.get("name") == model or m.get("model") == model:
                    info["model_id"] = m.get("digest")
        except (requests.RequestException, ValueError):
            pass
        show = self._post("/api/show", {"model": model})
        m = re.search(r"sha256-([0-9a-f]{64})", show.get("modelfile", "") or "")
        if m:
            info["model_digest"] = m.group(1)
        return info

    def load(self, model: str, options: dict) -> dict:
        """Load the model into memory without generating (empty prompt)."""
        return self._post("/api/generate", {"model": model, "prompt": "", "stream": False,
                                            "keep_alive": "10m", "options": options})

    def generate(self, model: str, prompt: str, options: dict) -> dict:
        return self._post("/api/generate", {"model": model, "prompt": prompt, "stream": False,
                                            "keep_alive": "10m", "options": options})


class ReplayClient:
    """Offline client: no Ollama needed. Returns the given answers in order, one per call.

    For teammates without Ollama (e.g. Member 3 building the feedback loop):

        client = llm.ReplayClient([open("generated/.../attempt1.raw.txt").read(), "```c\\n...fixed...\\n```"])
        v4 = llm.generate("array_sum", src, 1, client=client, run_id="offline-test")
        v5 = llm.repair("array_sum", src, v4.code, gcc_error, 2, generation_id=1, client=client,
                        run_id="offline-test")

    Candidates made with it have host "replay://offline" and no timing, so they can never be
    mistaken for real model results.
    """
    host = "replay://offline"

    def __init__(self, answers: list):
        self.answers = list(answers)

    def version(self) -> str:
        return "replay"

    def model_info(self, model: str) -> dict:
        return {"model_id": None, "model_digest": None}

    def load(self, model: str, options: dict) -> dict:
        return {"done": True, "done_reason": "load"}

    def generate(self, model: str, prompt: str, options: dict) -> dict:
        if not self.answers:
            return {"error": "ReplayClient: no more answers"}
        return {"response": self.answers.pop(0), "done": True, "done_reason": "stop"}


_loaded: set = set()                # (host, model, num_ctx) loaded by this process
_info_cache: dict = {}              # model -> model_info, plus "__version__"


# --------------------------------------------------------------------------- helpers

def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def model_entry(cfg_llm: dict, model: str) -> dict:
    """Find a model in config 'models' or 'optional_models'. Unknown models use the defaults."""
    for m in cfg_llm.get("models", []) + cfg_llm.get("optional_models", []):
        if m.get("name") == model:
            return m
    return {"name": model}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _ns_to_s(v: Any) -> Optional[float]:
    return round(v / 1e9, 3) if isinstance(v, (int, float)) else None


def _free_ram_gb() -> Optional[float]:
    """Best effort; only used as context for timing."""
    try:
        if sys.platform == "win32":
            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            ms = MS(); ms.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
            return round(ms.ullAvailPhys / 2**30, 2)
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return round(int(line.split()[1]) / 2**20, 2)
    except Exception:
        pass
    return None


def _strip_comments(code: str) -> str:
    """Remove comments and string/char literals (keeps line structure)."""
    pattern = r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\''
    return re.sub(pattern, lambda m: re.sub(r"[^\n]", " ", m.group(0)), code, flags=re.S)


def _norm_type(text: str) -> str:
    t = re.sub(r"\s+", " ", text).strip()
    t = re.sub(r"\s*\*\s*", " *", t)
    return t.strip()


def _norm_ret(text: str) -> str:
    """Return type without storage/inline specifiers (static, inline, extern)."""
    return " ".join(w for w in _norm_type(text).split() if w not in ("static", "inline", "extern"))


def _norm_params(params: str) -> list:
    params = params.strip()
    if params in ("", "void"):
        return []
    return [_norm_type(p) for p in params.split(",")]


def _find_functions(code: str, name: str, definition: bool) -> list:
    """Find `<ret> name(<params>)` followed by '{' (definition) or ';' (declaration)."""
    clean = re.sub(r"^[ \t]*#[^\n]*", "", _strip_comments(code), flags=re.M)
    end = r"\{" if definition else ";"
    out = []
    for m in re.finditer(r"([A-Za-z_][\w\s\*]*?)\b" + re.escape(name) + r"\s*\(([^)]*)\)\s*" + end,
                         clean, re.S):
        # The return type is on the line of the name, or on the line just before it
        # ("double\nname(...)"). Older lines are other code: a stray token there is a
        # syntax error for the compiler to report, not a signature problem.
        lines = [ln for ln in m.group(1).split("\n")]
        ret = lines[-1] if lines[-1].strip() else next((ln for ln in reversed(lines) if ln.strip()), "")
        out.append({"ret": _norm_type(ret), "params": _norm_params(m.group(2)), "pos": m.start()})
    return out


def expected_signature(kernel_name: str, header_dir: Path = HEADER_DIR) -> dict:
    """Read the `<kernel>_seq` declaration from Member 1's header."""
    header = Path(header_dir) / f"{kernel_name}.h"
    decls = _find_functions(header.read_text(encoding="utf-8"), f"{kernel_name}_seq", definition=False)
    if len(decls) != 1:
        raise ValueError(f"expected one declaration of {kernel_name}_seq in {header}, found {len(decls)}")
    return {"ret": decls[0]["ret"], "params": decls[0]["params"]}


def extract_code_blocks(raw: str) -> tuple:
    """Return (blocks, notes). Accepts ```c / ```C / ``` fences; handles an unclosed last fence."""
    notes = []
    blocks = [m.group(2) for m in re.finditer(r"```[ \t]*([A-Za-z0-9+#]*)[ \t]*\r?\n(.*?)```", raw, re.S)]
    rest = re.sub(r"```[ \t]*[A-Za-z0-9+#]*[ \t]*\r?\n.*?```", "", raw, flags=re.S)
    m = re.search(r"```[ \t]*[A-Za-z0-9+#]*[ \t]*\r?\n(.*)$", rest, re.S)
    if m:
        blocks.append(m.group(1))
        notes.append("unclosed code fence (answer may be truncated)")
        rest = rest[:m.start()]
    if rest.strip():
        notes.append("text outside code block")
    return blocks, notes


def check_code(code: str, kernel_name: str, expected: dict, tag: str = "ANALYSIS") -> tuple:
    """Rule checks on ONE code string. Returns (reason or None, checks, warnings).

    tag: the comment the prompt asks for, ANALYSIS (generate) or FIX (repair). Its position is a
    warning only, never a rejection.
    """
    omp_name = f"{kernel_name}_omp"
    checks, warnings, reason = {}, [], None

    defs = _find_functions(code, omp_name, definition=True)
    if not defs:
        checks["function_name"] = "fail"
        reason = BAD_NAME
    else:
        checks["function_name"] = "pass"
        d = defs[0]
        same = _norm_ret(d["ret"]) == _norm_ret(expected["ret"]) and d["params"] == expected["params"]
        checks["signature"] = "pass" if same else "fail"
        if not same:
            reason = BAD_SIGNATURE
            warnings.append(f"signature is '{d['ret']} {omp_name}({', '.join(d['params'])})', expected "
                            f"'{expected['ret']} {omp_name}({', '.join(expected['params'])})'")

    clean = _strip_comments(code)
    bad = sorted({n for n in FORBIDDEN_CALLS if re.search(r"\b" + n + r"\s*\(", clean)})
    checks["forbidden_calls"] = "fail" if bad else "pass"
    if bad:
        warnings.append("forbidden calls: " + ", ".join(bad))
        reason = FORBIDDEN               # safety first: forbidden code wins over other reasons
    prints = sorted({n for n in PRINT_CALLS if re.search(r"\b" + n + r"\s*\(", clean)})
    if prints:
        warnings.append("prints output (rule 5): " + ", ".join(prints))

    if _find_functions(code, f"{kernel_name}_seq", definition=True):
        warnings.append(f"also defines {kernel_name}_seq (will clash when linked with the original)")

    key = f"{tag.lower()}_position"
    a = re.search(r"/\*\s*" + tag, code)
    if not a:
        checks[key] = "warn"
        warnings.append(f"{tag} comment missing")
    elif defs and a.start() > defs[0]["pos"]:
        checks[key] = "warn"
        warnings.append(f"{tag} comment not at top")
    else:
        checks[key] = "pass"
    return reason, checks, warnings


def select_code(raw: str, kernel_name: str, expected: dict, tag: str = "ANALYSIS") -> tuple:
    """Choose the code block that defines <kernel>_omp. Returns (code, reason, checks, warnings)."""
    blocks, warnings = extract_code_blocks(raw)
    checks = {"format": "pass" if len(blocks) == 1 and not warnings else ("fail" if not blocks else "warn")}
    if not blocks:
        return None, NO_CODE, checks, warnings + ["no code block found"]
    omp_name = f"{kernel_name}_omp"
    defining = [b for b in blocks if _find_functions(b, omp_name, definition=True)]
    if len(blocks) > 1:
        warnings.append(f"{len(blocks)} code blocks")
    if len(defining) > 1:
        checks["function_name"] = "fail"
        return None, AMBIGUOUS, checks, warnings + [f"{len(defining)} blocks define {omp_name}"]
    code = defining[0] if defining else blocks[0]
    reason, c2, w2 = check_code(code, kernel_name, expected, tag)
    checks.update(c2)
    return code, reason, checks, warnings + w2


def fill(template: str, values: dict) -> str:
    for k, v in values.items():
        template = template.replace("{{" + k + "}}", str(v))
    left = re.findall(r"\{\{[A-Z_]+\}\}", template)
    if left:
        raise ValueError(f"unfilled placeholders: {left}")
    return template


def _attempt_dir(generated_dir: Path, run_id: str, model: str, kernel: str, gen: int) -> Path:
    slug = re.sub(r"[^A-Za-z0-9._-]", "_", model)
    return Path(generated_dir) / run_id / slug / kernel / f"gen{gen}"


def _write_new(path: Path, text: str) -> None:
    """Write exactly these bytes; refuse to overwrite (old attempts are never changed)."""
    with open(path, "x", encoding="utf-8", newline="") as f:
        f.write(text)


# --------------------------------------------------------------------------- core

def _run_attempt(*, kernel_name: str, attempt: int, generation_id: int, prompt_file: str,
                 values: dict, model: Optional[str], client: Any, run_id: Optional[str],
                 config: Optional[dict], generated_dir: Optional[Path], header_dir: Path,
                 parent: Optional[str], extra_warnings: Optional[list] = None) -> Candidate:
    cfg_all = config or load_config()
    cfg = cfg_all["llm"]
    model = model or cfg["models"][0]["name"]
    run_id = run_id or RUN_ID
    generated_dir = Path(generated_dir) if generated_dir else REPO_ROOT / cfg["generated_dir"]
    entry = model_entry(cfg, model)
    host = entry.get("host") or cfg["host"]
    client = client or OllamaClient(host, cfg["timeout_seconds"])
    host = getattr(client, "host", host)
    seeds = cfg["seeds"]
    if not 1 <= generation_id <= len(seeds):
        raise ValueError(f"generation_id must be 1..{len(seeds)}")
    options = {"temperature": cfg["temperature"], "seed": seeds[generation_id - 1],
               "num_ctx": cfg["num_ctx"], "num_predict": cfg["num_predict"]}

    expected = expected_signature(kernel_name, header_dir)
    def _read(rel: str) -> str:
        path = Path(rel) if Path(rel).is_absolute() else REPO_ROOT / rel
        return path.read_text(encoding="utf-8")
    template = _read(prompt_file)
    gen_sha, rep_sha = _sha(_read(cfg["prompt_file"])), _sha(_read(cfg["repair_prompt_file"]))
    prompt = fill(template, {"KERNEL_NAME": kernel_name, "SEQ_NAME": f"{kernel_name}_seq",
                             "OMP_NAME": f"{kernel_name}_omp", **values})

    # never overwrite: check BEFORE calling the model
    d = _attempt_dir(generated_dir, run_id, model, kernel_name, generation_id)
    base = d / f"attempt{attempt}"
    for ext in (".raw.txt", ".json", ".c", ".prompt.txt"):
        if Path(str(base) + ext).exists():
            raise FileExistsError(f"{base}{ext} already exists; attempts are never overwritten "
                                  f"(use a new run_id)")

    if (host, "__version__") not in _info_cache:
        _info_cache[(host, "__version__")] = client.version()
    if (host, model) not in _info_cache:
        _info_cache[(host, model)] = client.model_info(model)
    info = _info_cache[(host, model)]

    cand = Candidate(
        code=None, ok=False, reason=None, model=model, attempt=attempt, generation_id=generation_id,
        seconds=0.0, kernel=kernel_name, version="V4" if attempt == 1 else f"V5-repair{attempt - 1}",
        parent=parent, run_id=run_id, timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
        model_digest=info.get("model_digest"), model_id=info.get("model_id"),
        ollama_version=_info_cache[(host, "__version__")], seed=options["seed"],
        temperature=options["temperature"], num_ctx=options["num_ctx"], num_predict=options["num_predict"],
        prompt_file=str(prompt_file), prompt_sha256=gen_sha, repair_prompt_sha256=rep_sha,
        filled_prompt_sha256=_sha(prompt), host=host, hardware=entry.get("hardware", "local"),
        free_ram_gb=_free_ram_gb())
    cand.warnings.extend(extra_warnings or [])

    raw = ""
    try:
        # 1) load separately, so load time never mixes with generation time
        key = (host, model, options["num_ctx"])
        if key not in _loaded:
            t_load = time.perf_counter()
            lr = client.load(model, options)
            load_wall = round(time.perf_counter() - t_load, 3)
            if lr.get("error"):
                cand.api_error, cand.reason = lr["error"], API_ERROR
            else:
                # Ollama's load-only reply has no load_duration (only done_reason "load"),
                # so we time the call ourselves; it does nothing except loading.
                cand.load_s = _ns_to_s(lr.get("load_duration")) or load_wall
                _loaded.add(key)
        # 2) generate
        if cand.reason is None:
            t0 = time.perf_counter()
            resp = client.generate(model, prompt, options)
            cand.seconds = round(time.perf_counter() - t0, 3)
            if resp.get("error"):
                cand.api_error, cand.reason = resp["error"], API_ERROR
                _loaded.discard(key)
            else:
                raw = resp.get("response", "") or ""
                reload_s = _ns_to_s(resp.get("load_duration")) or 0.0
                if reload_s > RELOAD_THRESHOLD_S:
                    cand.load_s = round(cand.load_s + reload_s, 3)
                    cand.warnings.append("model reloaded during generation")
                cand.prompt_eval_s = _ns_to_s(resp.get("prompt_eval_duration"))
                cand.gen_s = _ns_to_s(resp.get("eval_duration"))
                cand.prompt_tokens = resp.get("prompt_eval_count")
                cand.out_tokens = resp.get("eval_count")
                cand.done_reason = resp.get("done_reason")
                if cand.gen_s and cand.out_tokens:
                    cand.tok_per_s = round(cand.out_tokens / cand.gen_s, 2)
                if cand.done_reason == "length":
                    cand.warnings.append("answer stopped at num_predict (truncated)")
    except LLMTimeout as e:
        cand.reason, cand.api_error = TIMEOUT, str(e)
        _loaded.discard((host, model, options["num_ctx"]))

    if cand.reason is None:
        code, reason, checks, warnings = select_code(raw, kernel_name, expected,
                                                     "ANALYSIS" if attempt == 1 else "FIX")
        cand.code, cand.reason, cand.checks = code, reason, checks
        cand.warnings.extend(warnings)
    cand.ok = cand.reason is None

    # 3) save (never overwrite)
    d.mkdir(parents=True, exist_ok=True)
    files = {"prompt": str(base) + ".prompt.txt", "raw": str(base) + ".raw.txt", "json": str(base) + ".json"}
    if cand.code is not None:
        files["c"] = str(base) + ".c"
    _write_new(Path(files["prompt"]), prompt)
    _write_new(Path(files["raw"]), raw)
    if cand.code is not None:
        _write_new(Path(files["c"]), cand.code)
    cand.files = files
    _write_new(Path(files["json"]), json.dumps(cand.to_dict(), indent=2, ensure_ascii=False))
    return cand


def generate(kernel_name: str, source_code: str, generation_id: int, *, model: Optional[str] = None,
             client: Any = None, run_id: Optional[str] = None, config: Optional[dict] = None,
             generated_dir: Optional[Path] = None, header_dir: Path = HEADER_DIR) -> Candidate:
    """Attempt 1 (V4): ask the LLM for an OpenMP version of `<kernel>_seq`."""
    cfg = config or load_config()
    return _run_attempt(kernel_name=kernel_name, attempt=1, generation_id=generation_id,
                        prompt_file=cfg["llm"]["prompt_file"],
                        values={"SOURCE_CODE": source_code.strip()}, model=model, client=client,
                        run_id=run_id, config=cfg, generated_dir=generated_dir, header_dir=header_dir,
                        parent=None)


def repair(kernel_name: str, source_code: str, failed_code: str, diagnostics: str, attempt: int, *,
           generation_id: Optional[int] = None, model: Optional[str] = None, client: Any = None,
           run_id: Optional[str] = None, config: Optional[dict] = None,
           generated_dir: Optional[Path] = None, header_dir: Path = HEADER_DIR) -> Candidate:
    """Attempt 2..max_attempts (V5-repairN): fix a failed candidate using the error text.

    Pass generation_id (and model / run_id) of the candidate you repair, so the attempt is saved in
    the same folder. If generation_id is omitted, 1 is assumed and a warning is recorded.
    """
    assumed = generation_id is None
    generation_id = 1 if assumed else generation_id
    cfg = config or load_config()
    max_attempts = cfg["feedback"]["max_attempts"]
    model = model or cfg["llm"]["models"][0]["name"]
    run_id = run_id or RUN_ID
    if attempt < 2:
        raise ValueError("repair() is for attempt 2 or later; attempt 1 is generate()")
    if attempt > max_attempts:
        return Candidate(code=None, ok=False, reason=MAX_ATTEMPTS, model=model, attempt=attempt,
                         generation_id=generation_id, seconds=0.0, kernel=kernel_name,
                         version=f"V5-repair{attempt - 1}", run_id=run_id,
                         timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
                         warnings=[f"limit is {max_attempts} attempts in total; model not called"])
    gdir = Path(generated_dir) if generated_dir else REPO_ROOT / cfg["llm"]["generated_dir"]
    parent = _attempt_dir(gdir, run_id, model, kernel_name, generation_id) / f"attempt{attempt - 1}.json"
    cand = _run_attempt(kernel_name=kernel_name, attempt=attempt, generation_id=generation_id,
                        prompt_file=cfg["llm"]["repair_prompt_file"],
                        values={"SOURCE_CODE": source_code.strip(), "FAILED_CODE": (failed_code or "").strip(),
                                "DIAGNOSTICS": (diagnostics or "").strip(), "ATTEMPT": attempt,
                                "MAX_ATTEMPTS": max_attempts},
                        model=model, client=client, run_id=run_id, config=cfg, generated_dir=gdir,
                        header_dir=header_dir, parent=str(parent) if parent.exists() else None,
                        extra_warnings=["generation_id not given; assumed 1"] if assumed else None)
    return cand
