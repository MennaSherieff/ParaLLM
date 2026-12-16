"""M2: V4 first answers for all six kernels (B01-B06) with one model, 3 seeds each.

    python experiments/m2_v4_all_kernels.py --model qwen2.5-coder:3b      # new run (never overwrites)
    python experiments/m2_v4_all_kernels.py --summarize                   # rebuild summary from saved runs

Generation = src/llm.py generate() (attempt 1 only, no repair).
Compile + correctness = TEMPORARY M2 check, NOT the M3/M4 pipeline:
  gcc -O3 -fopenmp -Wall -Wextra  tests/test_<k>.c + benchmarks/sequential/<k>.c + generated file
  run with OMP_NUM_THREADS = 1, 2, 4, 8; pass = exit code 0 and no "FAILED" in the output.
Results go to separate attempt1.outcome.json files. Failures are kept; an API error/timeout is retried
once in a NEW run folder and both tries are kept.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import requests

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src import llm  # noqa: E402

OUT = REPO / "generated" / "v4_all_kernels"
KERNELS = [("B01", "vector_add"), ("B02", "matrix_multiply"), ("B03", "array_sum"),
           ("B04", "moving_average"), ("B05", "prefix_sum"), ("B06", "histogram")]
THREADS = (1, 2, 4, 8)
RUN_TIMEOUT_S = 120


def ollama_ps(host: str, model: str) -> dict:
    try:
        for m in requests.get(host + "/api/ps", timeout=10).json().get("models", []):
            if m.get("name") == model or m.get("model") == model:
                size, vram = m.get("size", 0), m.get("size_vram", 0)
                gpu = round(100 * vram / size) if size else None
                return {"gpu_pct": gpu, "cpu_pct": None if gpu is None else 100 - gpu,
                        "size_gb": round(size / 1e9, 2)}
    except (requests.RequestException, ValueError):
        pass
    return {"gpu_pct": None}


def unload_all(host: str) -> None:
    try:
        for m in requests.get(host + "/api/ps", timeout=10).json().get("models", []):
            requests.post(host + "/api/generate", json={"model": m["name"], "keep_alive": 0}, timeout=60)
    except (requests.RequestException, ValueError):
        pass
    time.sleep(2)


def compile_and_validate(kernel: str, c_file: str) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        exe = str(Path(tmp) / f"test_{kernel}.exe")
        cp = subprocess.run(["gcc", "-O3", "-fopenmp", "-Wall", "-Wextra", f"-I{REPO}/benchmarks/sequential",
                             str(REPO / "tests" / f"test_{kernel}.c"),
                             str(REPO / "benchmarks" / "sequential" / f"{kernel}.c"), c_file, "-o", exe, "-lm"],
                            capture_output=True, text=True)
        res = {"compiled": cp.returncode == 0, "compiler_output": (cp.stderr or "").strip()[-3000:],
               "compiler_warnings": len(re.findall(r"\bwarning:", cp.stderr or ""))}
        if not res["compiled"]:
            return res
        res["validation"] = {}
        for t in THREADS:
            env = dict(os.environ, OMP_NUM_THREADS=str(t), OMP_DYNAMIC="FALSE")
            try:
                p = subprocess.run([exe], capture_output=True, text=True, env=env, timeout=RUN_TIMEOUT_S)
                out = (p.stdout or "") + (p.stderr or "")
                ok = p.returncode == 0 and "FAILED" not in out
                last = out.strip().splitlines()[-1] if out.strip() else "no output"
                res["validation"][str(t)] = "PASS" if ok else f"FAIL (exit {p.returncode}): {last}"
            except subprocess.TimeoutExpired:
                res["validation"][str(t)] = f"FAIL: timeout {RUN_TIMEOUT_S}s"
        res["correct"] = all(v == "PASS" for v in res["validation"].values())
        return res


def pragmas(code: str) -> list:
    return [ln.strip() for ln in (code or "").splitlines() if ln.strip().startswith("#pragma omp")]


def run(model: str) -> None:
    cfg = llm.load_config()
    host = cfg["llm"]["host"]
    run_id = "v4all-" + time.strftime("%Y%m%d-%H%M%S")
    unload_all(host)
    llm._loaded.clear()
    records = []
    for bid, kernel in KERNELS:
        src = (REPO / "benchmarks" / "sequential" / f"{kernel}.c").read_text(encoding="utf-8")
        for g, seed in enumerate(cfg["llm"]["seeds"], start=1):
            for retry in (0, 1):
                rid = run_id if retry == 0 else f"{run_id}-retry{retry}"
                c = llm.generate(kernel, src, g, model=model, run_id=rid, generated_dir=REPO / "generated")
                rec = {"id": bid, "kernel": kernel, "model": model, "seed": seed, "generation_id": g,
                       "run_id": rid, "retry": retry, "llm_ok": c.ok, "reason": c.reason,
                       "api_error": c.api_error, "gen_s": c.gen_s, "load_s": c.load_s, "tok_per_s": c.tok_per_s,
                       "out_tokens": c.out_tokens, "free_ram_gb": c.free_ram_gb, "warnings": c.warnings,
                       "pragmas": pragmas(c.code), "ps": ollama_ps(host, model), "candidate": c.files.get("json"),
                       "compiled": None, "correct": None}
                if c.ok and "c" in c.files:
                    out = compile_and_validate(kernel, c.files["c"])
                    rec.update({k: out.get(k) for k in ("compiled", "correct", "validation", "compiler_warnings")})
                    if not out["compiled"]:
                        rec["compiler_first_error"] = next((ln for ln in out["compiler_output"].splitlines()
                                                            if "error" in ln), out["compiler_output"][:200])
                    with open(Path(c.files["json"]).with_name("attempt1.outcome.json"), "x", encoding="utf-8") as f:
                        json.dump({"source": "M2 V4 experiment check (temporary, not M3/M4)", **out}, f, indent=2)
                records.append(rec)
                print(json.dumps({k: rec[k] for k in ("id", "seed", "retry", "llm_ok", "reason", "gen_s",
                                                      "compiled", "correct")}), flush=True)
                if c.api_error is None:
                    break
                time.sleep(10)
    unload_all(host)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{model.replace(':', '_')}_{run_id}.json"
    with open(path, "x", encoding="utf-8") as f:
        json.dump({"run_id": run_id, "model": model, "records": records}, f, indent=2)
    print("saved", path)


def summarize() -> None:
    yn = lambda v: "Not tested" if v is None else ("Pass" if v else "Fail")
    parts = ["# V4 first answers, all kernels (PRELIMINARY: first try only, no repair)\n",
             "Correctness = Member 1's test_<kernel> passes at 1, 2, 4 and 8 threads (temporary M2 check, "
             "not the M3/M4 pipeline). 'Not tested' = rejected by LLM checks or did not compile.\n"]
    for f in sorted(OUT.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        recs = d["records"]
        parts.append(f"\n## {d['model']} — run `{d['run_id']}`\n")
        parts.append("| ID | Kernel | LLM checks | Compiled | Correct | Avg gen time | Avg tok/s |")
        parts.append("| --- | --- | --- | --- | --- | ---: | ---: |")
        for bid, kernel in KERNELS:
            rs = [r for r in recs if r["kernel"] == kernel]
            final = {}
            for r in sorted(rs, key=lambda r: (r["seed"], r["retry"])):
                final[r["seed"]] = r
            n = len(final)
            cnt = lambda key: sum(1 for r in final.values() if r[key])
            tested = lambda key: sum(1 for r in final.values() if r[key] is not None)
            gt = [r["gen_s"] for r in final.values() if r["gen_s"]]
            tps = [r["tok_per_s"] for r in final.values() if r["tok_per_s"]]
            comp = f"{cnt('compiled')}/{n}" + (f" ({n - tested('compiled')} not tested)" if tested("compiled") < n else "")
            corr = f"{cnt('correct')}/{n}" + (f" ({n - tested('correct')} not tested)" if tested("correct") < n else "")
            api = sum(1 for r in rs if r["api_error"])
            parts.append(f"| {bid} | {kernel} | {cnt('llm_ok')}/{n} ok | {comp} | {corr} | "
                         f"{(sum(gt) / len(gt)):.1f} s | {(sum(tps) / len(tps)):.1f} |" if gt else
                         f"| {bid} | {kernel} | {cnt('llm_ok')}/{n} ok | {comp} | {corr} | — | — |")
            if api:
                parts[-1] += f" ({api} API error, retried)"
        parts.append("\n| ID | Seed | Try | LLM checks | Compiled | Correct | Gen (s) | GPU | OpenMP used | Problem |")
        parts.append("| --- | ---: | ---: | --- | --- | --- | ---: | --- | --- | --- |")
        for r in sorted(recs, key=lambda r: (r["id"], r["seed"], r["retry"])):
            prob = r.get("reason") or r.get("compiler_first_error") or ""
            if r.get("correct") is False:
                prob = "; ".join(f"{t} thr: {v}" for t, v in r["validation"].items() if v != "PASS")[:160]
            prob = re.sub(r"^.*[\\/](attempt\d+\.c)", r"\1", str(prob))
            if not r["pragmas"] and r.get("correct"):
                prob = "no OpenMP: safe abstention (correct, no speedup)"
            prag = "<br>".join(p.replace("|", "\\|") for p in r["pragmas"]) or "none (sequential)"
            gpu = f"{r['ps'].get('gpu_pct')}%" if r["ps"].get("gpu_pct") is not None else "n/a"
            parts.append(f"| {r['id']} | {r['seed']} | {r['retry'] + 1} | {'ok' if r['llm_ok'] else 'rejected'} | "
                         f"{yn(r['compiled'])} | {yn(r['correct'])} | {r['gen_s'] or '—'} | {gpu} | {prag} | "
                         f"{str(prob).replace('|', '/')[:160]} |")
    text = "\n".join(parts) + "\n"
    (OUT / "summary.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if a.model:
        run(a.model)
    if a.summarize or not a.model:
        summarize()
