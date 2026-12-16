"""M2 preliminary experiment: B03 (array sum) on the three local Qwen2.5-Coder sizes.

    python experiments/m2_b03_comparison.py --seeds 2 3            # run generations (writes new run)
    python experiments/m2_b03_comparison.py --summarize             # rebuild the table from saved files

Generation uses src/llm.py (V4, attempt 1 only; no repair).
The compile + correctness check below is a TEMPORARY M2 experiment check, the same one used for the
seed-1 smoke test: gcc -O3 -fopenmp -Wall -Wextra with Member 1's tests/test_array_sum.c, run with
OMP_NUM_THREADS = 1, 2, 4, 8. It is NOT the Member 3 / Member 4 pipeline and does not replace it.
Its results are written to separate attempt1.outcome.json files; llm.py files are never changed.
Failures are kept. A failed generation is retried at most once, in a NEW run folder, and both are kept.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import requests

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src import llm  # noqa: E402

OUT = REPO / "generated" / "b03_model_comparison"
SEED1 = OUT / "seed1_smoke_20261216"
KERNEL = "array_sum"
THREADS = (1, 2, 4, 8)


def ollama_ps(host: str, model: str) -> dict:
    """GPU/CPU split of a loaded model, from Ollama's /api/ps."""
    try:
        for m in requests.get(host + "/api/ps", timeout=10).json().get("models", []):
            if m.get("name") == model or m.get("model") == model:
                size, vram = m.get("size", 0), m.get("size_vram", 0)
                gpu = round(100 * vram / size) if size else None
                return {"size_gb": round(size / 1e9, 2), "vram_gb": round(vram / 1e9, 2), "gpu_pct": gpu,
                        "cpu_pct": None if gpu is None else 100 - gpu, "context": m.get("context_length")}
    except (requests.RequestException, ValueError):
        pass
    return {"gpu_pct": None, "note": "model not listed in /api/ps"}


def unload_all(host: str) -> None:
    try:
        for m in requests.get(host + "/api/ps", timeout=10).json().get("models", []):
            requests.post(host + "/api/generate", json={"model": m["name"], "keep_alive": 0}, timeout=60)
    except (requests.RequestException, ValueError):
        pass
    time.sleep(2)


def compile_and_validate(c_file: str) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        exe = str(Path(tmp) / "test_array_sum.exe")
        cp = subprocess.run(["gcc", "-O3", "-fopenmp", "-Wall", "-Wextra", f"-I{REPO}/benchmarks/sequential",
                             str(REPO / "tests" / "test_array_sum.c"),
                             str(REPO / "benchmarks" / "sequential" / "array_sum.c"), c_file, "-o", exe, "-lm"],
                            capture_output=True, text=True)
        res = {"compiled": cp.returncode == 0, "compiler_output": (cp.stderr or "").strip()[-2000:]}
        if not res["compiled"]:
            return res
        res["validation"] = {}
        for t in THREADS:
            env = dict(os.environ, OMP_NUM_THREADS=str(t), OMP_DYNAMIC="FALSE")
            try:
                p = subprocess.run([exe], capture_output=True, text=True, env=env, timeout=60)
                ok = p.returncode == 0 and "All tests PASSED" in p.stdout
                res["validation"][str(t)] = "PASS" if ok else "FAIL: " + ((p.stdout + p.stderr).strip()
                                                                         .splitlines() or ["no output"])[-1]
            except subprocess.TimeoutExpired:
                res["validation"][str(t)] = "FAIL: timeout"
        res["correct"] = all(v == "PASS" for v in res["validation"].values())
        return res


def run(seeds: list) -> None:
    cfg = llm.load_config()
    host = cfg["llm"]["host"]
    src = (REPO / "benchmarks" / "sequential" / f"{KERNEL}.c").read_text(encoding="utf-8")
    run_id = "b03cmp-" + time.strftime("%Y%m%d-%H%M%S")
    records = []
    for m in cfg["llm"]["models"]:
        model = m["name"]
        unload_all(host)                     # each model starts alone on the GPU
        llm._loaded.clear()
        for seed in seeds:
            g = cfg["llm"]["seeds"].index(seed) + 1
            for retry in (0, 1):
                rid = run_id if retry == 0 else f"{run_id}-retry{retry}"
                c = llm.generate(KERNEL, src, g, model=model, run_id=rid, generated_dir=REPO / "generated")
                rec = {"model": model, "seed": seed, "generation_id": g, "run_id": rid, "retry": retry,
                       "generated": c.code is not None and c.api_error is None, "llm_ok": c.ok,
                       "reason": c.reason, "api_error": c.api_error, "gen_s": c.gen_s, "load_s": c.load_s,
                       "tok_per_s": c.tok_per_s, "out_tokens": c.out_tokens, "free_ram_gb": c.free_ram_gb,
                       "warnings": c.warnings, "ps": ollama_ps(host, model), "candidate": c.files.get("json")}
                if c.ok and "c" in c.files:
                    out = compile_and_validate(c.files["c"])
                    rec.update({k: out.get(k) for k in ("compiled", "correct", "validation")})
                    outcome = Path(c.files["json"]).with_name("attempt1.outcome.json")
                    with open(outcome, "x", encoding="utf-8") as f:
                        json.dump({"source": "M2 B03 experiment check (temporary, not M3/M4)", **out}, f, indent=2)
                else:
                    rec.update({"compiled": None, "correct": None})
                records.append(rec)
                print(json.dumps({k: rec[k] for k in ("model", "seed", "retry", "generated", "reason",
                                                      "gen_s", "tok_per_s", "compiled", "correct")}), flush=True)
                if rec["api_error"] is None and rec["reason"] != llm.TIMEOUT:
                    break                     # retry only on API error / timeout, and only once
                time.sleep(10)
    unload_all(host)
    path = OUT / f"seeds_{'_'.join(map(str, seeds))}_{run_id}.json"
    with open(path, "x", encoding="utf-8") as f:
        json.dump({"run_id": run_id, "kernel": KERNEL, "seeds": seeds, "records": records}, f, indent=2)
    print("saved", path)


def seed1_records() -> list:
    """Seed-1 smoke results, read from the archived files (run 1 + 7B retry)."""
    run1 = json.loads((SEED1 / "results_run1_all_models.json").read_text(encoding="utf-8"))
    run2 = json.loads((SEED1 / "results_run2_7b_retry.json").read_text(encoding="utf-8"))
    recs = []
    for retry, rows in ((0, run1), (1, run2)):
        for r in rows:
            if retry == 0 and r["model"] == "qwen2.5-coder:7b":
                recs.append({"model": r["model"], "seed": 1, "retry": 0, "generated": False,
                             "reason": "api_error", "api_error": "failed to allocate CUDA_Host buffer "
                             "(from a separate diagnostic call; see NOTES.md)", "gen_s": None,
                             "tok_per_s": None, "compiled": None, "correct": None, "ps": None})
                continue
            v = r.get("validate")
            import re
            mm = re.search(r"(\d+%(?:/\d+%)? (?:CPU/GPU|GPU|CPU))", r.get("ps", "") or "")
            split = mm.group(1) if mm else None
            recs.append({"model": r["model"], "seed": 1, "retry": retry, "generated": r.get("n_blocks", 0) > 0,
                         "reason": None, "gen_s": r.get("gen_s"), "tok_per_s": r.get("tok_per_s"),
                         "compiled": r.get("compile_ok"),
                         "correct": None if v is None else all(x == "PASS" for x in v.values()),
                         "ps": {"text": split}})
    return recs


def summarize() -> None:
    cfg = llm.load_config()
    recs = seed1_records()
    for f in sorted(OUT.glob("seeds_*.json")):
        recs += json.loads(f.read_text(encoding="utf-8"))["records"]
    lines = ["| Model | Generation Time | Tokens/sec | Compilation | Correctness |",
             "| ----- | --------------: | ---------: | ----------- | ----------- |"]
    detail = ["| Model | Seed | Try | Generated | Gen time (s) | Tok/s | GPU/CPU | Compiled | Correct (1/2/4/8 thr) | Note |",
              "| --- | ---: | ---: | --- | ---: | ---: | --- | --- | --- | --- |"]
    for m in cfg["llm"]["models"]:
        rs = sorted([r for r in recs if r["model"] == m["name"]], key=lambda r: (r["seed"], r["retry"]))
        for r in rs:
            ps = r.get("ps") or {}
            split = ps.get("text") or (f"{ps['gpu_pct']}% GPU / {ps['cpu_pct']}% CPU" if ps.get("gpu_pct") is not None
                                       else "n/a")
            yn = lambda v: "Not tested" if v is None else ("Pass" if v else "Fail")
            detail.append(f"| {m['params']} | {r['seed']} | {r['retry'] + 1} | {'yes' if r['generated'] else 'no'} | "
                          f"{r['gen_s'] if r['gen_s'] is not None else '—'} | {r['tok_per_s'] or '—'} | {split} | "
                          f"{yn(r['compiled'])} | {yn(r['correct'])} | {r.get('reason') or ''} |")
        final = {}
        for r in rs:                                   # last try per seed counts for quality
            final[r["seed"]] = r
        gens = [r for r in final.values() if r["generated"]]
        api_fail = sum(1 for r in rs if r.get("reason") in ("api_error", "timeout"))
        gt = [r["gen_s"] for r in gens if r["gen_s"] is not None]
        tps = [r["tok_per_s"] for r in gens if r["tok_per_s"]]
        comp = [r for r in final.values() if r["compiled"] is not None]
        corr = [r for r in final.values() if r["correct"] is not None]
        n = len(final)
        ctext = f"{sum(r['compiled'] for r in comp)}/{n} pass" if comp else "Not tested"
        if len(comp) < n and comp:
            ctext += f" ({n - len(comp)} not tested)"
        vtext = f"{sum(r['correct'] for r in corr)}/{n} pass" if corr else "Not tested"
        if len(corr) < n and corr:
            vtext += f" ({n - len(corr)} not tested)"
        note = f" ¹" if api_fail else ""
        lines.append(f"| {m['params']}{note} | {sum(gt) / len(gt):.1f} s | {sum(tps) / len(tps):.1f} | {ctext} | {vtext} |"
                     if gt else f"| {m['params']} | Not tested | Not tested | {ctext} | {vtext} |")
    text = ("# B03 preliminary model comparison (PRELIMINARY: one kernel, 3 seeds)\n\n"
            + "\n".join(lines)
            + "\n\nAverages over seeds that produced an answer. Generation time = Ollama eval_duration "
              "(model load time excluded). Correctness = Member 1's test_array_sum passes at 1, 2, 4 and 8 threads "
              "(M2 experiment check, not the M3/M4 pipeline). 'Not tested' = not compiled / not validated.\n"
              "¹ includes 1 API failure (out of memory) that was retried once with the same settings; "
              "the failure is kept and listed below.\n\n## Every attempt\n\n" + "\n".join(detail) + "\n")
    (OUT / "summary.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=[])
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if a.seeds:
        run(a.seeds)
    if a.summarize or not a.seeds:
        summarize()
