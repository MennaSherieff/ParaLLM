"""Smoke test: B03 array_sum on each Qwen2.5-Coder size. Not llm.py - a one-off check."""
import json, os, re, subprocess, sys, time
import requests

REPO = r"C:/Users/Zakaria/Downloads/parallel/ParaLLM"
OUT = os.path.dirname(os.path.abspath(__file__))
cfg = json.load(open(f"{REPO}/config.json"))["llm"]
prompt_tpl = open(f"{REPO}/{cfg['prompt_file']}", encoding="utf8").read()
src = open(f"{REPO}/benchmarks/sequential/array_sum.c", encoding="utf8").read()
prompt = (prompt_tpl.replace("{{KERNEL_NAME}}", "array_sum").replace("{{SEQ_NAME}}", "array_sum_seq")
          .replace("{{OMP_NAME}}", "array_sum_omp").replace("{{SOURCE_CODE}}", src.strip()))
assert "{{" not in prompt
FORBIDDEN = re.compile(r"\b(system|popen|exec[lv]p?e?|fork|fopen|remove|unlink|socket|connect|main)\s*\(")
SEED = cfg["seeds"][0]

results = []
ONLY = os.environ.get("ONLY")
for m in cfg["models"]:
    if ONLY and m["name"] != ONLY:
        continue
    name = m["name"]
    d = os.path.join(OUT, name.replace(":", "_"))
    os.makedirs(d, exist_ok=True)
    r = {"model": name}
    t0 = time.time()
    resp = requests.post(f"{cfg['host']}/api/generate", timeout=cfg["timeout_seconds"], json={
        "model": name, "prompt": prompt, "stream": False, "keep_alive": "5m",
        "options": {"temperature": cfg["temperature"], "seed": SEED, "num_ctx": cfg["num_ctx"],
                    "num_predict": cfg["num_predict"]}}).json()
    r["wall_s"] = round(time.time() - t0, 2)
    r["load_s"] = round(resp.get("load_duration", 0) / 1e9, 2)
    r["gen_s"] = round(resp.get("eval_duration", 0) / 1e9, 2)
    r["prompt_tokens"] = resp.get("prompt_eval_count")
    r["out_tokens"] = resp.get("eval_count")
    r["tok_per_s"] = round(r["out_tokens"] / r["gen_s"], 1) if r["gen_s"] else None
    r["ps"] = subprocess.run(["ollama", "ps"], capture_output=True, text=True).stdout.strip()
    r["api_error"] = resp.get("error")
    raw = resp.get("response", "")
    open(os.path.join(d, "response_raw.txt"), "w", encoding="utf8").write(raw)
    blocks = re.findall(r"```(?:c|C)?\s*\n(.*?)```", raw, re.S)
    code = blocks[0] if blocks else None
    r["n_blocks"] = len(blocks)
    r["text_outside_block"] = bool(re.sub(r"```(?:c|C)?\s*\n.*?```", "", raw, flags=re.S).strip())
    if code is None:
        r["status"] = "no_code"; results.append(r); continue
    cfile = os.path.join(d, "array_sum_omp.c")
    open(cfile, "w", encoding="utf8").write(code)
    r["has_omp_name"] = bool(re.search(r"double\s+array_sum_omp\s*\(\s*const\s+double\s*\*\s*input\s*,\s*size_t\s+n\s*\)", code))
    bad = FORBIDDEN.findall(code)
    if bad:
        r["status"] = f"unsafe_code {bad}"; results.append(r); continue
    exe = os.path.join(d, "test_array_sum.exe")
    cp = subprocess.run(["gcc", "-O3", "-fopenmp", "-Wall", "-Wextra", f"-I{REPO}/benchmarks/sequential",
                         f"{REPO}/tests/test_array_sum.c", f"{REPO}/benchmarks/sequential/array_sum.c", cfile,
                         "-o", exe, "-lm"], capture_output=True, text=True)
    r["compile_ok"] = cp.returncode == 0
    r["compile_msg"] = (cp.stderr or "").strip()[-1500:]
    if r["compile_ok"]:
        r["validate"] = {}
        for t in (1, 2, 4, 8):
            env = dict(os.environ, OMP_NUM_THREADS=str(t), OMP_DYNAMIC="FALSE")
            try:
                p = subprocess.run([exe], capture_output=True, text=True, env=env, timeout=60)
                ok = p.returncode == 0 and "All tests PASSED" in p.stdout
                r["validate"][t] = "PASS" if ok else "FAIL: " + (p.stdout + p.stderr).strip().splitlines()[-1]
            except subprocess.TimeoutExpired:
                r["validate"][t] = "FAIL: timeout"
    # unload so the next model gets the whole GPU
    requests.post(f"{cfg['host']}/api/generate", json={"model": name, "keep_alive": 0}, timeout=60)
    time.sleep(2)
    r["status"] = "done"
    results.append(r)
    print(json.dumps(r, indent=1), flush=True)

json.dump(results, open(os.path.join(OUT, "results_" + (ONLY or "all").replace(":", "_") + ".json"), "w"), indent=1)
