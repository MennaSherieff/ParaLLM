"""ParaLLM command line (Member 5).

  python main.py --stage generate    # needs Ollama (run on a Colab GPU)
  python main.py --stage benchmark   # needs only GCC; run on the timing machine
  python main.py                     # both
"""
import argparse
import csv
import json
import os
import platform
import re
import subprocess
import time
from pathlib import Path

from src import benchmark as bm
from src import llm
from src.feedback import run_feedback_loop
from src.optimizer import confirm, select_configuration
from src.validator import KernelValidator

ROOT = Path(__file__).resolve().parent
RAW_FIELDS = ["kernel", "method", "phase", "model", "generation_id", "attempt", "size", "seed",
              "threads", "repetition", "run_id", "compiled", "validated", "fallback", "time_s",
              "generation_s", "failure_reason"]
SUMMARY_FIELDS = ["kernel", "method", "generation_id", "size_name", "size", "config", "threads",
                  "median_s", "min_s", "max_s", "speedup", "efficiency_pct", "note"]


def command_output(command):
    try:
        return subprocess.run(command, capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        return ""


def environment():
    cpu = ""
    if Path("/proc/cpuinfo").is_file():
        found = re.search(r"model name\s*:\s*(.*)", Path("/proc/cpuinfo").read_text())
        cpu = found.group(1) if found else ""
    ram = None
    if Path("/proc/meminfo").is_file():
        match = re.search(r"MemTotal:\s*(\d+)\s+kB", Path("/proc/meminfo").read_text())
        ram = int(match.group(1)) * 1024 if match else None
    return {"os": platform.platform(), "cpu": cpu, "logical_cpus": os.cpu_count(),
            "ram_bytes": ram,
            "gcc": command_output(["gcc", "--version"]).split("\n")[0],
            "gpu": command_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]),
            "time": time.strftime("%Y-%m-%d %H:%M:%S")}


def record_hardware(label):
    """config.json describes M2's laptop; label new attempts with this machine instead."""
    original = llm.load_config

    def patched(*args, **kwargs):
        config = original(*args, **kwargs)
        for entry in config["llm"]["models"]:
            entry["hardware"] = label
        return config

    llm.load_config = patched


def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def generate_stage(kernels, generations, model, out):
    env = environment()
    record_hardware(env["gpu"] or env["cpu"] or "unknown")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    manifest_path = out / "candidates.json"
    records = []
    for kernel in kernels:
        for gen in range(1, generations + 1):
            run_id = f"m5-{stamp}-{kernel}-g{gen}"
            result = run_feedback_loop(kernel, validator=KernelValidator(), run_id=run_id,
                                       generation_id=gen, model=model)
            log = json.loads(Path(result["log_file"]).read_text(encoding="utf-8"))
            if any(e.get("reason") in (llm.API_ERROR, llm.TIMEOUT) for e in log):
                raise SystemExit(f"LLM service problem, not a model result:\n{result.get('diagnostics')}")
            if result["stage"] == "compiler_error":
                raise SystemExit(result["diagnostics"])

            attempts = sorted((ROOT / "generated" / run_id).rglob("attempt*.json"))
            seconds = sum(json.loads(p.read_text(encoding="utf-8"))["seconds"] for p in attempts)
            first = next(e for e in log if e["attempt"] == 1)
            final = None
            if result["success"]:
                final = log[-1]["candidate_file"]
            code = Path(final).read_text(encoding="utf-8") if final else ""
            records.append({
                "kernel": kernel, "generation_id": gen, "model": result["model"], "run_id": run_id,
                "success": result["success"], "fallback": result["fallback"],
                "attempts": result["attempts"], "generation_s": round(seconds, 3),
                "v4_file": relative(first["candidate_file"]) if first.get("candidate_file") else None,
                "v4_compiled": bool(first.get("compiled")),
                "v4_validated": bool(first.get("validated")),
                "v4_failure": first.get("validation_message") or first.get("diagnostics", "")[:300],
                "final_file": relative(final) if final else None,
                "safe_abstention": bool(final) and not re.search(
                    r"#\s*pragma\s+omp[^\n]*\b(parallel|task)", llm._strip_comments(code)),
            })
            manifest_path.write_text(json.dumps(records, indent=2), encoding="utf-8")


class Recorder:
    def __init__(self):
        self.raw, self.summary = [], []

    def add(self, meta, result, size, seed, threads, phase):
        for i, t in enumerate(result["times"] or [None], 1):
            self.raw.append({**meta, "phase": phase, "size": size, "seed": seed, "threads": threads,
                             "repetition": i, "compiled": True, "validated": result["ok"],
                             "time_s": t, "failure_reason": result["reason"]})

    def summarize(self, meta, result, seq, size_name, size, config, threads, note=""):
        good = result["ok"]
        speedup = seq["median"] / result["median"] if good and result["median"] > 0 else None
        self.summary.append({
            "kernel": meta["kernel"], "method": meta["method"],
            "generation_id": meta.get("generation_id", ""), "size_name": size_name, "size": size,
            "config": config, "threads": threads,
            "median_s": result.get("median"), "min_s": result.get("min"), "max_s": result.get("max"),
            "speedup": speedup, "efficiency_pct": 100 * speedup / threads if speedup else None,
            "note": note or result["reason"]})


def write_csv(path, fields, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)


def benchmark_stage(kernels, size_names, threads, runs, seed, out):
    manifest_path = out / "candidates.json"
    records = json.loads(manifest_path.read_text()) if manifest_path.is_file() else []
    if not records:
        raise SystemExit(f"No candidates in {manifest_path}; run --stage generate or copy a recorded manifest")
    if len({(r["kernel"], r["generation_id"]) for r in records}) != len(records):
        raise SystemExit("Duplicate kernel/generation_id entries in candidates.json")
    for record in records:
        for key in ("v4_file", "final_file"):
            value = record.get(key)
            if value and (Path(value).is_absolute() or not (ROOT / value).is_file()):
                raise SystemExit(f"Missing or invalid candidate file: {value}")
    fixed = max(threads)
    rec = Recorder()
    build_root = ROOT / "build/m5"

    for kernel in kernels:
        for size_name in size_names:
            size = bm.SIZES[kernel][size_name]
            print(f"{kernel} {size_name} (N={size})", flush=True)
            v1, _ = bm.build(kernel, "V1", build_root / f"{kernel}_V1")
            meta = {"kernel": kernel, "method": "V1"}
            seq = bm.measure(v1, size, 1, seed, runs)
            if not seq["ok"]:
                raise SystemExit(f"Sequential baseline failed for {kernel}: {seq['reason']}")
            rec.add(meta, seq, size, seed, 1, "tuning")
            rec.summarize(meta, seq, seq, size_name, size, "seq", 1)

            for method in ("V2", "V3"):
                meta = {"kernel": kernel, "method": method}
                exe = None
                for p in threads:
                    note = ""
                    if method == "V2":
                        exe, parallel = bm.build(kernel, "V2", build_root / f"{kernel}_V2_t{p}", p)
                        note = "gcc parallelized" if parallel else "gcc did not parallelize"
                    elif exe is None:
                        exe, _ = bm.build(kernel, "V3", build_root / f"{kernel}_V3")
                    result = bm.measure(exe, size, p, seed, runs)
                    rec.add(meta, result, size, seed, p, "tuning")
                    rec.summarize(meta, result, seq, size_name, size, "fixed", p, note)

            for r in [r for r in records if r["kernel"] == kernel]:
                base = {"kernel": kernel, "model": r["model"], "generation_id": r["generation_id"],
                        "run_id": r["run_id"], "generation_s": r["generation_s"]}
                tag = f"{kernel}_g{r['generation_id']}"

                # V4: first attempt only, fixed thread count.
                meta = {**base, "method": "V4", "attempt": 1, "fallback": False}
                if r["v4_validated"]:
                    exe, _ = bm.build(kernel, "V4", build_root / f"{tag}_V4", candidate=r["v4_file"])
                    result = bm.measure(exe, size, fixed, seed, runs)
                    rec.add(meta, result, size, seed, fixed, "tuning")
                    rec.summarize(meta, result, seq, size_name, size, "fixed", fixed)
                else:
                    rec.raw.append({**meta, "size": size, "seed": seed, "compiled": r["v4_compiled"],
                                    "validated": False,
                                    "failure_reason": r["v4_failure"] or "generation failed"})

                # V5: repaired candidate + thread selection, or sequential fallback.
                meta = {**base, "method": "V5", "attempt": r["attempts"], "fallback": r["fallback"]}
                if not r["success"]:
                    fresh = bm.measure(v1, size, 1, seed, runs)
                    rec.add(meta, fresh, size, seed, 1, "confirm")
                    rec.summarize(meta, fresh, fresh, size_name, size, "selected", 1, "sequential fallback")
                    continue
                exe, _ = bm.build(kernel, "V5", build_root / f"{tag}_V5", candidate=r["final_file"])
                tuned = {}
                for p in threads:
                    tuned[p] = bm.measure(exe, size, p, seed, runs)
                    rec.add(meta, tuned[p], size, seed, p, "tuning")
                    rec.summarize(meta, tuned[p], seq, size_name, size, "fixed", p)
                choice, fresh_seq, fresh = confirm(
                    select_configuration(seq, tuned),
                    lambda: bm.measure(v1, size, 1, seed, runs),
                    lambda p: bm.measure(exe, size, p, seed, runs))
                final = fresh_seq if choice == "seq" else fresh
                p = 1 if choice == "seq" else choice
                rec.add(meta, final, size, seed, p, "confirm")
                note = "safe abstention" if r["safe_abstention"] else (
                    "chose sequential" if choice == "seq" else "parallel speedup")
                rec.summarize(meta, final, fresh_seq, size_name, size, "selected", p, note)

            write_csv(out / "experiments.csv", RAW_FIELDS, rec.raw)
            write_csv(out / "summary.csv", SUMMARY_FIELDS, rec.summary)

    (out / "environment.json").write_text(json.dumps(
        {**environment(), "threads": threads, "runs": runs, "seed": seed}, indent=2))
    print(f"Results written to {out}")


def main():
    cpus = os.cpu_count() or 1
    parser = argparse.ArgumentParser(description="ParaLLM pipeline")
    parser.add_argument("--benchmark", default="all", choices=["all", *bm.KERNELS])
    parser.add_argument("--stage", default="all", choices=["all", "generate", "benchmark"])
    parser.add_argument("--model", default="qwen2.5-coder:3b")
    parser.add_argument("--generations", type=int, default=3, choices=[1, 2, 3])
    parser.add_argument("--sizes", nargs="+", default=["small", "medium", "large"],
                        choices=["small", "medium", "large"])
    parser.add_argument("--threads", nargs="+", type=int,
                        default=[p for p in (1, 2, 4, 8) if p <= cpus])
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    if args.runs < 1 or args.seed < 0:
        parser.error("--runs must be positive and --seed must be nonnegative")
    if not args.threads or any(p < 1 or p > cpus for p in args.threads):
        parser.error(f"--threads must be between 1 and {cpus} on this machine")
    if args.stage in ("all", "benchmark") and not command_output(["gcc", "--version"]):
        parser.error("GCC with OpenMP is required for benchmarking")

    os.chdir(ROOT)  # M3 uses repository-relative paths
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    kernels = bm.KERNELS if args.benchmark == "all" else [args.benchmark]
    if args.stage in ("all", "generate"):
        generate_stage(kernels, args.generations, args.model, out)
    if args.stage in ("all", "benchmark"):
        benchmark_stage(kernels, args.sizes, sorted(set(args.threads)), args.runs, args.seed, out)


if __name__ == "__main__":
    main()
