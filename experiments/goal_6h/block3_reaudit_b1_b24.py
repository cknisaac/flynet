"""6-Hour Goal Run — Block 3: Honest Zero-Bypass Re-Audit of Legacy B1-B24 Suite.

Executes `tests/test_r3_invivo_validation.py`, `tests/test_r4_invivo_validation.py`, and
`tests/test_r5_invivo_validation.py` via pytest and parses exact per-benchmark PASS/FAIL
status into `experiments/results/goal_6h/block3_b1_b24_reaudit.json`.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent.parent


def _run_suite(test_file: str) -> dict:
    t0 = time.perf_counter()
    env = dict(**__import__("os").environ)
    env["PYTHONPATH"] = str(_ROOT / "src")
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", test_file, "-v", "--tb=line", "--no-header"],
        cwd=str(_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    dt = round(time.perf_counter() - t0, 2)
    items = {}
    for line in (proc.stdout + "\n" + proc.stderr).splitlines():
        m = re.search(r"(test_b\d{2}_[a-zA-Z0-9_]+)\s+(PASSED|FAILED|SKIPPED|ERROR)", line)
        if m:
            items[m.group(1)] = m.group(2)
    return {
        "file": test_file,
        "returncode": proc.returncode,
        "runtime_s": dt,
        "n_pass": sum(1 for v in items.values() if v == "PASSED"),
        "n_fail": sum(1 for v in items.values() if v != "PASSED"),
        "results": items,
        "tail": "\n".join(proc.stdout.splitlines()[-40:]),
    }


def main() -> int:
    suites = [
        "tests/test_r3_invivo_validation.py",
        "tests/test_r4_invivo_validation.py",
        "tests/test_r5_invivo_validation.py",
    ]
    out = {}
    tot_p, tot_f = 0, 0
    for s in suites:
        print(f"Running {s} ...")
        r = _run_suite(s)
        out[s] = r
        tot_p += r["n_pass"]
        tot_f += r["n_fail"]
        print(f"  -> {r['n_pass']} PASSED, {r['n_fail']} FAILED ({r['runtime_s']} s)")
        for name, st in r["results"].items():
            if st != "PASSED":
                print(f"     [{st}] {name}")

    out_p = _ROOT / "experiments/results/goal_6h/block3_b1_b24_reaudit.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "version": "1.5.1",
        "total_passed": tot_p,
        "total_failed": tot_f,
        "suites": out,
    }
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote {out_p}: {tot_p} PASSED, {tot_f} FAILED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
