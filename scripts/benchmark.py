#!/usr/bin/env python3
"""
Замеры части 3 (около 25 минут): python scripts/benchmark.py
Сырые результаты — report/raw/strong.json, графики и таблицы строит analyze.py.
Переменные окружения: MPIEXEC — путь к mpiexec, LAB7_PROCS — список чисел процессов, LAB7_SIZES — список N,
LAB7_OUTPUT — имя файла результатов в report/raw (по умолчанию strong).
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "report" / "raw"
PROCS = [int(v) for v in os.environ.get("LAB7_PROCS", "1,2,4,8").split(",")]
SIZES = [
    int(float(v))
    for v in os.environ.get("LAB7_SIZES", "1e2,1e3,1e4,1e5,1e6,1e7").split(",")
]
# Каждый запуск повторяет решение, пока не наберётся столько секунд (но не меньше 3 повторов).
TARGET_SECONDS = 2.0
# Время от запуска к запуску гуляет сильнее, чем внутри запуска, поэтому каждую точку запускаем трижды.
LAUNCHES = 3
OUTPUT = RAW / (os.environ.get("LAB7_OUTPUT", "strong") + ".json")


def run_worker(p, N):
    mpiexec = os.environ.get("MPIEXEC") or shutil.which("mpiexec")
    if mpiexec is None:
        sys.exit(
            "mpiexec не найден: добавьте MPI в PATH или задайте переменную MPIEXEC"
        )
    cmd = [mpiexec, "-n", str(p), sys.executable, str(ROOT / "scripts" / "worker.py")]
    out = subprocess.run(
        cmd + [str(N), str(TARGET_SECONDS)], capture_output=True, text=True, check=True
    ).stdout
    return json.loads(out.strip().splitlines()[-1])


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    rows = []
    for N in SIZES:
        for p in PROCS:
            if N < 2 * p:
                continue
            launches = [run_worker(p, N) for _ in range(LAUNCHES)]
            medians = [r["parallel"]["median"] for r in launches]
            rows.append({"p": p, "N": N, "launches": launches})
            line = (
                f"N={N:<9d} p={p}: parallel "
                + " / ".join(f"{1e3 * t:.3f}" for t in medians)
                + " ms"
            )
            if p == 1:
                seq = [r["sequential"]["thomas"]["median"] for r in launches]
                line += ", thomas " + " / ".join(f"{1e3 * t:.3f}" for t in seq) + " ms"
            print(line, flush=True)
            with open(OUTPUT, "w", encoding="utf-8") as f:
                json.dump(rows, f, indent=2)
    print(f"Saved to {OUTPUT}")


if __name__ == "__main__":
    main()
