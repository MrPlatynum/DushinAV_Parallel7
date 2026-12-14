#!/usr/bin/env python3
"""
Один замер для benchmark.py: mpiexec -n P python scripts/worker.py N TARGET_SECONDS
Печатает одну строку JSON. Время каждого повтора — максимум по процессам; в отчёт идут медианы повторов.
При P = 1 в том же цикле, вперемежку с параллельной версией, меряются и последовательные.
"""

import json
import sys
from pathlib import Path

import numpy as np
from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tridiagonal import (  # noqa: E402
    generate,
    thomas,
    thomas_factor,
    thomas_lecture,
    thomas_solve,
)
from tridiagonal_parallel import (  # noqa: E402
    PHASES,
    distribute,
    gather_solution,
    parallel_tridiagonal_matrix_algorithm,
)

COMM = MPI.COMM_WORLD
RANK, SIZE = COMM.Get_rank(), COMM.Get_size()
MIN_REPEATS, MAX_REPEATS = 3, 200


def timed(func, *args):
    t0 = MPI.Wtime()
    result = func(*args)
    return MPI.Wtime() - t0, result


def parallel_once(parts):
    timer: dict = {}
    COMM.Barrier()
    t0 = MPI.Wtime()
    x_part = parallel_tridiagonal_matrix_algorithm(COMM, *parts, timer=timer)
    total = COMM.allreduce(MPI.Wtime() - t0, op=MPI.MAX)
    phases = {k: COMM.allreduce(timer[k], op=MPI.MAX) for k in PHASES}
    return total, phases, x_part


def summary(samples):
    return {
        "median": float(np.median(samples)),
        "min": float(np.min(samples)),
        "mean": float(np.mean(samples)),
        "repeats": len(samples),
    }


def main():
    N, target = int(sys.argv[1]), float(sys.argv[2])
    a = b = c = d = x_true = None
    if RANK == 0:
        a, b, c, d, x_true = generate(N, "random", seed=1)
    COMM.Barrier()
    t0 = MPI.Wtime()
    parts = distribute(COMM, a, b, c, d)
    t_distribute = COMM.allreduce(MPI.Wtime() - t0, op=MPI.MAX)

    estimate, _, x_part = parallel_once(parts)
    t0 = MPI.Wtime()
    x = gather_solution(COMM, x_part)
    t_gather = COMM.allreduce(MPI.Wtime() - t0, op=MPI.MAX)
    if SIZE == 1:
        estimate += (
            timed(thomas_lecture, a, b, c, d)[0] + 3 * timed(thomas, a, b, c, d)[0]
        )
    repeats = int(min(MAX_REPEATS, max(MIN_REPEATS, target / estimate)))
    repeats = COMM.bcast(repeats, root=0)

    totals, phases = [], {k: [] for k in PHASES}
    seq: dict = {"thomas_lecture": [], "thomas": [], "factor": [], "solve": []}
    for _ in range(repeats):
        total, ph, _ = parallel_once(parts)
        totals.append(total)
        for k in PHASES:
            phases[k].append(ph[k])
        if SIZE == 1:
            seq["thomas_lecture"].append(timed(thomas_lecture, a, b, c, d)[0])
            seq["thomas"].append(timed(thomas, a, b, c, d)[0])
            dt, factors = timed(thomas_factor, a, b, c)
            seq["factor"].append(dt)
            seq["solve"].append(timed(thomas_solve, factors, d)[0])

    if RANK != 0:
        return
    row = {
        "p": SIZE,
        "N": N,
        "distribute": t_distribute,
        "gather": t_gather,
        "parallel": summary(totals),
        "phases": {k: float(np.median(v)) for k, v in phases.items()},
        "error_vs_true": float(np.abs(x - x_true).max()),
        "error_vs_thomas": float(np.abs(x - thomas(a, b, c, d)).max()),
    }
    if SIZE == 1:
        row["sequential"] = {k: summary(v) for k, v in seq.items()}
    print(json.dumps(row))


if __name__ == "__main__":
    main()
