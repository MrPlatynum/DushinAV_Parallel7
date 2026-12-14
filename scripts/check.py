#!/usr/bin/env python3
"""
Проверка корректности (этапы 1.2 и 3.1): mpiexec -n P python scripts/check.py

1. На процессе 0: последовательные версии против numpy.linalg.solve с плотной матрицей (N = 100, 1000, 10 000).
2. Рассылка блоков: склеенные блоки совпадают с исходными векторами, размеры отличаются не больше чем на 1.
3. Параллельная прогонка против последовательной и точного решения, в том числе на крайних N = 2P и 2P + 1.
"""

import sys
from pathlib import Path

import numpy as np
from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tridiagonal import (  # noqa: E402
    KINDS,
    generate,
    thomas,
    thomas_factor,
    thomas_lecture,
    thomas_solve,
    to_dense,
)
from tridiagonal_parallel import (  # noqa: E402
    distribute,
    gather_solution,
    parallel_tridiagonal_matrix_algorithm,
)

COMM = MPI.COMM_WORLD
RANK, SIZE = COMM.Get_rank(), COMM.Get_size()
# Ошибка прогонки на матрице (-1, 2, -1) растёт как N^2 * eps (обусловленность), поэтому допуск растёт так же.
TOL = {"random": 1e-12, "poisson": 1e-15}


def tolerance(kind, N):
    return TOL[kind] * (N * N if kind == "poisson" else 1) + 1e-14


def report(ok, label, err):
    print(f"{'OK      ' if ok else 'MISMATCH'} {label}: {err:.2e}", flush=True)
    return ok


def check_sequential():
    ok = True
    for kind in KINDS:
        for N in (1, 2, 100, 1000, 10_000):
            a, b, c, d, x_true = generate(N, kind, seed=N)
            x_ref = np.linalg.solve(to_dense(a, b, c), d)
            for name, x in (
                ("thomas_lecture", thomas_lecture(a, b, c, d)),
                ("thomas", thomas(a, b, c, d)),
                ("thomas_factor+solve", thomas_solve(thomas_factor(a, b, c), d)),
            ):
                err = np.abs(x - x_ref).max()
                label = f"{name:20s} {kind:7s} N={N:<6d} vs numpy.linalg.solve"
                ok &= report(err <= tolerance(kind, N), label, err)
    return ok


def check_parallel(N, kind):
    a = b = c = d = x_true = None
    if RANK == 0:
        a, b, c, d, x_true = generate(N, kind, seed=N + 7)
    parts = distribute(COMM, a, b, c, d)
    rows = [COMM.gather(p, root=0) for p in parts]
    x = gather_solution(COMM, parallel_tridiagonal_matrix_algorithm(COMM, *parts))
    ok = True
    if RANK == 0:
        sizes = [len(p) for p in rows[0]]
        same = all(
            np.array_equal(np.concatenate(r), v) for r, v in zip(rows, (a, b, c, d))
        )
        label = f"distribute {kind:7s} N={N:<6d} blocks {sizes[:4]}"
        ok &= report(same and max(sizes) - min(sizes) <= 1, label, 0.0)
        tol = tolerance(kind, N)
        for name, ref in (("sequential", thomas(a, b, c, d)), ("x_true    ", x_true)):
            err = np.abs(x - ref).max()
            ok &= report(err <= tol, f"parallel   {kind:7s} N={N:<6d} vs {name}", err)
    return COMM.bcast(ok, root=0)


def main():
    ok = COMM.bcast(check_sequential() if RANK == 0 else None, root=0)
    sizes = {2 * SIZE, 2 * SIZE + 1, 3 * SIZE + 1, 100, 1000, 10_000, 100_000}
    for kind in KINDS:
        for N in sorted(sizes):
            ok &= check_parallel(N, kind)
    if RANK == 0:
        print(f"processes = {SIZE}: {'ALL OK' if ok else 'FAILED'}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
