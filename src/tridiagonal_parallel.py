#!/usr/bin/env python3
"""
Параллельный метод прогонки (часть 2, лекция 7).

Строки системы делятся между процессами непрерывными блоками (размеры отличаются не больше чем на 1).
Шаг 1 — в каждом блоке прямым ходом обнуляется нижняя диагональ, начиная со второй строки блока;
шаг 2 — обратным ходом обнуляется верхняя диагональ, начиная с третьей строки снизу. После них каждая строка
блока связывает своё неизвестное только с последними неизвестными своего и предыдущего блоков.
Шаг 3 — первая строка блока передаётся соседу слева (Sendrecv), и он исключает из своей последней строки
неизвестное следующего блока. Последние строки блоков образуют редуцированную трёхдиагональную систему
порядка numprocs; она собирается на процессе 0, решается последовательной прогонкой, и каждый процесс
получает два её решения — последние неизвестные предыдущего и своего блоков, — из которых находит остальные.

Запуск: mpiexec -n 4 python src/tridiagonal_parallel.py [--N 100000] [--kind random|poisson] [--seed 0]
"""

import argparse

import numpy as np
from mpi4py import MPI

try:
    from tridiagonal import KINDS, generate, thomas
except ImportError:
    from .tridiagonal import KINDS, generate, thomas

__all__ = [
    "PHASES",
    "block_sizes",
    "distribute",
    "gather_solution",
    "parallel_tridiagonal_matrix_algorithm",
    "main",
]

PHASES = ("elimination", "exchange", "reduced", "back")


def block_sizes(N, numprocs):
    counts = np.array(
        [N // numprocs + (1 if k < N % numprocs else 0) for k in range(numprocs)],
        dtype=np.int64,
    )
    displs = np.concatenate(([0], np.cumsum(counts)[:-1]))
    return counts, displs


def distribute(comm, a=None, b=None, c=None, d=None):
    """
    Вектора системы есть только на процессе 0; каждый процесс получает свои строки (a, b, c, d) одним
    Scatterv: строки уложены в массив N x 4, поэтому блок строки — непрерывный кусок памяти.
    Элемент a первой строки блока (связь с последним неизвестным предыдущего блока) едет вместе с ней.
    В каждом блоке нужно не меньше двух строк: иначе первая строка блока, которую получает сосед слева,
    связана не с последним неизвестным этого блока, а с первым неизвестным следующего.
    """
    rank, numprocs = comm.Get_rank(), comm.Get_size()
    N = comm.bcast(len(d) if rank == 0 else None, root=0)
    if N < 2 * numprocs:
        raise ValueError(
            f"нужно N >= 2 * числа процессов, а N = {N}, процессов {numprocs}"
        )
    counts, displs = block_sizes(N, numprocs)
    rows = np.column_stack((a, b, c, d)) if rank == 0 else None
    part = np.empty((counts[rank], 4), dtype=np.float64)
    comm.Scatterv(
        [rows, counts * 4, displs * 4, MPI.DOUBLE], [part, MPI.DOUBLE], root=0
    )
    return tuple(np.ascontiguousarray(part[:, k]) for k in range(4))


def gather_solution(comm, x_part):
    """Решение целиком — только на процессе 0."""
    counts = np.array(comm.allgather(len(x_part)), dtype=np.int64)
    displs = np.concatenate(([0], np.cumsum(counts)[:-1]))
    x = np.empty(counts.sum(), dtype=np.float64) if comm.Get_rank() == 0 else None
    comm.Gatherv([x_part, MPI.DOUBLE], [x, counts, displs, MPI.DOUBLE], root=0)
    return x


def parallel_tridiagonal_matrix_algorithm(
    comm, a_part, b_part, c_part, d_part, timer=None
):
    """
    Возвращает свою часть решения. timer — словарь, к значениям которого прибавляется время фаз PHASES.
    Входные массивы не меняются: вычисления идут над их копиями в виде списков Python.
    """
    rank, numprocs = comm.Get_rank(), comm.Get_size()
    N_part = len(d_part)
    t0 = MPI.Wtime()
    a, b = a_part.tolist(), b_part.tolist()
    c, d = c_part.tolist(), d_part.tolist()

    for n in range(1, N_part):
        coef = a[n] / b[n - 1]
        a[n] = -coef * a[n - 1]
        b[n] -= coef * c[n - 1]
        d[n] -= coef * d[n - 1]
    for n in range(N_part - 3, -1, -1):
        coef = c[n] / b[n + 1]
        c[n] = -coef * c[n + 1]
        a[n] -= coef * a[n + 1]
        d[n] -= coef * d[n + 1]
    t1 = MPI.Wtime()

    first_row = np.array([a[0], b[0], c[0], d[0]], dtype=np.float64)
    next_row = np.zeros(4, dtype=np.float64)
    comm.Sendrecv(
        [first_row, 4, MPI.DOUBLE],
        dest=rank - 1 if rank > 0 else MPI.PROC_NULL,
        sendtag=0,
        recvbuf=[next_row, 4, MPI.DOUBLE],
        source=rank + 1 if rank < numprocs - 1 else MPI.PROC_NULL,
        recvtag=0,
    )
    if rank < numprocs - 1:
        coef = c[-1] / next_row[1]
        b[-1] -= coef * next_row[0]
        c[-1] = -coef * next_row[2]
        d[-1] -= coef * next_row[3]
    t2 = MPI.Wtime()

    last_row = np.array([a[-1], b[-1], c[-1], d[-1]], dtype=np.float64)
    reduced = np.empty((numprocs, 4), dtype=np.float64) if rank == 0 else None
    comm.Gather([last_row, 4, MPI.DOUBLE], [reduced, 4, MPI.DOUBLE], root=0)
    pairs = None
    if rank == 0:
        x_reduced = thomas(*reduced.T)
        # Пара (x последней строки предыдущего блока, x своей последней строки). В лекции то же делает
        # Scatterv с перекрывающимися кусками, а стандарт MPI не советует читать элемент корня дважды.
        pairs = np.empty((numprocs, 2), dtype=np.float64)
        pairs[0, 0] = 0.0
        pairs[1:, 0] = x_reduced[:-1]
        pairs[:, 1] = x_reduced
    pair = np.empty(2, dtype=np.float64)
    comm.Scatter([pairs, 2, MPI.DOUBLE], [pair, 2, MPI.DOUBLE], root=0)
    t3 = MPI.Wtime()

    x_prev, x_last = pair.tolist()
    x = [0.0] * N_part
    if rank == 0:
        for n in range(N_part - 1):
            x[n] = (d[n] - c[n] * x_last) / b[n]
    else:
        for n in range(N_part - 1):
            x[n] = (d[n] - a[n] * x_prev - c[n] * x_last) / b[n]
    x[N_part - 1] = x_last
    x_part = np.array(x)
    t4 = MPI.Wtime()

    if timer is not None:
        for key, dt in zip(PHASES, (t1 - t0, t2 - t1, t3 - t2, t4 - t3)):
            timer[key] = timer.get(key, 0.0) + dt
    return x_part


def main():
    parser = argparse.ArgumentParser(description="Параллельный метод прогонки")
    parser.add_argument("--N", type=int, default=100_000, help="порядок системы")
    parser.add_argument("--kind", choices=KINDS, default="random")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="Results_tridiagonal.dat")
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    rank, numprocs = comm.Get_rank(), comm.Get_size()
    if args.N < 2 * numprocs:
        if rank == 0:
            print(
                f"Error: N = {args.N} must be at least 2 * processes ({2 * numprocs})"
            )
        raise SystemExit(1)
    a = b = c = d = x_true = None
    if rank == 0:
        a, b, c, d, x_true = generate(args.N, args.kind, args.seed)
    parts = distribute(comm, a, b, c, d)

    timer = {}
    comm.Barrier()
    t0 = MPI.Wtime()
    x_part = parallel_tridiagonal_matrix_algorithm(comm, *parts, timer=timer)
    elapsed = comm.reduce(MPI.Wtime() - t0, op=MPI.MAX, root=0)
    phases = {k: comm.reduce(timer[k], op=MPI.MAX, root=0) for k in PHASES}
    x = gather_solution(comm, x_part)
    if rank != 0:
        return

    x_seq = thomas(a, b, c, d)
    np.savetxt(args.output, x)
    print(f"N = {args.N}, kind = {args.kind}, processes = {numprocs}")
    print(
        f"Parallel time:   {elapsed:.6f} s  ("
        + ", ".join(f"{k} {v:.6f}" for k, v in phases.items())
        + ")"
    )
    print(f"max |x - x_seq|  = {np.abs(x - x_seq).max():.3e}")
    print(f"max |x - x_true| = {np.abs(x - x_true).max():.3e}")
    print(f"Result written to {args.output}")


if __name__ == "__main__":
    main()
