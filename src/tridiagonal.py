#!/usr/bin/env python3
"""
Последовательный метод прогонки для A x = d с трёхдиагональной матрицей (часть 1, лекция 7).

Матрица хранится тремя векторами длины N: a — нижняя диагональ (a[0] не используется и равен 0),
b — главная, c — верхняя (c[N-1] не используется и равен 0). Строка n: a[n] x[n-1] + b[n] x[n] + c[n] x[n+1] = d[n].
Метод устойчив для матриц с диагональным преобладанием |b[n]| >= |a[n]| + |c[n]|.
"""

import numpy as np

__all__ = [
    "KINDS",
    "generate",
    "matvec",
    "to_dense",
    "thomas_lecture",
    "thomas",
    "thomas_factor",
    "thomas_solve",
]

KINDS = ("random", "poisson")


def generate(N, kind="random", seed=0):
    """
    Тестовая система с известным решением: (a, b, c, d, x_true), d = A x_true.
    random — случайная матрица со строгим диагональным преобладанием и случайными знаками;
    poisson — матрица (-1, 2, -1) разностной второй производной, как в неявных схемах ЛР8–9
    (преобладание нестрогое, число обусловленности растёт как N^2).
    """
    if N < 1:
        raise ValueError("N должно быть положительным")
    if kind not in KINDS:
        raise ValueError(f"kind должен быть одним из {KINDS}")
    rng = np.random.default_rng(seed)
    if kind == "random":
        a = rng.uniform(-1.0, 1.0, N)
        c = rng.uniform(-1.0, 1.0, N)
        a[0] = c[-1] = 0.0
        sign = rng.choice([-1.0, 1.0], N)
        b = sign * (np.abs(a) + np.abs(c) + rng.uniform(0.5, 1.5, N))
    else:
        a = np.full(N, -1.0)
        c = np.full(N, -1.0)
        a[0] = c[-1] = 0.0
        b = np.full(N, 2.0)
    x_true = rng.uniform(-1.0, 1.0, N)
    return a, b, c, matvec(a, b, c, x_true), x_true


def matvec(a, b, c, x):
    """A x за O(N) операций."""
    y = b * x
    y[1:] += a[1:] * x[:-1]
    y[:-1] += c[:-1] * x[1:]
    return y


def to_dense(a, b, c):
    N = len(b)
    A = np.diag(b)
    if N > 1:
        A += np.diag(a[1:], -1) + np.diag(c[:-1], 1)
    return A


def thomas_lecture(a, b, c, d):
    """
    Вариант лекции: прямой ход обнуляет нижнюю диагональ, обратный ход сразу даёт x.
    Работает с массивами numpy поэлементно. 8N - 7 операций, из них 2N - 1 делений.
    """
    N = len(d)
    b = np.array(b, dtype=np.float64)
    d = np.array(d, dtype=np.float64)
    for n in range(1, N):
        coef = a[n] / b[n - 1]
        b[n] = b[n] - coef * c[n - 1]
        d[n] = d[n] - coef * d[n - 1]
    x = np.empty(N, dtype=np.float64)
    x[N - 1] = d[N - 1] / b[N - 1]
    for n in range(N - 2, -1, -1):
        x[n] = (d[n] - c[n] * x[n + 1]) / b[n]
    return x


def thomas(a, b, c, d):
    """
    Те же формулы, что в thomas_lecture, но над списками Python: индексирование списка и арифметика
    над float в интерпретаторе в несколько раз быстрее, чем над скалярами numpy.
    """
    N = len(d)
    a, c = a.tolist(), c.tolist()
    b, d = b.tolist(), d.tolist()
    for n in range(1, N):
        coef = a[n] / b[n - 1]
        b[n] -= coef * c[n - 1]
        d[n] -= coef * d[n - 1]
    x = [0.0] * N
    x[N - 1] = xn = d[N - 1] / b[N - 1]
    for n in range(N - 2, -1, -1):
        x[n] = xn = (d[n] - c[n] * xn) / b[n]
    return np.array(x)


def thomas_factor(a, b, c):
    """
    Часть прямого хода, не зависящая от правой части: множители m[n] = a[n] / b'[n-1] и обратные
    ведущие элементы w[n] = 1 / b'[n]. 4N - 3 операции, N делений; делается один раз на матрицу.
    """
    N = len(b)
    a, b, c = a.tolist(), b.tolist(), c.tolist()
    m = [0.0] * N
    w = [0.0] * N
    w[0] = wn = 1.0 / b[0]
    for n in range(1, N):
        m[n] = mn = a[n] * wn
        w[n] = wn = 1.0 / (b[n] - mn * c[n - 1])
    return m, w, c


def thomas_solve(factors, d):
    """Прогонка по готовым множителям: 5N - 4 операций и ни одного деления на каждую правую часть."""
    m, w, c = factors
    N = len(d)
    y = d.tolist()
    for n in range(1, N):
        y[n] -= m[n] * y[n - 1]
    x = [0.0] * N
    x[N - 1] = xn = y[N - 1] * w[N - 1]
    for n in range(N - 2, -1, -1):
        x[n] = xn = (y[n] - c[n] * xn) * w[n]
    return np.array(x)
