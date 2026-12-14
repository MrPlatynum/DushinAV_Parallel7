#!/usr/bin/env python3
"""Графики и таблицы ЛР7 из report/raw/strong.json: python scripts/analyze.py"""

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "report"
RAW = REPORT / "raw"
PHASES = ("elimination", "exchange", "reduced", "back")
PHASE_LABELS = {
    "elimination": "шаги 1–2",
    "exchange": "Sendrecv + шаг 3",
    "reduced": "Gather, редуцированная система, Scatter",
    "back": "восстановление x",
}
SEQUENTIAL = (
    ("thomas_lecture", "последовательная, numpy поэлементно", "tab:gray", "s--"),
    ("thomas", "последовательная, списки Python", "k", "s-"),
    ("factor_solve", "разложение + прогонка", "tab:brown", "d:"),
    ("solve", "прогонка по готовому разложению", "tab:olive", "d--"),
)


def median_over_launches(values):
    return float(np.median(values))


def load():
    with open(RAW / "strong.json", encoding="utf-8") as f:
        rows = json.load(f)
    points = {}
    for r in rows:
        launches = r["launches"]
        par = [x["parallel"]["median"] for x in launches]
        point = {
            "N": r["N"],
            "p": r["p"],
            "time": median_over_launches(par),
            "spread": (max(par) - min(par)) / median_over_launches(par),
            "phases": {
                k: median_over_launches([x["phases"][k] for x in launches])
                for k in PHASES
            },
            "distribute": median_over_launches([x["distribute"] for x in launches]),
            "error_vs_true": max(x["error_vs_true"] for x in launches),
            "error_vs_thomas": max(x["error_vs_thomas"] for x in launches),
        }
        if r["p"] == 1:
            seq = {
                k: median_over_launches(
                    [x["sequential"][k]["median"] for x in launches]
                )
                for k in ("thomas_lecture", "thomas", "factor", "solve")
            }
            seq["factor_solve"] = seq["factor"] + seq["solve"]
            point["sequential"] = seq
        points[(r["N"], r["p"])] = point
    return points


def model_speedup(N, p):
    """Оценка по числу операций: последовательно 8N - 7, параллельно 17N/p + 8p - 24 (раздел 6.1 отчёта)."""
    return (8 * N - 7) / (17 * N / p + 8 * p - 24)


def tables(points):
    sizes = sorted({N for N, _ in points})
    strong, sequential = [], []
    for N in sizes:
        base = points[(N, 1)]
        seq = base["sequential"]
        sequential.append(
            {
                "N": N,
                **{f"{k}_ms": round(1e3 * v, 4) for k, v in seq.items()},
                "parallel_p1_ms": round(1e3 * base["time"], 4),
                "lecture_vs_thomas": round(seq["thomas_lecture"] / seq["thomas"], 3),
                "parallel_p1_vs_thomas": round(base["time"] / seq["thomas"], 3),
                "solve_vs_thomas": round(seq["solve"] / seq["thomas"], 3),
                "thomas_ns_per_row": round(1e9 * seq["thomas"] / N, 1),
            }
        )
        for p in sorted(p for n, p in points if n == N):
            pt = points[(N, p)]
            s = seq["thomas"] / pt["time"]
            s_self = base["time"] / pt["time"]
            strong.append(
                {
                    "N": N,
                    "p": p,
                    "ms": round(1e3 * pt["time"], 4),
                    "launch_spread": round(pt["spread"], 3),
                    "speedup": round(s, 3),
                    "efficiency": round(s / p, 3),
                    "speedup_self": round(s_self, 3),
                    "efficiency_self": round(s_self / p, 3),
                    "model_speedup": round(model_speedup(N, p), 3),
                    **{f"{k}_ms": round(1e3 * pt["phases"][k], 4) for k in PHASES},
                    "distribute_ms": round(1e3 * pt["distribute"], 4),
                    "error_vs_thomas": pt["error_vs_thomas"],
                    "error_vs_true": pt["error_vs_true"],
                }
            )
    return strong, sequential


def plot_time_vs_N(points):
    sizes = sorted({N for N, _ in points})
    procs = sorted({p for _, p in points})
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for key, label, color, style in SEQUENTIAL:
        ax.plot(
            sizes,
            [1e3 * points[(N, 1)]["sequential"][key] for N in sizes],
            style,
            color=color,
            label=label,
        )
    for p, color in zip(procs, ("tab:blue", "tab:orange", "tab:green", "tab:red")):
        ns = [N for N in sizes if (N, p) in points]
        ax.plot(
            ns,
            [1e3 * points[(N, p)]["time"] for N in ns],
            "o-",
            color=color,
            label=f"параллельная, p = {p}",
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("порядок системы N")
    ax.set_ylabel("время решения, мс")
    ax.set_title("Время решения от размера системы")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(REPORT / "time_vs_N.png", dpi=110)
    plt.close(fig)


def plot_speedup(strong):
    sizes = sorted({r["N"] for r in strong})
    procs = sorted({r["p"] for r in strong})
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(sizes)))
    for N, color in zip(sizes, colors):
        rows = [r for r in strong if r["N"] == N]
        ps = [r["p"] for r in rows]
        label = f"N = 10^{int(round(np.log10(N)))}"
        axes[0].plot(ps, [r["speedup"] for r in rows], "o-", color=color, label=label)
        axes[1].plot(
            ps, [r["speedup_self"] for r in rows], "o-", color=color, label=label
        )
        axes[2].plot(
            ps, [r["efficiency"] for r in rows], "o-", color=color, label=label
        )
    big = max(sizes)
    axes[0].plot(
        procs,
        [model_speedup(big, p) for p in procs],
        "r:",
        label="модель 8N / (17N/p + 8p)",
    )
    axes[0].plot(procs, procs, "k:", lw=1, label="идеал p")
    axes[1].plot(procs, procs, "k:", lw=1, label="идеал p")
    axes[2].plot(
        procs, [model_speedup(big, p) / p for p in procs], "r:", label="модель"
    )
    axes[2].axhline(1.0, color="k", ls=":", lw=1)
    titles = (
        "ускорение относительно последовательной прогонки",
        "ускорение относительно параллельной версии при p = 1",
        "эффективность (относительно последовательной)",
    )
    for ax, title in zip(axes, titles):
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("число процессов p")
        ax.set_xticks(procs)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    axes[2].set_ylim(0, 1.1)
    fig.tight_layout()
    fig.savefig(REPORT / "speedup.png", dpi=110)
    plt.close(fig)


def plot_phases(points):
    sizes = sorted({N for N, _ in points})
    shown = [N for N in sizes if N >= 10_000]
    procs = sorted({p for _, p in points})
    fig, axes = plt.subplots(1, len(shown), figsize=(4.2 * len(shown), 4.2))
    colors = ("tab:blue", "tab:red", "tab:purple", "tab:green")
    for ax, N in zip(np.atleast_1d(axes), shown):
        ps = [p for p in procs if (N, p) in points]
        bottom = np.zeros(len(ps))
        for k, color in zip(PHASES, colors):
            # Каждая фаза — максимум по процессам, а у разных фаз это разные процессы, поэтому доли считаются
            # от суммы фаз, а не от общего времени.
            share = np.array(
                [
                    points[(N, p)]["phases"][k] / sum(points[(N, p)]["phases"].values())
                    for p in ps
                ]
            )
            ax.bar(
                [str(p) for p in ps],
                share,
                bottom=bottom,
                color=color,
                label=PHASE_LABELS[k],
            )
            bottom += share
        ax.set_title(f"N = 10^{int(round(np.log10(N)))}", fontsize=10)
        ax.set_xlabel("число процессов p")
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("доля суммы фаз")
    np.atleast_1d(axes)[0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(REPORT / "phases.png", dpi=110)
    plt.close(fig)


def write_csv(name, table):
    with open(REPORT / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


def main():
    points = load()
    strong, sequential = tables(points)
    write_csv("strong", strong)
    write_csv("sequential", sequential)
    plot_time_vs_N(points)
    plot_speedup(strong)
    plot_phases(points)
    print(f"Saved to {REPORT}")


if __name__ == "__main__":
    main()
