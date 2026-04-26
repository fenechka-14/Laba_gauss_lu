#Проведение экспериментов

import random
import time
import csv
import os
from typing import Sequence

from matrix_utils import (
    Matrix, Vector,
    random_matrix, random_vector, hilbert_matrix,
    mat_vec, residual_norm, relative_error,
    measure_time, safe_measure, format_time,
)
from gauss import gaussian_no_pivot, gaussian_partial_pivot
from lu import lu_decomposition, solve_with_lu


def print_table(headers: list, rows: list) -> None:
    """Выводит таблицу с автоматическим выравниванием."""
    rows = [list(map(str, row)) for row in rows]
    headers = list(map(str, headers))

    widths = []
    for i in range(len(headers)):
        max_len = len(headers[i])
        for row in rows:
            max_len = max(max_len, len(row[i]))
        widths.append(max_len)

    header_line = " | ".join(headers[i].ljust(widths[i]) for i in range(len(headers)))
    separator = "-+-".join("-" * widths[i] for i in range(len(headers)))

    print(header_line)
    print(separator)
    for row in rows:
        print(" | ".join(row[i].ljust(widths[i]) for i in range(len(row))))


def save_csv(filename: str, headers: list, rows: list) -> None:
    """Сохраняет таблицу в CSV-файл."""
    os.makedirs("results", exist_ok=True)
    filepath = os.path.join("results", filename)
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)
    print(f"  Сохранено: {filepath}")


def experiment_single_system(sizes: Sequence[int], seed: int = 42) -> list:
    """Эксперимент 4.1: Сравнение времени решения одной системы."""
    print("\n" + "=" * 70)
    print("4.1 Сравнение времени решения одной системы")
    print("=" * 70)

    headers = [
        "n",
        "Gauss",
        "Gauss pivot",
        "LU decomp",
        "LU solve",
        "LU total",
        "Residual (pivot)",
        "Residual (LU)",
    ]
    rows = []
    rng = random.Random(seed)

    for n in sizes:
        print(f"  n = {n}")
        a = random_matrix(n, rng)
        b = random_vector(n, rng)

        x_gauss, t_gauss, gauss_err = safe_measure(gaussian_no_pivot, a, b)
        x_pivot, t_pivot, pivot_err = safe_measure(gaussian_partial_pivot, a, b)
        lu_result, t_lu_decomp, lu_err = safe_measure(lu_decomposition, a)

        t_lu_solve = None
        x_lu = None
        lu_solve_err = None

        if lu_result is not None:
            l, u = lu_result
            x_lu, t_lu_solve, lu_solve_err = safe_measure(solve_with_lu, l, u, b)

        row = [n]

        for val, err in [
            (t_gauss, gauss_err),
            (t_pivot, pivot_err),
            (t_lu_decomp, lu_err),
            (t_lu_solve, lu_solve_err),
        ]:
            if val is not None:
                row.append(round(val, 6))
            else:
                row.append(f"ERR")

        if t_lu_decomp is not None and t_lu_solve is not None:
            row.append(round(t_lu_decomp + t_lu_solve, 6))
        else:
            row.append("ERR")

        row.append(f"{residual_norm(a, x_pivot, b):.2e}" if x_pivot is not None else "-")
        row.append(f"{residual_norm(a, x_lu, b):.2e}" if x_lu is not None else "-")

        rows.append(row)

    print_table(headers, rows)
    save_csv("experiment1_time.csv", headers, rows)
    return rows


def experiment_multiple_rhs(n: int, k_values: Sequence[int], seed: int = 42) -> list:
    """Эксперимент 4.2: Экономия времени при множественных правых частях."""
    print("\n" + "=" * 70)
    print(f"4.2 Множественные правые части (n = {n})")
    print("=" * 70)

    headers = ["k", "Gauss pivot total", "LU decomp", "LU all solves", "LU total", "Speedup"]
    rows = []
    rng = random.Random(seed)

    a = random_matrix(n, rng)

    try:
        (l, u), t_lu_decomp = measure_time(lu_decomposition, a)
    except ValueError as e:
        print(f"  LU-разложение не удалось: {e}")
        return []

    for k in k_values:
        print(f"  k = {k}")
        right_parts = [random_vector(n, rng) for _ in range(k)]

        start = time.perf_counter()
        for b in right_parts:
            try:
                gaussian_partial_pivot(a, b)
            except ValueError:
                pass
        t_gauss_total = time.perf_counter() - start

        start = time.perf_counter()
        for b in right_parts:
            try:
                solve_with_lu(l, u, b)
            except ValueError:
                pass
        t_lu_solves = time.perf_counter() - start

        t_lu_total = t_lu_decomp + t_lu_solves
        speedup = t_gauss_total / t_lu_total if t_lu_total > 0 else float("inf")

        rows.append([
            k,
            round(t_gauss_total, 6),
            round(t_lu_decomp, 6),
            round(t_lu_solves, 6),
            round(t_lu_total, 6),
            round(speedup, 2),
        ])

    print_table(headers, rows)
    save_csv("experiment2_multiple_rhs.csv", headers, rows)
    return rows


def experiment_hilbert(sizes: Sequence[int]) -> list:
    """Эксперимент 4.3: Проверка точности на матрицах Гильберта."""
    print("\n" + "=" * 70)
    print("4.3 Проверка точности на матрицах Гильберта")
    print("=" * 70)

    headers = ["n", "Method", "Relative error", "Residual"]
    rows = []

    for n in sizes:
        print(f"  n = {n}")
        h = hilbert_matrix(n)
        x_exact = [1.0] * n
        b = mat_vec(h, x_exact)

        methods = [
            ("Gauss", gaussian_no_pivot),
            ("Gauss pivot", gaussian_partial_pivot),
        ]

        for method_name, method in methods:
            try:
                x_approx = method(h, b)
                rows.append([
                    n,
                    method_name,
                    f"{relative_error(x_approx, x_exact):.4e}",
                    f"{residual_norm(h, x_approx, b):.4e}",
                ])
            except ValueError as error:
                rows.append([n, method_name, f"ERR: {error}", "-"])

        try:
            l, u = lu_decomposition(h)
            x_lu = solve_with_lu(l, u, b)
            rows.append([
                n,
                "LU",
                f"{relative_error(x_lu, x_exact):.4e}",
                f"{residual_norm(h, x_lu, b):.4e}",
            ])
        except ValueError as error:
            rows.append([n, "LU", f"ERR: {error}", "-"])

    print_table(headers, rows)
    save_csv("experiment3_hilbert.csv", headers, rows)
    return rows