# Построение графиков по результатам экспериментов

import os
from typing import List


def plot_time_comparison(rows: List, filename: str = "experiment1_plot.png") -> None:
    """
    График: зависимость времени от размера матрицы (эксперимент 4.1).
    Сравнивает все три метода на одном графике.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib не установлен — график не построен.")
        print("  Установите: pip install matplotlib")
        return

    n_values = []
    gauss_times = []
    pivot_times = []
    lu_times = []

    for row in rows:
        n = row[0]
        n_values.append(n)

        # row[1] — Gauss, row[2] — Gauss pivot, row[5] — LU total
        gauss_times.append(row[1] if isinstance(row[1], (int, float)) else None)
        pivot_times.append(row[2] if isinstance(row[2], (int, float)) else None)
        lu_times.append(row[5] if isinstance(row[5], (int, float)) else None)

    plt.figure(figsize=(10, 6))

    plt.plot(n_values, gauss_times, "o-", label="Gauss (no pivot)", linewidth=2, markersize=6)
    plt.plot(n_values, pivot_times, "s--", label="Gauss (partial pivot)", linewidth=2, markersize=6)
    plt.plot(n_values, lu_times, "^:", label="LU (total)", linewidth=2, markersize=6)

    plt.xlabel("Размер матрицы n", fontsize=12)
    plt.ylabel("Время, секунды", fontsize=12)
    plt.title("Сравнение времени решения одной СЛАУ", fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    os.makedirs("results", exist_ok=True)
    filepath = os.path.join("results", filename)
    plt.savefig(filepath, dpi=150)
    plt.close()
    print(f"  График сохранён: {filepath}")


def plot_multiple_rhs(rows: List, filename: str = "experiment2_plot.png") -> None:
    """
    График: зависимость времени от количества правых частей (эксперимент 4.2).
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib не установлен — график не построен.")
        return

    k_values = []
    gauss_times = []
    lu_times = []

    for row in rows:
        k_values.append(row[0])
        gauss_times.append(row[1])
        lu_times.append(row[4])

    plt.figure(figsize=(10, 6))

    plt.plot(k_values, gauss_times, "o-", label="Метод Гаусса (k раз)", linewidth=2, markersize=8)
    plt.plot(k_values, lu_times, "s-", label="LU (1 раз + k решений)", linewidth=2, markersize=8)

    plt.xlabel("Количество правых частей k", fontsize=12)
    plt.ylabel("Время, секунды", fontsize=12)
    plt.title("Сравнение времени при множественных правых частях (n = 500)", fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    os.makedirs("results", exist_ok=True)
    filepath = os.path.join("results", filename)
    plt.savefig(filepath, dpi=150)
    plt.close()
    print(f"  График сохранён: {filepath}")


def plot_hilbert_errors(rows: List, filename: str = "experiment3_plot.png") -> None:
    """
    График: относительная погрешность для матрицы Гильберта (эксперимент 4.3).
    Группировка по n, для каждого метода свой столбец.
    """
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("  matplotlib не установлен — график не построен.")
        return

    # Собираем данные
    data = {}  # {n: {method: rel_error}}
    for row in rows:
        n = row[0]
        method = row[1]
        err_str = row[2]
        if n not in data:
            data[n] = {}
        try:
            data[n][method] = float(err_str)
        except ValueError:
            data[n][method] = 0.0

    n_list = sorted(data.keys())
    methods = ["Gauss", "Gauss pivot", "LU"]

    x = np.arange(len(n_list))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 6))

    for i, method in enumerate(methods):
        values = [data[n].get(method, 0) for n in n_list]
        bars = ax.bar(x + i * width, values, width, label=method)
        # Подписываем значения над столбцами
        for bar, val in zip(bars, values):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                        f"{val:.1e}", ha="center", va="bottom", fontsize=8, rotation=90)

    ax.set_xlabel("Размер матрицы n", fontsize=12)
    ax.set_ylabel("Относительная погрешность", fontsize=12)
    ax.set_title("Точность методов на матрице Гильберта", fontsize=14)
    ax.set_xticks(x + width)
    ax.set_xticklabels(n_list)
    ax.legend(fontsize=11)
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()

    os.makedirs("results", exist_ok=True)
    filepath = os.path.join("results", filename)
    plt.savefig(filepath, dpi=150)
    plt.close()
    print(f"  График сохранён: {filepath}")