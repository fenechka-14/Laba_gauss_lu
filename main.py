from experiments import (
    experiment_single_system,
    experiment_multiple_rhs,
    experiment_hilbert,
)
from plotter import (
    plot_time_comparison,
    plot_multiple_rhs,
    plot_hilbert_errors,
)


def main() -> None:
    print("=" * 70)
    print("    СРАВНЕНИЕ МЕТОДОВ РЕШЕНИЯ СЛАУ")
    print("    Метод Гаусса и LU-разложение")
    print("=" * 70)
    print("Все эксперименты воспроизводимы: seed = 42")

    single_sizes = [100, 200, 500]
    multiple_rhs_size = 500
    multiple_rhs_counts = [1, 10, 100]
    hilbert_sizes = [5, 10, 15]

    # Эксперимент 4.1
    rows1 = experiment_single_system(single_sizes, seed=42)
    plot_time_comparison(rows1)

    # Эксперимент 4.2
    rows2 = experiment_multiple_rhs(multiple_rhs_size, multiple_rhs_counts, seed=42)
    plot_multiple_rhs(rows2)

    # Эксперимент 4.3
    rows3 = experiment_hilbert(hilbert_sizes)
    plot_hilbert_errors(rows3)

    print("\n" + "=" * 70)
    print("    ВСЕ ЭКСПЕРИМЕНТЫ ЗАВЕРШЕНЫ")
    print("    Результаты в папке 'results/'")
    print("=" * 70)


if __name__ == "__main__":
    main()