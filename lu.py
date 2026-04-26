# LU-разложение и решение треугольных систем

from matrix_utils import Matrix, Vector, Tuple
from gauss import forward_substitution, backward_substitution


def lu_decomposition(a: Matrix, eps: float = 1e-12) -> Tuple[Matrix, Matrix]:
    """
    LU-разложение матрицы A без перестановок.

    Возвращает (L, U), где:
        L — нижнетреугольная матрица с единицами на диагонали
        U — верхнетреугольная матрица
        A = L·U
    """
    n = len(a)
    l = [[0.0] * n for _ in range(n)]
    u = [[0.0] * n for _ in range(n)]

    # Инициализация диагонали L единицами
    for i in range(n):
        l[i][i] = 1.0

    for k in range(n):
        # Вычисляем строку U
        for j in range(k, n):
            s = sum(l[k][s] * u[s][j] for s in range(k))
            u[k][j] = a[k][j] - s

        # Проверяем pivot
        if abs(u[k][k]) < eps:
            raise ValueError(
                f"LU-разложение без перестановок невозможно: "
                f"маленький pivot на шаге {k}: U[{k}][{k}] = {u[k][k]}"
            )

        # Вычисляем столбец L
        for i in range(k + 1, n):
            s = sum(l[i][s] * u[s][k] for s in range(k))
            l[i][k] = (a[i][k] - s) / u[k][k]

    return l, u


def solve_with_lu(l: Matrix, u: Matrix, b: Vector) -> Vector:
    """
    Решение СЛАУ с использованием LU-разложения.
    Решает L·y = b, затем U·x = y.
    """
    y = forward_substitution(l, b)
    return backward_substitution(u, y)