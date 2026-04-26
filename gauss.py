# Метод Гаусса: без выбора и с частичным выбором ведущего элемента

from matrix_utils import Matrix, Vector, copy_matrix, copy_vector


def backward_substitution(u: Matrix, y: Vector, eps: float = 1e-12) -> Vector:
    """
    Обратная подстановка: решает U·x = y.
    U — верхнетреугольная матрица.
    """
    n = len(u)
    x = [0.0] * n

    for i in range(n - 1, -1, -1):
        s = sum(u[i][j] * x[j] for j in range(i + 1, n))
        pivot = u[i][i]
        if abs(pivot) < eps:
            raise ValueError(
                f"Нулевой или слишком маленький диагональный элемент "
                f"U[{i}][{i}] = {pivot}"
            )
        x[i] = (y[i] - s) / pivot

    return x


def forward_substitution(l: Matrix, b: Vector, eps: float = 1e-12) -> Vector:
    """
    Прямая подстановка: решает L·y = b.
    L — нижнетреугольная матрица.
    """
    n = len(l)
    y = [0.0] * n

    for i in range(n):
        s = sum(l[i][j] * y[j] for j in range(i))
        pivot = l[i][i]
        if abs(pivot) < eps:
            raise ValueError(
                f"Нулевой или слишком маленький диагональный элемент "
                f"L[{i}][{i}] = {pivot}"
            )
        y[i] = (b[i] - s) / pivot

    return y


def gaussian_no_pivot(a: Matrix, b: Vector, eps: float = 1e-12) -> Vector:
    """
    Метод Гаусса без выбора ведущего элемента.
    """
    a = copy_matrix(a)
    b = copy_vector(b)
    n = len(a)

    for k in range(n - 1):
        pivot = a[k][k]
        if abs(pivot) < eps:
            raise ValueError(
                f"Нулевой или слишком маленький ведущий элемент "
                f"на шаге {k}: a[{k}][{k}] = {pivot}"
            )

        for i in range(k + 1, n):
            factor = a[i][k] / pivot
            for j in range(k + 1, n):
                a[i][j] -= factor * a[k][j]
            b[i] -= factor * b[k]

    return backward_substitution(a, b, eps=eps)


def gaussian_partial_pivot(a: Matrix, b: Vector, eps: float = 1e-12) -> Vector:
    """
    Метод Гаусса с частичным выбором ведущего элемента (по столбцу).
    """
    a = copy_matrix(a)
    b = copy_vector(b)
    n = len(a)

    for k in range(n - 1):
        # Поиск максимального по модулю элемента в k-м столбце
        pivot_row = max(range(k, n), key=lambda i: abs(a[i][k]))

        if abs(a[pivot_row][k]) < eps:
            raise ValueError(
                f"Столбец {k} вырожден: "
                f"ведущий элемент слишком мал ({a[pivot_row][k]})"
            )

        # Перестановка строк
        if pivot_row != k:
            a[k], a[pivot_row] = a[pivot_row], a[k]
            b[k], b[pivot_row] = b[pivot_row], b[k]

        pivot = a[k][k]
        for i in range(k + 1, n):
            factor = a[i][k] / pivot
            for j in range(k + 1, n):
                a[i][j] -= factor * a[k][j]
            b[i] -= factor * b[k]

    return backward_substitution(a, b, eps=eps)