##Утилиты: генерация матриц, векторные операции, метрики, замер времени

import math
import random
import time
from typing import List, Tuple, Callable

Matrix = List[List[float]]
Vector = List[float]


#  Копирование

def copy_matrix(a: Matrix) -> Matrix:
    return [list(row) for row in a]


def copy_vector(b: Vector) -> Vector:
    return list(b)


#  Генерация

def random_matrix(n: int, rng: random.Random,
                  low: float = -1.0, high: float = 1.0) -> Matrix:
    """Генерация случайной матрицы n×n."""
    return [[rng.uniform(low, high) for _ in range(n)] for _ in range(n)]


def random_vector(n: int, rng: random.Random,
                  low: float = -1.0, high: float = 1.0) -> Vector:
    """Генерация случайного вектора длины n."""
    return [rng.uniform(low, high) for _ in range(n)]


def hilbert_matrix(n: int) -> Matrix:
    """Генерация матрицы Гильберта H[i][j] = 1/(i+j+1)."""
    return [[1.0 / (i + j + 1) for j in range(n)] for i in range(n)]


#  Векторные операции

def mat_vec(a: Matrix, x: Vector) -> Vector:
    """Умножение матрицы на вектор: A·x."""
    return [sum(a[i][j] * x[j] for j in range(len(x))) for i in range(len(a))]


def vector_sub(a: Vector, b: Vector) -> Vector:
    """Разность двух векторов: a - b."""
    return [a[i] - b[i] for i in range(len(a))]


def norm2(v: Vector) -> float:
    """Евклидова норма (L2) вектора."""
    return math.sqrt(sum(value * value for value in v))


def residual_norm(a: Matrix, x: Vector, b: Vector) -> float:
    """Невязка: ||A·x - b||."""
    return norm2(vector_sub(mat_vec(a, x), b))


def relative_error(x_approx: Vector, x_exact: Vector) -> float:
    """Относительная погрешность: ||x_approx - x_exact|| / ||x_exact||."""
    numerator = norm2(vector_sub(x_approx, x_exact))
    denominator = norm2(x_exact)
    return numerator / denominator if denominator != 0 else numerator


# Замер времени

def measure_time(func: Callable, *args, repeats: int = 1) -> Tuple:
    """
    Замеряет время выполнения функции.
    Возвращает кортеж: (результат функции, время в секундах).
    """
    best_result = None
    best_time = float("inf")

    for _ in range(repeats):
        start = time.perf_counter()
        result = func(*args)
        elapsed = time.perf_counter() - start
        if elapsed < best_time:
            best_time = elapsed
            best_result = result

    return best_result, best_time


def safe_measure(func: Callable, *args) -> Tuple:
    """
    Безопасный замер: перехватывает ValueError.
    Возвращает: (результат, время, сообщение_об_ошибке).
    """
    try:
        result, elapsed = measure_time(func, *args)
        return result, elapsed, None
    except ValueError as error:
        return None, None, str(error)


def format_time(value: float) -> str:
    """Форматирует время в читаемый вид."""
    if value is None:
        return "N/A"
    if value < 0.001:
        return f"{value * 1_000_000:.2f} µs"
    elif value < 1.0:
        return f"{value * 1000:.3f} ms"
    elif value < 60:
        return f"{value:.4f} s"
    else:
        minutes = int(value // 60)
        seconds = value % 60
        return f"{minutes}m {seconds:.2f}s"