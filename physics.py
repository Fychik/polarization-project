"""Численная модель кодирования изображений в поляризационных компонентах."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np

Array = np.ndarray
Perturbation = Literal["amplitude", "phase", "crosstalk"]
ROUNDING_TOL = 8 * math.ulp(1.0)


def _intensity_array(image: Array) -> Array:
    result = np.asarray(image, dtype=float)
    if result.ndim != 2:
        raise ValueError("Изображение должно быть двумерным массивом яркостей.")
    if not np.all(np.isfinite(result)):
        raise ValueError("В изображении есть нечисловые значения.")
    return result


def as_image(image: Array) -> Array:
    """Проверяет изображение и переводит его в float-массив из диапазона [0, 1]."""
    return np.clip(_intensity_array(image), 0.0, 1.0)


def encode(image_1: Array, image_2: Array, phi0: float = 0.0) -> tuple[Array, Array]:
    """Кодирует две интенсивности в ортогональные комплексные компоненты поля."""
    i1, i2 = as_image(image_1), as_image(image_2)
    if i1.shape != i2.shape:
        raise ValueError("Оба изображения должны иметь одинаковый размер.")
    ex = np.sqrt(i1).astype(complex)
    ey = np.sqrt(i2) * np.exp(1j * phi0)
    return ex, ey


def analyzer(ex: Array, ey: Array, theta_deg: float) -> Array:
    """Возвращает интенсивность за линейным анализатором под углом theta_deg."""
    # На осях ортогональная компонента должна исключаться точно.
    axis = theta_deg % 180
    if axis == 0:
        return np.abs(ex) ** 2
    if axis == 90:
        return np.abs(ey) ** 2
    theta = np.deg2rad(theta_deg)
    transmitted = ex * np.cos(theta) + ey * np.sin(theta)
    return np.abs(transmitted) ** 2


def analytic_intensity(image_1: Array, image_2: Array, theta_deg: float, phi0: float) -> Array:
    """Аналитическая формула интенсивности для идеального поля."""
    i1, i2 = as_image(image_1), as_image(image_2)
    theta = np.deg2rad(theta_deg)
    return (
        i1 * np.cos(theta) ** 2
        + i2 * np.sin(theta) ** 2
        + np.sqrt(i1 * i2) * np.sin(2 * theta) * np.cos(phi0)
    )


def amp_pert(ex: Array, ey: Array, sigma_a: float, rng: np.random.Generator) -> tuple[Array, Array]:
    """Случайное независимое амплитудное возмущение компонентов поля.

    sigma_a — безразмерное стандартное отклонение относительной добавки ξ
    к амплитудному множителю 1 + ξ. При ξ < −1 множитель отрицателен:
    знак компоненты поля меняется, что соответствует сдвигу фазы на π.
    """
    if sigma_a < 0:
        raise ValueError("Уровень шума должен быть неотрицательным.")
    return (
        ex * (1 + rng.normal(0.0, sigma_a, ex.shape)),
        ey * (1 + rng.normal(0.0, sigma_a, ey.shape)),
    )


def phase_pert(ex: Array, ey: Array, sigma_phi: float, rng: np.random.Generator) -> tuple[Array, Array]:
    """Добавляет независимые гауссовы фазовые отклонения в радианах.

    sigma_phi — стандартное отклонение каждой компоненты. Дисперсии
    независимых отклонений складываются, поэтому стандартное отклонение
    изменения разности фаз равно √2 · sigma_phi.
    """
    if sigma_phi < 0:
        raise ValueError("Уровень шума должен быть неотрицательным.")
    return (
        ex * np.exp(1j * rng.normal(0.0, sigma_phi, ex.shape)),
        ey * np.exp(1j * rng.normal(0.0, sigma_phi, ey.shape)),
    )


def crosstalk(ex: Array, ey: Array, epsilon: float) -> tuple[Array, Array]:
    """Модель методички: часть поля каждого канала добавляется во второй канал.

    В обоих каналах перекрёстные члены входят с плюсом. Такое смешение
    в общем случае меняет суммарную интенсивность.
    """
    if epsilon < 0:
        raise ValueError("Коэффициент смешения должен быть неотрицательным.")
    return ex + epsilon * ey, ey + epsilon * ex


def crosstalk_rotation(ex: Array, ey: Array, alpha: float) -> tuple[Array, Array]:
    """Поворачивает вектор поля на угол alpha в радианах.

    В матрице поворота перекрёстные члены имеют противоположные знаки,
    поэтому поворот сохраняет |ex|² + |ey|² в каждом пикселе.
    """
    cos_alpha = np.cos(alpha)
    sin_alpha = np.sin(alpha)
    return ex * cos_alpha - ey * sin_alpha, ex * sin_alpha + ey * cos_alpha


def apply_perturbation(
    ex: Array,
    ey: Array,
    kind: Perturbation,
    level: float,
    rng: np.random.Generator,
) -> tuple[Array, Array]:
    if kind == "amplitude":
        return amp_pert(ex, ey, level, rng)
    if kind == "phase":
        return phase_pert(ex, ey, level, rng)
    if kind == "crosstalk":
        return crosstalk(ex, ey, level)
    raise ValueError(f"Неизвестный вид возмущения: {kind}")


def _metric_arrays(reference: Array, restored: Array) -> tuple[Array, Array]:
    reference, restored = _intensity_array(reference), _intensity_array(restored)
    if reference.shape != restored.shape or not reference.size:
        raise ValueError("Для метрик нужны непустые изображения одинакового размера.")
    return reference, restored


def mse(reference: Array, restored: Array) -> float:
    x, y = _metric_arrays(reference, restored)
    return float(np.mean((x - y) ** 2))


def _psnr_from_mse(value: float, peak: float) -> float:
    if not math.isfinite(peak) or peak <= 0:
        raise ValueError("Опорная интенсивность PSNR должна быть положительной и конечной.")
    # Сравниваем с машинной точностью ошибку интенсивности, а не её квадрат.
    if math.sqrt(value) <= ROUNDING_TOL * peak:
        return math.inf
    return 20 * math.log10(peak) - 10 * math.log10(value)


def psnr(reference: Array, restored: Array, peak: float = 1.0) -> float:
    return _psnr_from_mse(mse(reference, restored), peak)


def corr(reference: Array, restored: Array) -> float:
    x, y = _metric_arrays(reference, restored)
    # Округление не должно создавать корреляцию между однотонными кадрами.
    for frame in (x, y):
        if math.isclose(frame.min(), frame.max(), rel_tol=ROUNDING_TOL, abs_tol=ROUNDING_TOL):
            return math.nan
    x_centered, y_centered = x - x.mean(), y - y.mean()
    denominator = np.sqrt(np.sum(x_centered**2) * np.sum(y_centered**2))
    return math.nan if denominator == 0 else float(np.sum(x_centered * y_centered) / denominator)


def quality(reference: Array, restored: Array, peak: float = 1.0) -> dict[str, float]:
    """Метрики без обрезания интенсивностей; peak = 1 для каналов, 2 для кадра анализатора."""
    value = mse(reference, restored)
    return {"mse": value, "psnr": _psnr_from_mse(value, peak), "corr": corr(reference, restored)}


def recognized(metrics: dict[str, float], corr_threshold: float = 0.9, psnr_threshold: float = 25.0) -> bool:
    return bool(metrics["corr"] >= corr_threshold and metrics["psnr"] >= psnr_threshold)
