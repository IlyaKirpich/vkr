"""
Метрики качества визуальной локализации.

Функции для вычисления ошибки позиционирования в метрах,
агрегированных статистик и визуализации распределения ошибок.
"""

import logging
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

logger = logging.getLogger(__name__)


def haversine_distance(
    lat1: float, lon1: float, lat2: float, lon2: float
) -> float:
    """
    Расстояние между двумя точками на сфере (формула гаверсинусов).

    Args:
        lat1, lon1: координаты первой точки (градусы).
        lat2, lon2: координаты второй точки (градусы).

    Returns:
        Расстояние в метрах.
    """
    R = 6_371_000.0  # средний радиус Земли, м

    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)

    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

    return float(R * c)


def compute_metrics(
    predictions: list[dict[str, float]],
    ground_truth: list[dict[str, float]],
) -> dict[str, Any]:
    """
    Вычисляет агрегированные метрики локализации.

    Args:
        predictions: список {'lat': float, 'lon': float}.
        ground_truth: список {'lat': float, 'lon': float} того же размера.

    Returns:
        Словарь:
        {
            'mean_error_m': float,
            'median_error_m': float,
            'rmse_m': float,
            'recall@1m': float,
            'recall@5m': float,
            'recall@25m': float,
            'recall@100m': float,
            'errors_m': list[float],  # все ошибки
        }

    Raises:
        ValueError: если длины списков не совпадают.
    """
    if len(predictions) != len(ground_truth):
        raise ValueError(
            f"Размеры не совпадают: {len(predictions)} предсказаний "
            f"vs {len(ground_truth)} GT"
        )

    errors = []
    for pred, gt in zip(predictions, ground_truth):
        d = haversine_distance(pred["lat"], pred["lon"], gt["lat"], gt["lon"])
        errors.append(d)

    errors_arr = np.array(errors)

    result: dict[str, Any] = {
        "mean_error_m": float(np.mean(errors_arr)),
        "median_error_m": float(np.median(errors_arr)),
        "rmse_m": float(np.sqrt(np.mean(errors_arr ** 2))),
        "recall@1m": float(np.mean(errors_arr <= 1.0)),
        "recall@5m": float(np.mean(errors_arr <= 5.0)),
        "recall@25m": float(np.mean(errors_arr <= 25.0)),
        "recall@100m": float(np.mean(errors_arr <= 100.0)),
        "errors_m": errors,
    }

    logger.info(
        "Метрики: mean=%.2f м, median=%.2f м, RMSE=%.2f м, "
        "R@5=%.1f%%, R@25=%.1f%%",
        result["mean_error_m"],
        result["median_error_m"],
        result["rmse_m"],
        result["recall@5m"] * 100,
        result["recall@25m"] * 100,
    )
    return result


def plot_error_distribution(
    errors: list[float],
    save_path: str,
    title: str = "CDF ошибки локализации",
) -> None:
    """
    Строит и сохраняет CDF (кумулятивную функцию распределения) ошибок.

    Args:
        errors: список ошибок в метрах.
        save_path: путь для сохранения PNG.
        title: заголовок графика.
    """
    errors_sorted = np.sort(errors)
    cdf = np.arange(1, len(errors_sorted) + 1) / len(errors_sorted)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(errors_sorted, cdf, linewidth=2, color="#2196F3")
    ax.set_xlabel("Ошибка (м)")
    ax.set_ylabel("Доля запросов (CDF)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(left=0)
    ax.set_ylim(0, 1.05)

    # Добавляем пороговые линии
    for threshold, color in [(1, "green"), (5, "orange"), (25, "red")]:
        recall = float(np.mean(np.array(errors) <= threshold))
        ax.axvline(x=threshold, color=color, linestyle="--", alpha=0.5)
        ax.text(
            threshold + 0.5, recall - 0.05,
            f"R@{threshold}m={recall:.0%}",
            fontsize=9, color=color,
        )

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("CDF сохранён: %s", save_path)
