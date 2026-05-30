"""
Извлечение семантических дескрипторов из масок сегментации.

Поддерживает три типа дескрипторов:
- histogram: глобальная нормированная гистограмма классов;
- spatial_histogram: пространственная гистограмма по сетке N×N;
- combined: конкатенация глобальной + пространственной + доп. признаков.
"""

import logging
from typing import Optional

import numpy as np

from config import Config

logger = logging.getLogger(__name__)


class FeatureExtractor:
    """
    Извлекает дескрипторы фиксированной длины из маски сегментации.

    Attributes:
        config: конфигурация системы.
    """

    def __init__(self, config: Optional[Config] = None) -> None:
        self.config = config or Config()

    def extract(self, mask: np.ndarray) -> np.ndarray:
        """
        Извлекает дескриптор из маски в зависимости от config.FEATURE_TYPE.

        Args:
            mask: маска классов (H, W), значения 0 .. NUM_CLASSES-1.

        Returns:
            Нормированный вектор признаков длины config.feature_dim, dtype float32.

        Raises:
            ValueError: если mask не 2D или содержит недопустимые значения.
        """
        if mask.ndim != 2:
            raise ValueError(f"Ожидается 2D-маска, получено ndim={mask.ndim}")

        ft = self.config.FEATURE_TYPE
        if ft == "histogram":
            vec = self._global_histogram(mask)
        elif ft == "spatial_histogram":
            vec = self._spatial_histogram(mask)
        elif ft == "combined":
            vec = self._combined(mask)
        else:
            raise ValueError(f"Неизвестный FEATURE_TYPE: {ft}")

        return self._l2_normalize(vec).astype(np.float32)

    # ── Приватные методы ──

    def _global_histogram(self, mask: np.ndarray) -> np.ndarray:
        """Нормированная гистограмма классов [NUM_CLASSES]."""
        hist = np.bincount(mask.ravel(), minlength=self.config.NUM_CLASSES).astype(
            np.float64
        )
        total = hist.sum()
        if total > 0:
            hist /= total
        return hist

    def _spatial_histogram(self, mask: np.ndarray) -> np.ndarray:
        """
        Пространственная гистограмма: маска разбивается на сетку N×N,
        для каждой ячейки вычисляется гистограмма классов.

        Результат — вектор длины N² × NUM_CLASSES.
        """
        n = self.config.SPATIAL_GRID
        nc = self.config.NUM_CLASSES
        h, w = mask.shape
        parts: list[np.ndarray] = []

        for i in range(n):
            for j in range(n):
                r0, r1 = i * h // n, (i + 1) * h // n
                c0, c1 = j * w // n, (j + 1) * w // n
                cell = mask[r0:r1, c0:c1]
                cell_hist = np.bincount(cell.ravel(), minlength=nc).astype(np.float64)
                total = cell_hist.sum()
                if total > 0:
                    cell_hist /= total
                parts.append(cell_hist)

        return np.concatenate(parts)

    def _combined(self, mask: np.ndarray) -> np.ndarray:
        """
        Конкатенация: глобальная гистограмма + пространственная + доп. признаки.

        Дополнительные признаки:
        - road_ratio: доля пикселей класса road (id=0).
        - veg_ratio: доля пикселей класса vegetation (id=8).
        - road_aspect: соотношение ширины к высоте bounding box дорожных пикселей.
        - entropy: энтропия распределения классов.
        """
        glob = self._global_histogram(mask)
        spatial = self._spatial_histogram(mask)

        road_ratio = glob[0]
        veg_ratio = glob[8]
        road_aspect = self._road_aspect_ratio(mask)
        entropy = self._class_entropy(glob)

        extra = np.array([road_ratio, veg_ratio, road_aspect, entropy], dtype=np.float64)
        return np.concatenate([glob, spatial, extra])

    @staticmethod
    def _road_aspect_ratio(mask: np.ndarray) -> float:
        """Соотношение ширины к высоте bounding box дорожных пикселей."""
        road_pixels = np.argwhere(mask == 0)  # class 0 = road
        if road_pixels.shape[0] < 2:
            return 0.0
        rmin, cmin = road_pixels.min(axis=0)
        rmax, cmax = road_pixels.max(axis=0)
        height = rmax - rmin + 1
        width = cmax - cmin + 1
        if height == 0:
            return 0.0
        return float(width / height)

    @staticmethod
    def _class_entropy(hist: np.ndarray) -> float:
        """Энтропия Шеннона нормированного распределения классов."""
        h = hist[hist > 0]
        return float(-np.sum(h * np.log2(h)))

    @staticmethod
    def _l2_normalize(vec: np.ndarray) -> np.ndarray:
        """L2-нормализация вектора."""
        norm = np.linalg.norm(vec)
        if norm < 1e-12:
            return vec
        return vec / norm
