"""
Основной модуль локализации БПЛА.

Localizer объединяет все компоненты pipeline:
RGB-снимок → сегментация → дескриптор → поиск в карте → уточнение.
"""

import logging
import time
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np

from config import Config
from features.extractor import FeatureExtractor
from map.matcher import MapMatcher

logger = logging.getLogger(__name__)


class Localizer:
    """
    Полный pipeline визуальной локализации.

    Attributes:
        config: конфигурация.
        segment_fn: функция сегментации (image → mask).
        extractor: экстрактор дескрипторов.
        matcher: объект поиска по карте-базе.
    """

    def __init__(
        self,
        matcher: MapMatcher,
        config: Optional[Config] = None,
        segment_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> None:
        """
        Args:
            matcher: инициализированный MapMatcher с загруженной базой.
            config: конфигурация.
            segment_fn: функция сегментации; если None — создаётся SegmentationModel.
        """
        self.config = config or Config()
        self.matcher = matcher
        self.extractor = FeatureExtractor(self.config)

        if segment_fn is not None:
            self.segment_fn = segment_fn
        else:
            from segmentation.model import SegmentationModel
            model = SegmentationModel(self.config)
            self.segment_fn = model.predict

    def localize(self, image: np.ndarray) -> dict[str, Any]:
        """
        Полный pipeline локализации по RGB-изображению.

        Args:
            image: RGB-изображение (H, W, 3), dtype uint8.

        Returns:
            Словарь:
            {
                'lat': float,
                'lon': float,
                'confidence': float,          # score лучшего кандидата
                'top_k': list[dict],           # TOP_K кандидатов
                'segmentation_mask': np.ndarray,  # маска (H, W)
                'processing_time_ms': float,
            }
        """
        t0 = time.perf_counter()

        # 1. Сегментация
        mask = self.segment_fn(image)

        # 2. Извлечение дескриптора
        feature = self.extractor.extract(mask)

        # 3. Поиск кандидатов
        candidates = self.matcher.match(feature)

        # 4. Уточнение лучшего кандидата (если есть информация о тайле)
        best = candidates[0] if candidates else {"lat": 0.0, "lon": 0.0, "score": 0.0}

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        result: dict[str, Any] = {
            "lat": best.get("lat", 0.0),
            "lon": best.get("lon", 0.0),
            "confidence": best.get("score", 0.0),
            "top_k": candidates,
            "segmentation_mask": mask,
            "processing_time_ms": elapsed_ms,
        }

        logger.info(
            "Локализация: (%.6f, %.6f), confidence=%.4f, время=%.1f мс",
            result["lat"], result["lon"], result["confidence"], elapsed_ms,
        )
        return result

    def localize_from_path(self, image_path: str | Path) -> dict[str, Any]:
        """
        Локализация по пути к файлу изображения.

        Args:
            image_path: путь к RGB-изображению.

        Returns:
            Результат локализации (см. localize).

        Raises:
            FileNotFoundError: если файл не найден.
        """
        image_path = Path(image_path)
        if not image_path.is_file():
            raise FileNotFoundError(f"Изображение не найдено: {image_path}")

        image = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)
        return self.localize(image)

    def localize_with_refinement(
        self,
        image: np.ndarray,
        map_masks: Optional[dict[int, np.ndarray]] = None,
    ) -> dict[str, Any]:
        """
        Локализация с уточнением по phase correlation.

        Args:
            image: RGB-изображение (H, W, 3).
            map_masks: словарь {index: mask_tile} для тайлов карты.
                       Если None — уточнение пропускается.

        Returns:
            Результат локализации с дополнительными полями refinement_*.
        """
        result = self.localize(image)

        if map_masks and result["top_k"]:
            best = result["top_k"][0]
            idx = best.get("index")
            if idx is not None and idx in map_masks:
                refinement = self.matcher.refine(
                    result["segmentation_mask"],
                    map_masks[idx],
                )
                # Корректируем координаты по сдвигу
                scale = self.config.MAP_SCALE
                result["refinement_dx_m"] = refinement["dx"] * scale
                result["refinement_dy_m"] = refinement["dy"] * scale
                result["refinement_correlation"] = refinement["correlation"]

                # Уточнённые координаты
                dlat = refinement["dy"] * scale / 111_320.0
                dlon = refinement["dx"] * scale / (
                    111_320.0 * np.cos(np.radians(result["lat"]))
                )
                result["lat_refined"] = result["lat"] + dlat
                result["lon_refined"] = result["lon"] + dlon

                logger.info(
                    "Уточнение: dx=%.1f м, dy=%.1f м, corr=%.3f",
                    result["refinement_dx_m"],
                    result["refinement_dy_m"],
                    result["refinement_correlation"],
                )

        return result
