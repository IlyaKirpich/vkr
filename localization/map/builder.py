"""
Построение семантической карты-базы для визуальной локализации.

MapBuilder создаёт FAISS-индекс дескрипторов из набора изображений
с известными координатами или из большого семантического растра,
разбитого скользящим окном.
"""

import csv
import json
import logging
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np
from tqdm import tqdm

from config import Config
from features.extractor import FeatureExtractor

logger = logging.getLogger(__name__)


class MapBuilder:
    """
    Строит и хранит семантическую карту-базу (индекс дескрипторов).

    Attributes:
        config: конфигурация системы.
        extractor: экстрактор дескрипторов.
        features: матрица дескрипторов (N, D), float32.
        metadata: список метаданных для каждого дескриптора.
    """

    def __init__(
        self,
        config: Optional[Config] = None,
        segment_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> None:
        """
        Args:
            config: конфигурация.
            segment_fn: функция сегментации image -> mask.
                        Если None — используется SegmentationModel.
        """
        self.config = config or Config()
        self.extractor = FeatureExtractor(self.config)
        self.segment_fn = segment_fn
        self.features: Optional[np.ndarray] = None
        self.metadata: list[dict[str, Any]] = []

    def _get_segment_fn(self) -> Callable[[np.ndarray], np.ndarray]:
        """Лениво инициализирует функцию сегментации."""
        if self.segment_fn is not None:
            return self.segment_fn
        from segmentation.model import SegmentationModel

        model = SegmentationModel(self.config)
        self.segment_fn = model.predict
        return self.segment_fn

    def build_from_images(
        self,
        image_dir: str | Path,
        gt_coords_csv: str | Path,
    ) -> None:
        """
        Строит индекс из директории изображений с GPS-координатами.

        Args:
            image_dir: путь к директории с изображениями.
            gt_coords_csv: CSV-файл (filename, lat, lon[, yaw]).

        Raises:
            FileNotFoundError: если директория или CSV не найдены.
        """
        image_dir = Path(image_dir)
        gt_path = Path(gt_coords_csv)

        if not image_dir.is_dir():
            raise FileNotFoundError(f"Директория не найдена: {image_dir}")
        if not gt_path.is_file():
            raise FileNotFoundError(f"CSV не найден: {gt_path}")

        # Читаем CSV
        coords: dict[str, dict[str, float]] = {}
        with open(gt_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                coords[row["filename"]] = {
                    "lat": float(row["lat"]),
                    "lon": float(row["lon"]),
                    "yaw": float(row.get("yaw", 0.0)),
                }

        seg_fn = self._get_segment_fn()
        feat_list: list[np.ndarray] = []

        for fname, coord in tqdm(coords.items(), desc="Построение карты (images)"):
            img_path = image_dir / fname
            if not img_path.is_file():
                logger.warning("Изображение не найдено: %s, пропускаю", img_path)
                continue

            image = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
            mask = seg_fn(image)
            feat = self.extractor.extract(mask)
            feat_list.append(feat)
            self.metadata.append({
                "lat": coord["lat"],
                "lon": coord["lon"],
                "yaw": coord["yaw"],
                "image_path": str(img_path),
            })

        if feat_list:
            self.features = np.vstack(feat_list).astype(np.float32)
            logger.info("Индекс построен: %d записей, dim=%d",
                        self.features.shape[0], self.features.shape[1])

    def build_from_map_tile(
        self,
        semantic_map: np.ndarray,
        geo_transform: dict[str, float],
    ) -> None:
        """
        Строит индекс из большого семантического растра скользящим окном.

        Args:
            semantic_map: маска классов (H, W), значения 0–18.
            geo_transform: словарь {'origin_lat', 'origin_lon', 'scale'}
                           — географическая привязка верхнего-левого угла
                           и масштаб (метров на пиксель).

        Raises:
            ValueError: если semantic_map не 2D.
        """
        if semantic_map.ndim != 2:
            raise ValueError(f"Ожидается 2D-карта, получено ndim={semantic_map.ndim}")

        h, w = semantic_map.shape
        ts = self.config.TILE_SIZE
        stride = self.config.TILE_STRIDE
        scale = geo_transform.get("scale", self.config.MAP_SCALE)
        origin_lat = geo_transform.get("origin_lat", 0.0)
        origin_lon = geo_transform.get("origin_lon", 0.0)

        feat_list: list[np.ndarray] = []
        n_rows = max(1, (h - ts) // stride + 1)
        n_cols = max(1, (w - ts) // stride + 1)
        total = n_rows * n_cols

        logger.info(
            "Тайлинг карты %dx%d: tile=%d, stride=%d → %d тайлов",
            w, h, ts, stride, total,
        )

        for y in tqdm(range(0, h - ts + 1, stride), desc="Строки"):
            for x in range(0, w - ts + 1, stride):
                tile = semantic_map[y : y + ts, x : x + ts]
                feat = self.extractor.extract(tile)
                feat_list.append(feat)

                # Координаты центра тайла
                cx_px = x + ts / 2.0
                cy_px = y + ts / 2.0
                # Перевод пикселей в приращения координат (упрощённая модель)
                dlat = -cy_px * scale / 111_320.0  # на север — lat растёт
                dlon = cx_px * scale / (
                    111_320.0 * np.cos(np.radians(origin_lat))
                )

                self.metadata.append({
                    "lat": origin_lat + dlat,
                    "lon": origin_lon + dlon,
                    "yaw": 0.0,
                    "tile_x": int(x),
                    "tile_y": int(y),
                })

        if feat_list:
            self.features = np.vstack(feat_list).astype(np.float32)
            logger.info("Индекс из растра: %d тайлов", self.features.shape[0])

    def add_entry(
        self, feature: np.ndarray, meta: dict[str, Any]
    ) -> None:
        """
        Добавляет одну запись в индекс.

        Args:
            feature: дескриптор (D,), float32.
            meta: метаданные (lat, lon, ...).
        """
        feat = feature.reshape(1, -1).astype(np.float32)
        if self.features is None:
            self.features = feat
        else:
            self.features = np.vstack([self.features, feat])
        self.metadata.append(meta)

    def save(self, path: str | Path) -> None:
        """
        Сохраняет индекс на диск: .npy для дескрипторов, .json для метаданных.

        Args:
            path: директория для сохранения.
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        if self.features is not None:
            np.save(str(path / "features.npy"), self.features)

            # FAISS-индекс
            try:
                import faiss

                dim = self.features.shape[1]
                index = faiss.IndexFlatIP(dim)
                faiss.normalize_L2(self.features)
                index.add(self.features)
                faiss.write_index(index, str(path / "faiss.index"))
                logger.info("FAISS индекс сохранён")
            except ImportError:
                logger.warning("faiss не установлен, сохранены только .npy")

        with open(path / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, ensure_ascii=False, indent=2)

        logger.info("Карта сохранена в %s", path)

    def load(self, path: str | Path) -> None:
        """
        Загружает индекс с диска.

        Args:
            path: директория с сохранённым индексом.

        Raises:
            FileNotFoundError: если файлы отсутствуют.
        """
        path = Path(path)
        feat_path = path / "features.npy"
        meta_path = path / "metadata.json"

        if not feat_path.is_file():
            raise FileNotFoundError(f"Не найден: {feat_path}")
        if not meta_path.is_file():
            raise FileNotFoundError(f"Не найден: {meta_path}")

        self.features = np.load(str(feat_path)).astype(np.float32)
        with open(meta_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        logger.info("Загружено %d записей из %s", self.features.shape[0], path)
