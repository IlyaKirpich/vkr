"""
Конфигурация системы визуальной локализации БПЛА.

Все гиперпараметры и пути собраны в одном месте для удобства
настройки экспериментов.
"""

from dataclasses import dataclass, field
from typing import Literal
from pathlib import Path


@dataclass
class Config:
    """Главная конфигурация системы."""

    # ── Модель сегментации ──
    SEGFORMER_MODEL: str = "nvidia/segformer-b2-finetuned-cityscapes-1024-1024"
    NUM_CLASSES: int = 19

    # ── Параметры тайлинга карты ──
    TILE_SIZE: int = 512
    TILE_STRIDE: int = 256
    MAP_SCALE: float = 0.3  # метров на пиксель карты

    # ── Поиск соответствий ──
    TOP_K: int = 5
    INDEX_TYPE: Literal["faiss", "brute_force"] = "faiss"

    # ── Дескрипторы ──
    FEATURE_TYPE: Literal["histogram", "spatial_histogram", "combined"] = "combined"
    SPATIAL_GRID: int = 4  # N×N сетка для spatial_histogram

    # ── Пути по умолчанию ──
    MAP_INDEX_DIR: Path = Path("map_index")
    RESULTS_DIR: Path = Path("results")

    # ── Воспроизводимость ──
    SEED: int = 42

    # ── Имена классов Cityscapes ──
    CLASS_NAMES: list[str] = field(default_factory=lambda: [
        "road", "sidewalk", "building", "wall", "fence",
        "pole", "traffic light", "traffic sign", "vegetation",
        "terrain", "sky", "person", "rider", "car", "truck",
        "bus", "train", "motorcycle", "bicycle",
    ])

    # ── Цветовая палитра Cityscapes (RGB) ──
    CLASS_COLORS: list[tuple[int, int, int]] = field(default_factory=lambda: [
        (128, 64, 128),   # road
        (244, 35, 232),   # sidewalk
        (70, 70, 70),     # building
        (102, 102, 156),  # wall
        (190, 153, 153),  # fence
        (153, 153, 153),  # pole
        (250, 170, 30),   # traffic light
        (220, 220, 0),    # traffic sign
        (107, 142, 35),   # vegetation
        (152, 251, 152),  # terrain
        (70, 130, 180),   # sky
        (220, 20, 60),    # person
        (255, 0, 0),      # rider
        (0, 0, 142),      # car
        (0, 0, 70),       # truck
        (0, 60, 100),     # bus
        (0, 80, 100),     # train
        (0, 0, 230),      # motorcycle
        (119, 11, 32),    # bicycle
    ])

    @property
    def feature_dim(self) -> int:
        """Вычисляет размерность дескриптора в зависимости от FEATURE_TYPE."""
        if self.FEATURE_TYPE == "histogram":
            return self.NUM_CLASSES
        elif self.FEATURE_TYPE == "spatial_histogram":
            return self.SPATIAL_GRID ** 2 * self.NUM_CLASSES
        else:  # combined
            extra = 4  # road_ratio, veg_ratio, road_aspect, entropy
            return (
                self.NUM_CLASSES
                + self.SPATIAL_GRID ** 2 * self.NUM_CLASSES
                + extra
            )
