"""
Визуализация результатов семантической сегментации.

Раскрашивает маску классов палитрой Cityscapes, поддерживает overlay
с исходным изображением и легенду классов.
"""

import logging
from typing import Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np

from config import Config

logger = logging.getLogger(__name__)


class SegmentationVisualizer:
    """
    Визуализатор масок семантической сегментации.

    Attributes:
        config: конфигурация с палитрой и именами классов.
        palette: LUT-массив (NUM_CLASSES, 3) для быстрого раскрашивания.
    """

    def __init__(self, config: Optional[Config] = None) -> None:
        self.config = config or Config()
        self.palette = np.array(self.config.CLASS_COLORS, dtype=np.uint8)

    def colorize(self, mask: np.ndarray) -> np.ndarray:
        """
        Раскрашивает маску классов в RGB.

        Args:
            mask: массив (H, W), значения 0–18.

        Returns:
            Цветное изображение (H, W, 3), dtype uint8, RGB.
        """
        return self.palette[mask]

    def overlay(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        alpha: float = 0.5,
    ) -> np.ndarray:
        """
        Наложение раскрашенной маски на исходное изображение.

        Args:
            image: RGB-изображение (H, W, 3).
            mask: маска классов (H, W).
            alpha: прозрачность наложения (0 = только image, 1 = только маска).

        Returns:
            Смешанное изображение (H, W, 3), dtype uint8.
        """
        colored = self.colorize(mask)
        blended = cv2.addWeighted(image, 1.0 - alpha, colored, alpha, 0)
        return blended.astype(np.uint8)

    def create_legend(self, present_classes: Optional[set[int]] = None) -> np.ndarray:
        """
        Создаёт изображение-легенду с названиями и цветами классов.

        Args:
            present_classes: если указано — показывать только эти классы.

        Returns:
            RGB-изображение легенды.
        """
        classes = (
            sorted(present_classes)
            if present_classes
            else list(range(self.config.NUM_CLASSES))
        )

        fig, ax = plt.subplots(figsize=(3, len(classes) * 0.35))
        for i, cls_id in enumerate(classes):
            color = np.array(self.config.CLASS_COLORS[cls_id]) / 255.0
            ax.barh(i, 1, color=color, edgecolor="black", linewidth=0.5)
            ax.text(0.5, i, self.config.CLASS_NAMES[cls_id],
                    ha="center", va="center", fontsize=8, color="white",
                    fontweight="bold")

        ax.set_xlim(0, 1)
        ax.set_ylim(-0.5, len(classes) - 0.5)
        ax.axis("off")
        fig.tight_layout()

        fig.canvas.draw()
        buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
        w, h = fig.canvas.get_width_height()
        legend = buf.reshape(h, w, 4)[:, :, :3].copy()
        plt.close(fig)
        return legend

    def save_visualization(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        save_path: str,
        show_legend: bool = True,
    ) -> None:
        """
        Сохраняет комбинированную визуализацию: оригинал | маска | overlay.

        Args:
            image: RGB-изображение (H, W, 3).
            mask: маска классов (H, W).
            save_path: путь для сохранения PNG.
            show_legend: добавлять ли легенду классов.
        """
        colored = self.colorize(mask)
        blended = self.overlay(image, mask)

        ncols = 4 if show_legend else 3
        fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 5))

        axes[0].imshow(image)
        axes[0].set_title("Исходное")
        axes[0].axis("off")

        axes[1].imshow(colored)
        axes[1].set_title("Сегментация")
        axes[1].axis("off")

        axes[2].imshow(blended)
        axes[2].set_title("Наложение")
        axes[2].axis("off")

        if show_legend:
            present = set(np.unique(mask).tolist())
            legend = self.create_legend(present)
            axes[3].imshow(legend)
            axes[3].set_title("Легенда")
            axes[3].axis("off")

        fig.tight_layout()
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Визуализация сохранена: %s", save_path)
