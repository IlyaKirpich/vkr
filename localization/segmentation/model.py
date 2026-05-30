"""
Модуль сегментации изображений на основе SegFormer.

Обёртка над HuggingFace-моделью nvidia/segformer-b2-finetuned-cityscapes-1024-1024,
выполняющая семантическую сегментацию аэрофотоснимков.

Порядок попытки загрузки модели:
1. Модель из config (b2, 1024×1024)
2. Fallback на более лёгкую b0 (512×512) при сетевой ошибке
3. RuntimeError если обе недоступны

Для HuggingFace-аутентификации задайте переменную окружения HF_TOKEN
или выполните `huggingface-cli login` перед запуском.
"""

import logging
import os
from typing import Optional

import numpy as np
import torch
from PIL import Image

from config import Config

logger = logging.getLogger(__name__)

# Резервная модель, если основная недоступна
_FALLBACK_MODEL = "nvidia/segformer-b0-finetuned-cityscapes-512-512"


class SegmentationModel:
    """
    Семантическая сегментация через SegFormer.

    Attributes:
        config: конфигурация системы.
        device: устройство вычислений (cpu / cuda).
        model: загруженная модель SegFormer.
        processor: препроцессор изображений HuggingFace.
    """

    def __init__(self, config: Optional[Config] = None) -> None:
        """
        Загружает модель и процессор SegFormer.

        Автоматически использует переменную окружения HF_TOKEN для аутентификации.
        При недоступности основной модели пробует fallback-модель.

        Args:
            config: конфигурация (если None — используются дефолты).

        Raises:
            RuntimeError: если не удалось загрузить ни одну модель.
        """
        self.config = config or Config()

        # torch.cuda.is_available() может падать с NumPy 2.x — обрабатываем
        try:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        except Exception:
            self.device = torch.device("cpu")
        logger.info("Используется устройство: %s", self.device)

        # HuggingFace токен из переменной окружения
        self._hf_token: Optional[str] = os.environ.get("HF_TOKEN")
        if self._hf_token:
            logger.info("HF_TOKEN найден, используется аутентификация")

        self._load_model()

    def _load_model(self) -> None:
        """Пробует загрузить основную модель, затем fallback."""
        from transformers import (
            SegformerForSemanticSegmentation,
            SegformerImageProcessor,
        )

        candidates = [self.config.SEGFORMER_MODEL]
        if self.config.SEGFORMER_MODEL != _FALLBACK_MODEL:
            candidates.append(_FALLBACK_MODEL)

        last_exc: Optional[Exception] = None
        for model_id in candidates:
            try:
                logger.info(
                    "Загрузка модели %s (при первом запуске скачиваются веса)...",
                    model_id,
                )
                kwargs: dict = {}
                if self._hf_token:
                    kwargs["token"] = self._hf_token

                self.processor = SegformerImageProcessor.from_pretrained(
                    model_id, **kwargs
                )
                self.model = SegformerForSemanticSegmentation.from_pretrained(
                    model_id, **kwargs
                ).to(self.device)
                self.model.eval()
                logger.info("Модель %s успешно загружена.", model_id)
                self._loaded_model_id = model_id
                return
            except Exception as exc:
                logger.warning("Не удалось загрузить %s: %s", model_id, exc)
                last_exc = exc

        raise RuntimeError(
            f"Не удалось загрузить ни одну модель SegFormer.\n"
            f"Последняя ошибка: {last_exc}\n\n"
            f"Возможные решения:\n"
            f"  1. Установите токен: $env:HF_TOKEN='ваш_токен'  (PowerShell)\n"
            f"     или: set HF_TOKEN=ваш_токен  (CMD)\n"
            f"  2. Выполните: huggingface-cli login\n"
            f"  3. Используйте: python demo.py --no-model"
        ) from last_exc

    @torch.no_grad()
    def predict(self, image: np.ndarray) -> np.ndarray:
        """
        Сегментация одного изображения.

        Args:
            image: массив (H, W, 3) в формате RGB, dtype uint8.

        Returns:
            Маска (H, W) с индексами классов 0–18.

        Raises:
            ValueError: если размерность image некорректна.
        """
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(
                f"Ожидается (H, W, 3), получено {image.shape}"
            )

        h, w = image.shape[:2]
        pil_image = Image.fromarray(image)
        inputs = self.processor(images=pil_image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        outputs = self.model(**inputs)
        logits = outputs.logits  # (1, num_classes, h', w')

        # Интерполяция до исходного размера
        logits_upsampled = torch.nn.functional.interpolate(
            logits, size=(h, w), mode="bilinear", align_corners=False
        )
        mask = logits_upsampled.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
        return mask

    @torch.no_grad()
    def predict_batch(self, images: list[np.ndarray]) -> list[np.ndarray]:
        """
        Батчевая сегментация списка изображений.

        Args:
            images: список RGB-массивов (H, W, 3).

        Returns:
            Список масок (H, W).
        """
        if not images:
            return []

        masks: list[np.ndarray] = []
        pil_images = [Image.fromarray(img) for img in images]
        inputs = self.processor(images=pil_images, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        outputs = self.model(**inputs)
        logits = outputs.logits  # (B, C, h', w')

        for i, img in enumerate(images):
            h, w = img.shape[:2]
            single_logits = logits[i : i + 1]
            upsampled = torch.nn.functional.interpolate(
                single_logits, size=(h, w), mode="bilinear", align_corners=False
            )
            mask = upsampled.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
            masks.append(mask)

        return masks
