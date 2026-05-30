"""
Демонстрационный скрипт системы визуальной локализации БПЛА.

Генерирует синтетическую городскую карту, строит семантическую базу,
выполняет локализацию тестового тайла и визуализирует результат.

Запуск:
    python demo.py                # с SegFormer (нужен GPU / долгая загрузка)
    python demo.py --no-model     # без нейросети, псевдо-сегментация по цвету
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np

# Добавляем корень проекта в sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import Config
from features.extractor import FeatureExtractor
from map.builder import MapBuilder
from map.matcher import MapMatcher
from localization.localizer import Localizer
from segmentation.visualizer import SegmentationVisualizer
from utils.metrics import haversine_distance

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════
# Генерация синтетической карты
# ═══════════════════════════════════════════════

def generate_synthetic_city(
    size: int = 2048, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """
    Генерирует синтетическое аэрофото и соответствующую маску классов.

    Создаёт город с сеткой дорог, зданиями случайных размеров,
    парками (vegetation) и тротуарами.

    Args:
        size: размер карты (size × size).
        seed: зерно RNG для воспроизводимости.

    Returns:
        (rgb_image, semantic_mask): оба (size, size, 3) и (size, size).
    """
    rng = np.random.RandomState(seed)
    config = Config()

    # Маска классов: по умолчанию — terrain (id=9)
    mask = np.full((size, size), 9, dtype=np.uint8)

    # ── Сетка дорог ──
    road_width = 40
    block_size = 200

    for x in range(0, size, block_size):
        mask[:, max(0, x - road_width // 2) : x + road_width // 2] = 0  # road
    for y in range(0, size, block_size):
        mask[max(0, y - road_width // 2) : y + road_width // 2, :] = 0  # road

    # ── Тротуары вдоль дорог ──
    sidewalk_w = 8
    for x in range(0, size, block_size):
        left = max(0, x - road_width // 2 - sidewalk_w)
        mask[:, left : max(0, x - road_width // 2)] = 1  # sidewalk
        right = x + road_width // 2
        mask[:, right : min(size, right + sidewalk_w)] = 1

    for y in range(0, size, block_size):
        top = max(0, y - road_width // 2 - sidewalk_w)
        mask[top : max(0, y - road_width // 2), :] = 1
        bottom = y + road_width // 2
        mask[bottom : min(size, bottom + sidewalk_w), :] = 1

    # ── Здания внутри блоков ──
    for bx in range(road_width, size - road_width, block_size):
        for by in range(road_width, size - road_width, block_size):
            # Генерируем 1–3 здания в блоке
            n_buildings = rng.randint(1, 4)
            for _ in range(n_buildings):
                bw = rng.randint(30, min(90, block_size - road_width))
                bh = rng.randint(30, min(90, block_size - road_width))
                ox = rng.randint(sidewalk_w + 5, max(sidewalk_w + 6, block_size - road_width - bw))
                oy = rng.randint(sidewalk_w + 5, max(sidewalk_w + 6, block_size - road_width - bh))
                x0 = bx + ox
                y0 = by + oy
                x1 = min(size, x0 + bw)
                y1 = min(size, y0 + bh)
                mask[y0:y1, x0:x1] = 2  # building

    # ── Парки (vegetation) — заменяем часть terrain ──
    n_parks = rng.randint(5, 12)
    for _ in range(n_parks):
        px = rng.randint(100, size - 200)
        py = rng.randint(100, size - 200)
        pw = rng.randint(60, 180)
        ph = rng.randint(60, 180)
        # Только там, где сейчас terrain
        region = mask[py : py + ph, px : px + pw]
        region[region == 9] = 8  # vegetation

    # ── Случайные машины на дорогах ──
    n_cars = rng.randint(20, 50)
    for _ in range(n_cars):
        cx = rng.randint(0, size)
        cy = rng.randint(0, size)
        if mask[cy, cx] == 0:  # только на дороге
            cw, ch = rng.randint(8, 16), rng.randint(4, 8)
            mask[cy : min(size, cy + ch), cx : min(size, cx + cw)] = 13  # car

    # ── RGB из маски по палитре ──
    palette = np.array(config.CLASS_COLORS, dtype=np.uint8)
    rgb = palette[mask]

    # Добавляем шум для реалистичности
    noise = rng.normal(0, 8, rgb.shape).astype(np.int16)
    rgb = np.clip(rgb.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return rgb, mask


def pseudo_segment_by_color(
    image: np.ndarray, config: Optional[Config] = None
) -> np.ndarray:
    """
    Псевдо-сегментация по ближайшему цвету палитры Cityscapes.

    Для demo-режима без модели: каждому пикселю назначается класс,
    чей цвет в палитре ближе всего (по L2 в RGB).

    Args:
        image: RGB-изображение (H, W, 3).
        config: конфигурация с палитрой.

    Returns:
        Маска (H, W), значения 0–18.
    """
    if config is None:
        config = Config()

    palette = np.array(config.CLASS_COLORS, dtype=np.float32)  # (19, 3)
    flat = image.reshape(-1, 3).astype(np.float32)  # (H*W, 3)

    # Вычисляем L2-расстояние до каждого цвета палитры
    # (H*W, 1, 3) - (1, 19, 3) → (H*W, 19, 3) → sum → (H*W, 19)
    dists = np.sum((flat[:, None, :] - palette[None, :, :]) ** 2, axis=2)
    labels = dists.argmin(axis=1).astype(np.uint8)

    return labels.reshape(image.shape[:2])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Демо визуальной локализации БПЛА"
    )
    parser.add_argument(
        "--no-model",
        action="store_true",
        help="Использовать псевдо-сегментацию по цвету (без загрузки SegFormer)",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Зерно генератора (default: 42)"
    )
    parser.add_argument(
        "--map-size", type=int, default=2048, help="Размер синтетической карты"
    )
    args = parser.parse_args()

    config = Config()
    np.random.seed(args.seed)

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    # ── 1. Генерация синтетической карты ──
    logger.info("Генерация синтетической карты %dx%d...", args.map_size, args.map_size)
    rgb_map, gt_mask = generate_synthetic_city(size=args.map_size, seed=args.seed)

    cv2.imwrite(
        str(results_dir / "synthetic_map.png"),
        cv2.cvtColor(rgb_map, cv2.COLOR_RGB2BGR),
    )
    logger.info("Синтетическая карта сохранена")

    # ── 2. Выбор функции сегментации ──
    if args.no_model:
        logger.info("Режим --no-model: псевдо-сегментация по цвету")
        segment_fn = lambda img: pseudo_segment_by_color(img, config)
    else:
        from segmentation.model import SegmentationModel
        model = SegmentationModel(config)
        segment_fn = model.predict

    # ── 3. Построение карты-базы из синтетических тайлов ──
    logger.info("Построение семантической карты-базы...")
    builder = MapBuilder(config=config, segment_fn=segment_fn)

    geo_transform = {
        "origin_lat": 55.7558,   # Москва
        "origin_lon": 37.6173,
        "scale": config.MAP_SCALE,
    }

    # Сегментируем всю карту
    segmented_map = segment_fn(rgb_map)

    # Визуализация карты
    visualizer = SegmentationVisualizer(config)
    visualizer.save_visualization(
        rgb_map, segmented_map, str(results_dir / "map_segmentation.png")
    )

    # Строим индекс из тайлов
    builder.build_from_map_tile(segmented_map, geo_transform)
    builder.save(str(config.MAP_INDEX_DIR))

    n_entries = len(builder.metadata)
    logger.info("В базе %d тайлов", n_entries)

    # ── 4. Выбор тестового тайла (запрос) ──
    rng = np.random.RandomState(args.seed + 1)
    query_idx = rng.randint(0, n_entries)
    query_meta = builder.metadata[query_idx]

    tile_x = query_meta.get("tile_x", 256)
    tile_y = query_meta.get("tile_y", 256)
    ts = config.TILE_SIZE

    query_rgb = rgb_map[tile_y : tile_y + ts, tile_x : tile_x + ts].copy()
    gt_lat = query_meta["lat"]
    gt_lon = query_meta["lon"]

    logger.info(
        "Запрос: тайл (%d, %d), GT=(%.6f, %.6f)",
        tile_x, tile_y, gt_lat, gt_lon,
    )

    # ── 5. Локализация ──
    matcher = MapMatcher(
        features=builder.features,
        metadata=builder.metadata,
        config=config,
    )
    localizer = Localizer(matcher=matcher, config=config, segment_fn=segment_fn)

    result = localizer.localize(query_rgb)

    pred_lat = result["lat"]
    pred_lon = result["lon"]
    error_m = haversine_distance(pred_lat, pred_lon, gt_lat, gt_lon)

    logger.info("=" * 60)
    logger.info("РЕЗУЛЬТАТ ЛОКАЛИЗАЦИИ")
    logger.info("=" * 60)
    logger.info("Предсказание: (%.6f, %.6f)", pred_lat, pred_lon)
    logger.info("Истина:       (%.6f, %.6f)", gt_lat, gt_lon)
    logger.info("Ошибка:       %.2f м", error_m)
    logger.info("Confidence:   %.4f", result["confidence"])
    logger.info("Время:        %.1f мс", result["processing_time_ms"])
    logger.info("=" * 60)

    # ── 6. Визуализация результатов ──
    visualizer.save_visualization(
        query_rgb,
        result["segmentation_mask"],
        str(results_dir / "query_segmentation.png"),
    )

    # Карта с отмеченными позициями
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    ax.imshow(visualizer.colorize(segmented_map))
    ax.set_title("Семантическая карта с результатом локализации")

    # GT-позиция (зелёный)
    ax.plot(tile_x + ts // 2, tile_y + ts // 2, "o",
            color="lime", markersize=15, markeredgecolor="black",
            markeredgewidth=2, label=f"GT ({gt_lat:.4f}, {gt_lon:.4f})")

    # Предсказанная позиция (красный) — находим тайл по lat/lon лучшего кандидата
    if result["top_k"]:
        best = result["top_k"][0]
        px = best.get("tile_x", tile_x)
        py = best.get("tile_y", tile_y)
        ax.plot(px + ts // 2, py + ts // 2, "x",
                color="red", markersize=15, markeredgewidth=3,
                label=f"Pred ({pred_lat:.4f}, {pred_lon:.4f})")

        # Показать TOP_K кандидатов
        for i, cand in enumerate(result["top_k"][1:], start=2):
            cx = cand.get("tile_x", 0)
            cy = cand.get("tile_y", 0)
            ax.plot(cx + ts // 2, cy + ts // 2, "+",
                    color="yellow", markersize=10, markeredgewidth=2,
                    alpha=0.6)

    # Рамка запросного тайла
    rect = plt.Rectangle(
        (tile_x, tile_y), ts, ts,
        linewidth=2, edgecolor="lime", facecolor="none", linestyle="--",
    )
    ax.add_patch(rect)

    ax.legend(fontsize=11, loc="upper right")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(str(results_dir / "localization_result.png"), dpi=150)
    plt.close(fig)

    # Сохраняем текстовый отчёт
    report = (
        f"Демонстрация визуальной локализации БПЛА\n"
        f"{'=' * 50}\n"
        f"Режим: {'псевдо-сегментация' if args.no_model else 'SegFormer'}\n"
        f"Размер карты: {args.map_size}x{args.map_size}\n"
        f"Тайлов в базе: {n_entries}\n"
        f"Тип дескриптора: {config.FEATURE_TYPE}\n"
        f"Размерность: {config.feature_dim}\n"
        f"{'=' * 50}\n"
        f"Запрос: тайл ({tile_x}, {tile_y})\n"
        f"GT:   ({gt_lat:.6f}, {gt_lon:.6f})\n"
        f"Pred: ({pred_lat:.6f}, {pred_lon:.6f})\n"
        f"Ошибка: {error_m:.2f} м\n"
        f"Confidence: {result['confidence']:.4f}\n"
        f"Время: {result['processing_time_ms']:.1f} мс\n"
        f"\nTOP-{config.TOP_K} кандидатов:\n"
    )
    for i, cand in enumerate(result["top_k"], start=1):
        report += (
            f"  {i}. ({cand['lat']:.6f}, {cand['lon']:.6f}) "
            f"score={cand['score']:.4f}\n"
        )

    report_path = results_dir / "report.txt"
    report_path.write_text(report, encoding="utf-8")
    logger.info("Отчёт сохранён: %s", report_path)
    logger.info("Все результаты в папке: %s", results_dir.resolve())


if __name__ == "__main__":
    main()
