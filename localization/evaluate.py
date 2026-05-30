"""
Скрипт оценки точности системы визуальной локализации.

Генерирует множество тестовых запросов из синтетической карты,
локализует каждый и вычисляет агрегированные метрики.

Запуск:
    python evaluate.py                # с SegFormer
    python evaluate.py --no-model     # псевдо-сегментация
    python evaluate.py --no-model --n-queries 100
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import Config
from demo import generate_synthetic_city, pseudo_segment_by_color
from features.extractor import FeatureExtractor
from map.builder import MapBuilder
from map.matcher import MapMatcher
from localization.localizer import Localizer
from utils.metrics import compute_metrics, haversine_distance, plot_error_distribution

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Оценка точности визуальной локализации"
    )
    parser.add_argument("--no-model", action="store_true",
                        help="Псевдо-сегментация по цвету")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--map-size", type=int, default=2048)
    parser.add_argument("--n-queries", type=int, default=50,
                        help="Количество тестовых запросов")
    parser.add_argument("--feature-type", type=str, default=None,
                        choices=["histogram", "spatial_histogram", "combined"],
                        help="Тип дескриптора (по умолчанию из config)")
    args = parser.parse_args()

    config = Config()
    if args.feature_type:
        config.FEATURE_TYPE = args.feature_type

    np.random.seed(args.seed)
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    # ── 1. Генерация карты и построение базы ──
    logger.info("Генерация синтетической карты...")
    rgb_map, gt_mask = generate_synthetic_city(size=args.map_size, seed=args.seed)

    if args.no_model:
        segment_fn = lambda img: pseudo_segment_by_color(img, config)
    else:
        from segmentation.model import SegmentationModel
        model = SegmentationModel(config)
        segment_fn = model.predict

    segmented_map = segment_fn(rgb_map)

    builder = MapBuilder(config=config, segment_fn=segment_fn)
    geo_transform = {
        "origin_lat": 55.7558,
        "origin_lon": 37.6173,
        "scale": config.MAP_SCALE,
    }
    builder.build_from_map_tile(segmented_map, geo_transform)

    matcher = MapMatcher(
        features=builder.features,
        metadata=builder.metadata,
        config=config,
    )
    localizer = Localizer(matcher=matcher, config=config, segment_fn=segment_fn)

    n_entries = len(builder.metadata)
    logger.info("База: %d тайлов, размерность=%d", n_entries, config.feature_dim)

    # ── 2. Генерация тестовых запросов ──
    rng = np.random.RandomState(args.seed + 100)
    ts = config.TILE_SIZE
    h, w = rgb_map.shape[:2]

    predictions: list[dict[str, float]] = []
    ground_truth: list[dict[str, float]] = []

    logger.info("Запуск %d тестовых запросов...", args.n_queries)

    for i in tqdm(range(args.n_queries), desc="Локализация"):
        # Случайный тайл (может не совпадать с тайлами базы)
        qx = rng.randint(0, w - ts)
        qy = rng.randint(0, h - ts)

        query_rgb = rgb_map[qy : qy + ts, qx : qx + ts].copy()

        # GT-координаты центра тайла
        cx_px = qx + ts / 2.0
        cy_px = qy + ts / 2.0
        scale = config.MAP_SCALE
        gt_lat = geo_transform["origin_lat"] - cy_px * scale / 111_320.0
        gt_lon = geo_transform["origin_lon"] + cx_px * scale / (
            111_320.0 * np.cos(np.radians(geo_transform["origin_lat"]))
        )

        result = localizer.localize(query_rgb)

        predictions.append({"lat": result["lat"], "lon": result["lon"]})
        ground_truth.append({"lat": gt_lat, "lon": gt_lon})

    # ── 3. Вычисление метрик ──
    logger.info("Вычисление метрик...")
    metrics = compute_metrics(predictions, ground_truth)

    logger.info("=" * 60)
    logger.info("РЕЗУЛЬТАТЫ ОЦЕНКИ")
    logger.info("=" * 60)
    logger.info("Тип дескриптора: %s (dim=%d)", config.FEATURE_TYPE, config.feature_dim)
    logger.info("Тайлов в базе:   %d", n_entries)
    logger.info("Запросов:        %d", args.n_queries)
    logger.info("-" * 40)
    logger.info("Mean error:      %.2f м", metrics["mean_error_m"])
    logger.info("Median error:    %.2f м", metrics["median_error_m"])
    logger.info("RMSE:            %.2f м", metrics["rmse_m"])
    logger.info("Recall@1m:       %.1f%%", metrics["recall@1m"] * 100)
    logger.info("Recall@5m:       %.1f%%", metrics["recall@5m"] * 100)
    logger.info("Recall@25m:      %.1f%%", metrics["recall@25m"] * 100)
    logger.info("Recall@100m:     %.1f%%", metrics["recall@100m"] * 100)
    logger.info("=" * 60)

    # ── 4. Визуализация ──
    plot_error_distribution(
        metrics["errors_m"],
        str(results_dir / "error_cdf.png"),
    )

    # Сравнение типов дескрипторов (если запущено с дефолтами)
    if args.feature_type is None:
        logger.info("Сравнение типов дескрипторов...")
        comparison: dict[str, dict] = {}

        for ft in ["histogram", "spatial_histogram", "combined"]:
            cfg = Config()
            cfg.FEATURE_TYPE = ft
            ext = FeatureExtractor(cfg)

            # Перестраиваем дескрипторы для базы
            feat_list = []
            for meta in builder.metadata:
                tx = meta.get("tile_x", 0)
                ty = meta.get("tile_y", 0)
                tile_mask = segmented_map[ty : ty + ts, tx : tx + ts]
                feat_list.append(ext.extract(tile_mask))

            feats = np.vstack(feat_list).astype(np.float32)
            m = MapMatcher(features=feats, metadata=builder.metadata, config=cfg)
            loc = Localizer(matcher=m, config=cfg, segment_fn=segment_fn)

            preds = []
            gts = []
            rng2 = np.random.RandomState(args.seed + 100)

            for _ in range(min(args.n_queries, 30)):
                qx = rng2.randint(0, w - ts)
                qy = rng2.randint(0, h - ts)
                query = rgb_map[qy : qy + ts, qx : qx + ts].copy()

                cx_px = qx + ts / 2.0
                cy_px = qy + ts / 2.0
                gt_lat = geo_transform["origin_lat"] - cy_px * scale / 111_320.0
                gt_lon = geo_transform["origin_lon"] + cx_px * scale / (
                    111_320.0 * np.cos(np.radians(geo_transform["origin_lat"]))
                )

                r = loc.localize(query)
                preds.append({"lat": r["lat"], "lon": r["lon"]})
                gts.append({"lat": gt_lat, "lon": gt_lon})

            m_res = compute_metrics(preds, gts)
            comparison[ft] = {
                "mean_error_m": m_res["mean_error_m"],
                "median_error_m": m_res["median_error_m"],
                "recall@5m": m_res["recall@5m"],
                "recall@25m": m_res["recall@25m"],
            }
            logger.info(
                "  %s: mean=%.2f м, R@25=%.1f%%",
                ft, m_res["mean_error_m"], m_res["recall@25m"] * 100,
            )

        # Сохраняем сравнение
        with open(results_dir / "comparison.json", "w", encoding="utf-8") as f:
            json.dump(comparison, f, indent=2, ensure_ascii=False)

    # Сохраняем основные метрики
    metrics_save = {k: v for k, v in metrics.items() if k != "errors_m"}
    metrics_save["n_queries"] = args.n_queries
    metrics_save["feature_type"] = config.FEATURE_TYPE
    metrics_save["feature_dim"] = config.feature_dim

    with open(results_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_save, f, indent=2, ensure_ascii=False)

    logger.info("Результаты сохранены в %s", results_dir.resolve())


if __name__ == "__main__":
    main()
