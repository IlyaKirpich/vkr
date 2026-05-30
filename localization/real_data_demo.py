"""
Демонстрация системы локализации на реальных аэроснимках.

Скрипт скачивает тайлы спутниковой/аэрофотосъёмки с публичных тайловых
серверов (ESRI World Imagery), строит семантическую карту-базу,
затем локализует произвольный запросный тайл.

═══════════════════════════════════════════════
ИСТОЧНИКИ ДАННЫХ (выбирается через --source):
═══════════════════════════════════════════════

1. esri      (default) — ESRI World Imagery, бесплатно без ключа,
             разрешение ~0.3–1.2 м/пкс на zoom 18–17.
             Условия: только для некоммерческого использования.

2. isprs     — ISPRS Potsdam/Vaihingen, эталонные датасеты с GT-масками.
             Требуется ручная загрузка (инструкции ниже).

3. local_dir — произвольная директория с изображениями + coords.csv.

═══════════════════════════════════════════════
БЫСТРЫЙ СТАРТ:
═══════════════════════════════════════════════

  # Скачать тайлы центра Москвы и локализовать (без нейросети):
  python real_data_demo.py --no-model --lat 55.7558 --lon 37.6173

  # С нейросетью:
  python real_data_demo.py --lat 55.7558 --lon 37.6173

  # Другой город (Санкт-Петербург):
  python real_data_demo.py --no-model --lat 59.9343 --lon 30.3351

  # Свои изображения:
  python real_data_demo.py --source local_dir --image-dir ./my_images --coords ./my_images/coords.csv --no-model
"""

import argparse
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Optional
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError

import cv2
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import Config
from demo import pseudo_segment_by_color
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


# ═══════════════════════════════════════════
# Тайловая математика
# ═══════════════════════════════════════════

def latlon_to_tile(lat: float, lon: float, zoom: int) -> tuple[int, int]:
    """Перевод координат в номер тайла (OSM/Google тайловая схема)."""
    lat_r = math.radians(lat)
    n = 2 ** zoom
    x = int((lon + 180.0) / 360.0 * n)
    y = int((1.0 - math.log(math.tan(lat_r) + 1.0 / math.cos(lat_r)) / math.pi) / 2.0 * n)
    return x, y


def tile_to_latlon(x: int, y: int, zoom: int) -> tuple[float, float]:
    """Перевод номера тайла в координаты верхнего-левого угла."""
    n = 2 ** zoom
    lon = x / n * 360.0 - 180.0
    lat_r = math.atan(math.sinh(math.pi * (1 - 2 * y / n)))
    lat = math.degrees(lat_r)
    return lat, lon


def tile_resolution_m_per_px(lat: float, zoom: int) -> float:
    """Разрешение тайла в метрах на пиксель (стандартные 256px тайлы)."""
    return 156_543.03 * math.cos(math.radians(lat)) / (2 ** zoom)


# ═══════════════════════════════════════════
# Загрузка тайлов
# ═══════════════════════════════════════════

TILE_SERVERS = {
    "esri": (
        "https://server.arcgisonline.com/ArcGIS/rest/services/"
        "World_Imagery/MapServer/tile/{z}/{y}/{x}"
    ),
    # Альтернатива если esri недоступен:
    "esri_alt": (
        "https://services.arcgisonline.com/ArcGIS/rest/services/"
        "World_Imagery/MapServer/tile/{z}/{y}/{x}"
    ),
}

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Referer": "https://www.esri.com/",
}


def download_tile(
    x: int, y: int, z: int,
    server: str = "esri",
    cache_dir: Optional[Path] = None,
    retry: int = 3,
) -> Optional[np.ndarray]:
    """
    Скачивает один растровый тайл и возвращает RGB-изображение 256×256.

    Args:
        x, y, z: координаты тайла.
        server: ключ из TILE_SERVERS.
        cache_dir: директория кеша (если None — не кешируем).
        retry: количество повторных попыток при ошибке.

    Returns:
        RGB-массив (256, 256, 3) или None при ошибке.
    """
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{server}_{z}_{x}_{y}.png"
        if cache_path.is_file():
            img = cv2.imread(str(cache_path))
            if img is not None:
                return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    url_template = TILE_SERVERS.get(server, TILE_SERVERS["esri"])
    url = url_template.format(x=x, y=y, z=z)

    for attempt in range(retry):
        try:
            req = Request(url, headers=_HEADERS)
            with urlopen(req, timeout=15) as resp:
                data = resp.read()

            arr = np.frombuffer(data, dtype=np.uint8)
            img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise ValueError("Не удалось декодировать изображение")

            rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

            if cache_dir is not None:
                cv2.imwrite(str(cache_path), img_bgr)

            return rgb

        except (URLError, HTTPError, OSError, ValueError) as e:
            logger.warning("Тайл (%d,%d,%d) попытка %d/%d: %s",
                           x, y, z, attempt + 1, retry, e)
            if attempt < retry - 1:
                time.sleep(1.5 * (attempt + 1))

    return None


def download_tile_grid(
    center_lat: float,
    center_lon: float,
    zoom: int = 17,
    grid_radius: int = 3,
    server: str = "esri",
    cache_dir: Optional[Path] = None,
) -> tuple[np.ndarray, dict]:
    """
    Скачивает сетку тайлов вокруг заданной точки и собирает в один растр.

    Args:
        center_lat, center_lon: центр области.
        zoom: уровень масштабирования (17 ≈ 1.2 м/пкс, 18 ≈ 0.6 м/пкс).
        grid_radius: радиус сетки в тайлах (итого (2r+1)² тайлов).
        server: тайловый сервер.
        cache_dir: папка кеша.

    Returns:
        (mosaic_rgb, geo_transform):
        - mosaic_rgb: объединённое RGB-изображение (H, W, 3).
        - geo_transform: {'origin_lat', 'origin_lon', 'scale'}.
    """
    cx, cy = latlon_to_tile(center_lat, center_lon, zoom)
    scale = tile_resolution_m_per_px(center_lat, zoom)
    tile_px = 256  # стандартный размер тайла

    x0 = cx - grid_radius
    y0 = cy - grid_radius
    n = 2 * grid_radius + 1

    logger.info(
        "Скачивание %d×%d=%d тайлов (zoom=%d, ≈%.1f м/пкс) ...",
        n, n, n * n, zoom, scale,
    )

    rows = []
    failed = 0
    for row_i in range(n):
        row_tiles = []
        for col_j in range(n):
            tx, ty = x0 + col_j, y0 + row_i
            tile = download_tile(tx, ty, zoom, server=server, cache_dir=cache_dir)
            if tile is None:
                tile = np.zeros((tile_px, tile_px, 3), dtype=np.uint8)
                failed += 1
            row_tiles.append(tile)
        rows.append(np.hstack(row_tiles))

    if failed > 0:
        logger.warning(
            "%d тайлов не удалось скачать (заменены чёрными). "
            "Проверьте подключение к интернету.", failed
        )

    mosaic = np.vstack(rows)
    origin_lat, origin_lon = tile_to_latlon(x0, y0, zoom)

    geo_transform = {
        "origin_lat": origin_lat,
        "origin_lon": origin_lon,
        "scale": scale,
    }
    logger.info(
        "Мозаика: %dx%d пкс, покрытие ≈%.1f×%.1f км",
        mosaic.shape[1], mosaic.shape[0],
        mosaic.shape[1] * scale / 1000,
        mosaic.shape[0] * scale / 1000,
    )
    return mosaic, geo_transform


# ═══════════════════════════════════════════
# Работа с ISPRS-датасетом
# ═══════════════════════════════════════════

# Соответствие RGB-цветов ISPRS Potsdam → классам Cityscapes
# Оригинальные ISPRS-классы (6): impervious, building, low_veg, tree, car, clutter
ISPRS_RGB_TO_CITYSCAPES = {
    (255, 255, 255): 0,   # impervious surfaces → road
    (0, 0, 255):     2,   # building            → building
    (0, 255, 255):   9,   # low vegetation      → terrain
    (0, 255, 0):     8,   # tree                → vegetation
    (255, 255, 0):   13,  # car                 → car
    (255, 0, 0):     11,  # clutter/background  → person (резервный класс)
}


def isprs_label_to_cityscapes(label_rgb: np.ndarray) -> np.ndarray:
    """
    Конвертирует ISPRS RGB-маску в Cityscapes-индексы.

    Args:
        label_rgb: (H, W, 3) маска ISPRS в RGB.

    Returns:
        (H, W) маска с классами Cityscapes 0–18.
    """
    h, w = label_rgb.shape[:2]
    mask = np.full((h, w), 9, dtype=np.uint8)  # default: terrain

    for rgb, cls_id in ISPRS_RGB_TO_CITYSCAPES.items():
        match = (
            (label_rgb[:, :, 0] == rgb[0]) &
            (label_rgb[:, :, 1] == rgb[1]) &
            (label_rgb[:, :, 2] == rgb[2])
        )
        mask[match] = cls_id

    return mask


def load_isprs_dataset(
    image_dir: Path,
    label_dir: Path,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    Загружает изображения и GT-маски из датасета ISPRS Potsdam/Vaihingen.

    Структура директорий ISPRS:
        image_dir/   — RGB снимки (*_RGB.tif или *.png)
        label_dir/   — GT-маски (*_label.tif или *.png, RGB-кодировка)

    Args:
        image_dir: путь к RGB снимкам.
        label_dir: путь к GT-маскам.

    Returns:
        (images, masks): два списка numpy-массивов.
    """
    import re

    image_files = sorted(image_dir.glob("*.png")) + sorted(image_dir.glob("*.tif"))
    logger.info("Найдено %d изображений в %s", len(image_files), image_dir)

    images, masks = [], []
    for img_path in image_files:
        # Ищем соответствующий файл маски
        label_path = label_dir / img_path.name
        if not label_path.is_file():
            # Попробуем с суффиксом _label
            stem = re.sub(r'_RGB$', '', img_path.stem)
            label_path = label_dir / f"{stem}_label{img_path.suffix}"

        if not label_path.is_file():
            logger.warning("Маска не найдена для %s, пропускаю", img_path.name)
            continue

        img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
        lbl_bgr = cv2.imread(str(label_path))
        lbl_rgb = cv2.cvtColor(lbl_bgr, cv2.COLOR_BGR2RGB)
        mask = isprs_label_to_cityscapes(lbl_rgb)

        images.append(img)
        masks.append(mask)

    logger.info("Загружено %d пар изображение/маска", len(images))
    return images, masks


# ═══════════════════════════════════════════
# Основная логика
# ═══════════════════════════════════════════

def run_esri(args: argparse.Namespace, config: Config) -> None:
    """Pipeline для спутниковых тайлов ESRI."""
    results_dir = Path("results_real")
    results_dir.mkdir(exist_ok=True)
    cache_dir = Path("tile_cache")

    # 1. Скачиваем мозаику
    zoom = args.zoom
    mosaic_rgb, geo_transform = download_tile_grid(
        center_lat=args.lat,
        center_lon=args.lon,
        zoom=zoom,
        grid_radius=args.grid_radius,
        server="esri",
        cache_dir=cache_dir,
    )

    cv2.imwrite(
        str(results_dir / "mosaic.png"),
        cv2.cvtColor(mosaic_rgb, cv2.COLOR_RGB2BGR),
    )
    logger.info("Мозаика сохранена: results_real/mosaic.png")

    # 2. Сегментация
    if args.no_model:
        logger.info("Режим --no-model: псевдо-сегментация по цвету")
        logger.warning(
            "На реальных спутниковых снимках псевдо-сегментация даёт плохое "
            "качество — цвета не совпадают с палитрой Cityscapes. "
            "Для нормальных результатов используйте SegFormer (без --no-model)."
        )
        segment_fn = lambda img: pseudo_segment_by_color(img, config)
    else:
        from segmentation.model import SegmentationModel
        model = SegmentationModel(config)
        segment_fn = model.predict

    # 3. Сегментируем мозаику по тайлам (экономим память)
    logger.info("Сегментация мозаики...")
    ts = config.TILE_SIZE
    h, w = mosaic_rgb.shape[:2]
    seg_map = np.zeros((h, w), dtype=np.uint8)

    from tqdm import tqdm

    tiles_y = list(range(0, h - ts + 1, ts)) or [0]
    tiles_x = list(range(0, w - ts + 1, ts)) or [0]

    for y in tqdm(tiles_y, desc="Сегментация строк"):
        for x in tiles_x:
            tile = mosaic_rgb[y : y + ts, x : x + ts]
            if tile.shape[0] < 16 or tile.shape[1] < 16:
                continue
            mask = segment_fn(tile)
            seg_map[y : y + mask.shape[0], x : x + mask.shape[1]] = mask

    # Визуализация сегментации
    viz = SegmentationVisualizer(config)
    viz.save_visualization(
        mosaic_rgb[:h, :w],
        seg_map,
        str(results_dir / "segmentation.png"),
    )

    # 4. Строим индекс
    logger.info("Построение индекса...")
    builder = MapBuilder(config=config, segment_fn=segment_fn)
    builder.build_from_map_tile(seg_map, geo_transform)
    builder.save(str(config.MAP_INDEX_DIR))
    n = len(builder.metadata)
    logger.info("Индекс: %d тайлов", n)

    if n < 2:
        logger.error(
            "Слишком мало тайлов в индексе. "
            "Увеличьте --grid-radius или уменьшите zoom."
        )
        return

    # 5. Выбираем запросный тайл (случайный)
    rng = np.random.RandomState(args.seed)
    query_idx = rng.randint(0, n)
    meta = builder.metadata[query_idx]
    qx = meta.get("tile_x", 0)
    qy = meta.get("tile_y", 0)

    # Добавляем небольшой случайный сдвиг для реализма
    jitter = rng.randint(-30, 31, size=2)
    qx2 = max(0, min(w - ts, qx + jitter[0]))
    qy2 = max(0, min(h - ts, qy + jitter[1]))

    query_rgb = mosaic_rgb[qy2 : qy2 + ts, qx2 : qx2 + ts].copy()
    gt_lat = meta["lat"]
    gt_lon = meta["lon"]

    cv2.imwrite(
        str(results_dir / "query_tile.png"),
        cv2.cvtColor(query_rgb, cv2.COLOR_RGB2BGR),
    )

    # 6. Локализация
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
    logger.info("РЕЗУЛЬТАТ (реальные данные ESRI)")
    logger.info("=" * 60)
    logger.info("Центр области: (%.5f, %.5f)", args.lat, args.lon)
    logger.info("Zoom=%d, scale=%.2f м/пкс", zoom, geo_transform["scale"])
    logger.info("Тайлов в базе: %d", n)
    logger.info("GT:   (%.6f, %.6f)", gt_lat, gt_lon)
    logger.info("Pred: (%.6f, %.6f)", pred_lat, pred_lon)
    logger.info("Ошибка: %.1f м", error_m)
    logger.info("Confidence: %.4f", result["confidence"])
    logger.info("Время: %.1f мс", result["processing_time_ms"])
    logger.info("=" * 60)

    # 7. Итоговая визуализация
    _save_result_figure(
        mosaic_rgb, seg_map, query_rgb,
        result, qx2, qy2, ts,
        gt_lat, gt_lon, pred_lat, pred_lon, error_m,
        results_dir, config,
    )

    logger.info("Результаты в %s", results_dir.resolve())


def run_isprs(args: argparse.Namespace, config: Config) -> None:
    """Pipeline для датасета ISPRS Potsdam/Vaihingen."""
    image_dir = Path(args.image_dir)
    label_dir = Path(args.label_dir)
    results_dir = Path("results_real")
    results_dir.mkdir(exist_ok=True)

    if not image_dir.is_dir():
        logger.error("Директория с изображениями не найдена: %s", image_dir)
        logger.info(
            "\nКак скачать ISPRS Potsdam:\n"
            "  1. Перейти на https://www.isprs.org/education/benchmarks/UrbanClassification/\n"
            "  2. Скачать '2_Ortho_RGB.zip' и '5_Labels_all.zip'\n"
            "  3. Распаковать в папки ./isprs/images/ и ./isprs/labels/\n"
            "  4. Запустить: python real_data_demo.py --source isprs "
            "--image-dir ./isprs/images --label-dir ./isprs/labels\n"
        )
        return

    images, masks = load_isprs_dataset(image_dir, label_dir)
    if not images:
        logger.error("Нет данных для обработки")
        return

    # Координаты датасета Potsdam (Германия) — задайте свои если нужно
    # Для Vaihingen: lat=48.9, lon=9.18
    geo_transform = {
        "origin_lat": args.lat,
        "origin_lon": args.lon,
        "scale": args.isprs_scale,
    }

    logger.info("Построение индекса из %d изображений ISPRS...", len(images))
    builder = MapBuilder(config=config)

    extractor = FeatureExtractor(config)
    for i, (img, mask) in enumerate(zip(images, masks)):
        feat = extractor.extract(mask)
        # Примерные координаты (равномерно по сетке)
        lat = geo_transform["origin_lat"] + i * 0.001
        lon = geo_transform["origin_lon"] + (i % 5) * 0.001
        builder.add_entry(feat, {
            "lat": lat, "lon": lon, "yaw": 0.0,
            "image_path": f"isprs_{i}"
        })

    builder.save(str(config.MAP_INDEX_DIR))
    n = len(builder.metadata)
    logger.info("Индекс: %d записей", n)

    # Локализация первого изображения как запроса
    query_img = images[0]
    gt_lat = builder.metadata[0]["lat"]
    gt_lon = builder.metadata[0]["lon"]

    matcher = MapMatcher(features=builder.features, metadata=builder.metadata, config=config)
    localizer = Localizer(matcher=matcher, config=config,
                          segment_fn=lambda img: isprs_label_to_cityscapes(img))

    # Напрямую передаём маску
    feat = extractor.extract(masks[0])
    candidates = matcher.match(feat)
    best = candidates[0] if candidates else {}

    error_m = haversine_distance(
        best.get("lat", 0), best.get("lon", 0), gt_lat, gt_lon
    )
    logger.info("ISPRS локализация: ошибка=%.1f м, score=%.4f",
                error_m, best.get("score", 0))

    viz = SegmentationVisualizer(config)
    viz.save_visualization(query_img, masks[0], str(results_dir / "isprs_result.png"))


def run_local(args: argparse.Namespace, config: Config) -> None:
    """Pipeline для произвольной папки с изображениями и CSV координат."""
    image_dir = Path(args.image_dir)
    coords_csv = Path(args.coords)
    results_dir = Path("results_real")
    results_dir.mkdir(exist_ok=True)

    if not image_dir.is_dir():
        logger.error("Директория не найдена: %s", image_dir)
        _print_csv_format_help()
        return
    if not coords_csv.is_file():
        logger.error("CSV не найден: %s", coords_csv)
        _print_csv_format_help()
        return

    if args.no_model:
        segment_fn = lambda img: pseudo_segment_by_color(img, config)
    else:
        from segmentation.model import SegmentationModel
        model = SegmentationModel(config)
        segment_fn = model.predict

    builder = MapBuilder(config=config, segment_fn=segment_fn)
    builder.build_from_images(str(image_dir), str(coords_csv))
    builder.save(str(config.MAP_INDEX_DIR))

    n = len(builder.metadata)
    logger.info("Индекс построен: %d изображений", n)
    if n == 0:
        return

    # Тест: локализовать первое изображение
    import csv
    with open(coords_csv, "r", encoding="utf-8") as f:
        first_row = next(csv.DictReader(f))

    img_path = image_dir / first_row["filename"]
    gt_lat = float(first_row["lat"])
    gt_lon = float(first_row["lon"])

    image = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)

    matcher = MapMatcher(features=builder.features, metadata=builder.metadata, config=config)
    localizer = Localizer(matcher=matcher, config=config, segment_fn=segment_fn)
    result = localizer.localize(image)

    error_m = haversine_distance(result["lat"], result["lon"], gt_lat, gt_lon)
    logger.info("Ошибка локализации: %.1f м", error_m)

    viz = SegmentationVisualizer(config)
    viz.save_visualization(image, result["segmentation_mask"],
                           str(results_dir / "local_result.png"))


def _print_csv_format_help() -> None:
    logger.info(
        "\nОжидаемый формат coords.csv:\n"
        "  filename,lat,lon,yaw\n"
        "  frame_001.jpg,55.7558,37.6173,0.0\n"
        "  frame_002.jpg,55.7560,37.6175,45.0\n"
        "  ...\n"
        "Столбец yaw (курс дрона) — необязателен."
    )


def _save_result_figure(
    mosaic: np.ndarray,
    seg_map: np.ndarray,
    query_rgb: np.ndarray,
    result: dict,
    qx: int, qy: int, ts: int,
    gt_lat: float, gt_lon: float,
    pred_lat: float, pred_lon: float,
    error_m: float,
    results_dir: Path,
    config: Config,
) -> None:
    """Сохраняет итоговый отчётный рисунок."""
    viz = SegmentationVisualizer(config)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Мозаика с метками
    ax = axes[0]
    ax.imshow(mosaic)
    rect = plt.Rectangle((qx, qy), ts, ts,
                          linewidth=2, edgecolor="lime",
                          facecolor="none", linestyle="--")
    ax.add_patch(rect)
    if result["top_k"]:
        best = result["top_k"][0]
        px = best.get("tile_x", qx)
        py = best.get("tile_y", qy)
        ax.plot(px + ts // 2, py + ts // 2, "rx", markersize=14,
                markeredgewidth=3, label="Предсказание")
    ax.plot(qx + ts // 2, qy + ts // 2, "go", markersize=10,
            markeredgewidth=2, label="GT")
    ax.legend(fontsize=9)
    ax.set_title("Аэроснимок (ESRI)")
    ax.axis("off")

    # Семантическая карта
    ax = axes[1]
    ax.imshow(viz.colorize(seg_map))
    rect2 = plt.Rectangle((qx, qy), ts, ts,
                           linewidth=2, edgecolor="lime",
                           facecolor="none", linestyle="--")
    ax.add_patch(rect2)
    ax.set_title("Семантическая карта")
    ax.axis("off")

    # Запросный тайл + его маска
    ax = axes[2]
    q_mask = result["segmentation_mask"]
    blended = viz.overlay(query_rgb, q_mask, alpha=0.5)
    ax.imshow(blended)
    ax.set_title(
        f"Запрос + сегментация\n"
        f"Ошибка: {error_m:.1f} м  |  conf: {result['confidence']:.3f}"
    )
    ax.axis("off")

    fig.suptitle(
        f"GT: ({gt_lat:.5f}, {gt_lon:.5f})   "
        f"Pred: ({pred_lat:.5f}, {pred_lon:.5f})",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(str(results_dir / "result_overview.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Сводный рисунок: results_real/result_overview.png")


# ═══════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Локализация БПЛА на реальных данных",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--source", choices=["esri", "isprs", "local_dir"],
                        default="esri", help="Источник данных")
    parser.add_argument("--no-model", action="store_true",
                        help="Псевдо-сегментация (без SegFormer)")
    parser.add_argument("--seed", type=int, default=42)

    # ESRI / координаты
    parser.add_argument("--lat", type=float, default=55.7558,
                        help="Широта центра области (default: Москва)")
    parser.add_argument("--lon", type=float, default=37.6173,
                        help="Долгота центра области")
    parser.add_argument("--zoom", type=int, default=17,
                        help="Уровень zoom (16=2.4м/пкс, 17=1.2м/пкс, 18=0.6м/пкс)")
    parser.add_argument("--grid-radius", type=int, default=3,
                        help="Радиус сетки тайлов (default: 3 → 7×7=49 тайлов)")

    # ISPRS
    parser.add_argument("--label-dir", type=str, default="./isprs/labels",
                        help="Директория GT-масок ISPRS")
    parser.add_argument("--isprs-scale", type=float, default=0.09,
                        help="Разрешение ISPRS в м/пкс (Potsdam=0.09)")

    # Local dir
    parser.add_argument("--image-dir", type=str, default="./images",
                        help="Директория с изображениями")
    parser.add_argument("--coords", type=str, default="./images/coords.csv",
                        help="CSV с координатами")

    args = parser.parse_args()
    np.random.seed(args.seed)

    config = Config()

    if args.source == "esri":
        run_esri(args, config)
    elif args.source == "isprs":
        run_isprs(args, config)
    elif args.source == "local_dir":
        run_local(args, config)


if __name__ == "__main__":
    main()
