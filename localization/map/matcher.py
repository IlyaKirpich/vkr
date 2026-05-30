"""
Поиск соответствия (matching) между запросным дескриптором и картой-базой.

Поддерживает два режима: FAISS (IndexFlatIP) для больших баз
и brute-force (scipy cosine) для малых.
"""

import logging
from typing import Any, Optional

import cv2
import numpy as np
from scipy.spatial.distance import cosine as cosine_dist

from config import Config

logger = logging.getLogger(__name__)


class MapMatcher:
    """
    Поиск ближайших дескрипторов в карте-базе.

    Attributes:
        config: конфигурация.
        features: матрица дескрипторов базы (N, D).
        metadata: метаданные для каждого дескриптора.
        faiss_index: FAISS-индекс (если используется).
    """

    def __init__(
        self,
        features: np.ndarray,
        metadata: list[dict[str, Any]],
        config: Optional[Config] = None,
    ) -> None:
        """
        Args:
            features: матрица дескрипторов (N, D), float32.
            metadata: список словарей метаданных.
            config: конфигурация.
        """
        self.config = config or Config()
        self.features = features.astype(np.float32).copy()
        self.metadata = metadata
        self.faiss_index = None

        if self.config.INDEX_TYPE == "faiss":
            self._build_faiss_index()

    def _build_faiss_index(self) -> None:
        """Создаёт FAISS-индекс для косинусного поиска (inner product после L2-нормализации)."""
        try:
            import faiss

            dim = self.features.shape[1]
            self.faiss_index = faiss.IndexFlatIP(dim)
            feats = self.features.copy()
            faiss.normalize_L2(feats)
            self.faiss_index.add(feats)
            logger.info("FAISS индекс построен: %d векторов, dim=%d",
                        self.features.shape[0], dim)
        except ImportError:
            logger.warning("faiss не установлен, переключаюсь на brute_force")
            self.config.INDEX_TYPE = "brute_force"

    def match(self, query_feature: np.ndarray) -> list[dict[str, Any]]:
        """
        Ищет TOP_K ближайших кандидатов к запросному дескриптору.

        Args:
            query_feature: вектор признаков (D,), float32, L2-нормализованный.

        Returns:
            Список из TOP_K словарей:
            [{'lat': float, 'lon': float, 'score': float, 'index': int, ...}]
        """
        k = min(self.config.TOP_K, len(self.metadata))

        if self.config.INDEX_TYPE == "faiss" and self.faiss_index is not None:
            return self._match_faiss(query_feature, k)
        return self._match_brute_force(query_feature, k)

    def _match_faiss(
        self, query: np.ndarray, k: int
    ) -> list[dict[str, Any]]:
        """Поиск через FAISS IndexFlatIP."""
        import faiss

        q = query.reshape(1, -1).astype(np.float32).copy()
        faiss.normalize_L2(q)
        scores, indices = self.faiss_index.search(q, k)

        results: list[dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            entry = dict(self.metadata[idx])
            entry["score"] = float(score)
            entry["index"] = int(idx)
            results.append(entry)
        return results

    def _match_brute_force(
        self, query: np.ndarray, k: int
    ) -> list[dict[str, Any]]:
        """Полный перебор через scipy cosine distance."""
        q = query.astype(np.float64)
        distances: list[tuple[float, int]] = []

        for i in range(self.features.shape[0]):
            d = cosine_dist(q, self.features[i].astype(np.float64))
            distances.append((d, i))

        distances.sort(key=lambda x: x[0])

        results: list[dict[str, Any]] = []
        for d, idx in distances[:k]:
            entry = dict(self.metadata[idx])
            entry["score"] = float(1.0 - d)  # similarity
            entry["index"] = int(idx)
            results.append(entry)
        return results

    def refine(
        self,
        query_mask: np.ndarray,
        candidate_mask: np.ndarray,
    ) -> dict[str, Any]:
        """
        Уточнение позиции аффинным совмещением масок.

        Выполняет phase-correlation на бинарных масках основных классов
        (road + building), чтобы получить субпиксельный сдвиг.

        Args:
            query_mask: маска запроса (H, W), 0–18.
            candidate_mask: маска тайла-кандидата (H', W'), 0–18.

        Returns:
            {'dx': float, 'dy': float, 'correlation': float}
            — сдвиг в пикселях и пиковая корреляция.
        """
        # Бинарная маска road + building (классы 0, 2)
        q_bin = ((query_mask == 0) | (query_mask == 2)).astype(np.float32)
        c_bin = ((candidate_mask == 0) | (candidate_mask == 2)).astype(np.float32)

        # Приводим к одинаковому размеру
        h = min(q_bin.shape[0], c_bin.shape[0])
        w = min(q_bin.shape[1], c_bin.shape[1])
        q_bin = cv2.resize(q_bin, (w, h))
        c_bin = cv2.resize(c_bin, (w, h))

        # Phase correlation
        shift, response = cv2.phaseCorrelate(
            q_bin.astype(np.float64),
            c_bin.astype(np.float64),
        )

        return {
            "dx": float(shift[0]),
            "dy": float(shift[1]),
            "correlation": float(response),
        }
