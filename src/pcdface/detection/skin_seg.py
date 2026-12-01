"""Segmentasi warna kulit sebagai praproses detektor wajah (E10, PRD §12.2 butir 21–26).

Mask kulit:
1. BGR → YCrCb, ambang kroma Chai & Ngan (1999): 77 ≤ Cb ≤ 127, 133 ≤ Cr ≤ 173
   (fungsi `skin_mask` dipakai ulang dari detektor `ycbcr`).
2. Opening (buang bintik) lalu closing (tutup lubang mata/mulut), elips `kernel`×`kernel`.
3. Buang blob kulit yang lebih kecil dari `min_blob_ratio` luas foto.

Dua cara memasang mask ke detektor:

- Varian A, `SkinPreSearchDetector`: detektor hanya dijalankan di dalam kotak tiap blob kulit
  (diperlebar `roi_margin`, kotak yang bertumpuk digabung), lalu kotaknya dipetakan kembali.
  Menguji efek pada kecepatan — dan risikonya: wajah di luar blob tidak akan pernah dicari.
- Varian B, `SkinPostFilterDetector`: detektor dijalankan di seluruh foto, lalu kotak yang
  proporsi piksel kulitnya < `skin_fraction` dibuang. Menguji efek pada false positive.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from pcdface.boxes import Box
from pcdface.config import Config, SkinSegConfig
from pcdface.detection.base import DetectionResult, Detector
from pcdface.detection.ycbcr import skin_mask

#: varian E10 → (detektor dasar, cara pemasangan)
VARIANTS: dict[str, tuple[str, str]] = {
    "haar_segA": ("haar", "pre"),
    "haar_segB": ("haar", "post"),
    "yolo_n_segB": ("yolo_n", "post"),
}


@dataclass
class SkinMask:
    """Tahap-tahap mask kulit (0/255). `final` yang dipakai varian A dan B."""

    raw: np.ndarray
    opened: np.ndarray
    closed: np.ndarray
    final: np.ndarray


def remove_small_blobs(mask: np.ndarray, min_ratio: float) -> np.ndarray:
    """Hapus komponen terhubung (8-tetangga) yang luasnya < `min_ratio` × luas foto."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = min_ratio * mask.shape[0] * mask.shape[1]
    keep = np.zeros(count, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area      # label 0 = latar
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def segment_skin(image_bgr: np.ndarray, params: SkinSegConfig) -> SkinMask:
    """Mask kulit: ambang YCrCb → opening → closing → buang blob kecil."""
    raw = skin_mask(image_bgr, params)          # hanya memakai cb_range dan cr_range
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (params.kernel, params.kernel))
    opened = cv2.morphologyEx(raw, cv2.MORPH_OPEN, kernel)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
    return SkinMask(raw, opened, closed, remove_small_blobs(closed, params.min_blob_ratio))


def skin_fraction(mask: np.ndarray, box: Box) -> float:
    """Proporsi piksel kulit (nilai > 0) di dalam kotak (x, y, w, h); 0 bila kotak di luar foto."""
    x, y, w, h = (int(round(v)) for v in box)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(mask.shape[1], x + w), min(mask.shape[0], y + h)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return float(np.count_nonzero(mask[y0:y1, x0:x1])) / ((x1 - x0) * (y1 - y0))


def _overlap(a: Box, b: Box) -> bool:
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


def merge_overlapping(boxes: list[Box]) -> list[Box]:
    """Gabungkan kotak yang bertumpuk menjadi kotak pembatasnya, diulang sampai tidak ada yang bertumpuk."""
    merged = [tuple(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        for i in range(len(merged)):
            for j in range(i + 1, len(merged)):
                if _overlap(merged[i], merged[j]):
                    (ax, ay, aw, ah), (bx, by, bw, bh) = merged[i], merged[j]
                    x0, y0 = min(ax, bx), min(ay, by)
                    x1, y1 = max(ax + aw, bx + bw), max(ay + ah, by + bh)
                    merged[i] = (x0, y0, x1 - x0, y1 - y0)
                    del merged[j]
                    changed = True
                    break
            if changed:
                break
    return sorted(merged)


def skin_regions(mask: np.ndarray, margin: float) -> list[Box]:
    """Kotak pencarian varian A: kotak tiap blob, diperlebar `margin` per sisi, dipotong di tepi, digabung."""
    height, width = mask.shape[:2]
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    regions = []
    for label in range(1, count):
        x, y, w, h = (int(v) for v in stats[label, :4])
        dx, dy = int(round(margin * w)), int(round(margin * h))
        x0, y0 = max(0, x - dx), max(0, y - dy)
        x1, y1 = min(width, x + w + dx), min(height, y + h + dy)
        regions.append((x0, y0, x1 - x0, y1 - y0))
    return merge_overlapping(regions)


class SkinPreSearchDetector(Detector):
    """Varian A: detektor dasar hanya mencari di dalam kotak blob kulit."""

    def __init__(self, base: Detector, params: SkinSegConfig, name: str) -> None:
        self.base, self.params, self.name = base, params, name
        self.has_scores = base.has_scores

    def detect(self, image_bgr: np.ndarray) -> DetectionResult:
        start = time.perf_counter()
        mask = segment_skin(image_bgr, self.params).final
        regions = skin_regions(mask, self.params.roi_margin)
        boxes: list[Box] = []
        scores: list[float] = []
        for rx, ry, rw, rh in regions:
            result = self.base.detect(image_bgr[ry:ry + rh, rx:rx + rw])
            boxes += [(x + rx, y + ry, w, h) for x, y, w, h in result.boxes]   # koordinat potongan → foto
            if result.scores is not None:
                scores += list(result.scores)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return DetectionResult(boxes=boxes, scores=scores if self.has_scores else None, elapsed_ms=elapsed_ms,
                               info={"regions": regions})

    def close(self) -> None:
        self.base.close()


def keep_skin_boxes(mask: np.ndarray, boxes: list[Box], scores: list[float] | None,
                    threshold: float) -> tuple[list[Box], list[float] | None, list[float]]:
    """Saringan varian B. Kembalikan (kotak lolos, skornya, proporsi kulit semua kotak masukan)."""
    fractions = [skin_fraction(mask, box) for box in boxes]
    keep = [i for i, f in enumerate(fractions) if f >= threshold]
    return [boxes[i] for i in keep], ([scores[i] for i in keep] if scores is not None else None), fractions


class SkinPostFilterDetector(Detector):
    """Varian B: detektor dasar di seluruh foto, lalu kotak dengan proporsi kulit < ambang dibuang."""

    def __init__(self, base: Detector, params: SkinSegConfig, name: str, threshold: float | None = None) -> None:
        self.base, self.params, self.name = base, params, name
        self.threshold = params.skin_fraction if threshold is None else threshold
        self.has_scores = base.has_scores

    def detect(self, image_bgr: np.ndarray) -> DetectionResult:
        start = time.perf_counter()
        result = self.base.detect(image_bgr)
        mask = segment_skin(image_bgr, self.params).final
        boxes, scores, fractions = keep_skin_boxes(mask, list(result.boxes), result.scores, self.threshold)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return DetectionResult(boxes=boxes, scores=scores, elapsed_ms=elapsed_ms, info={"skin_fractions": fractions})

    def close(self) -> None:
        self.base.close()


def build_skin_detector(variant: str, cfg: Config, mode: str = "operating", synthetic: bool = False,
                        threshold: float | None = None) -> Detector:
    """Bangun varian E10 (`haar_segA`, `haar_segB`, `yolo_n_segB`) di atas detektor dasar dari registry."""
    from pcdface.detection.registry import build_detector

    if variant not in VARIANTS:
        raise ValueError(f"varian tidak dikenal: {variant!r}. Pilihan: {', '.join(VARIANTS)}")
    base_name, kind = VARIANTS[variant]
    base = build_detector(base_name, cfg, mode=mode, synthetic=synthetic)
    if kind == "pre":
        return SkinPreSearchDetector(base, cfg.skin_segmentation, variant)
    return SkinPostFilterDetector(base, cfg.skin_segmentation, variant, threshold)
