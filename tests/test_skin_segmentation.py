"""E10 — segmentasi kulit: mask, blob kecil, kotak pencarian, dan dua cara pemasangan ke detektor."""

import dataclasses

import cv2
import numpy as np
import pytest

from pcdface.detection.base import DetectionResult, Detector
from pcdface.detection.skin_seg import (
    SkinPostFilterDetector,
    SkinPreSearchDetector,
    build_skin_detector,
    keep_skin_boxes,
    merge_overlapping,
    remove_small_blobs,
    segment_skin,
    skin_fraction,
    skin_regions,
)

SKIN_BGR = (120, 150, 210)        # Cr ≈ 155, Cb ≈ 105 → di dalam rentang Chai & Ngan
BLUE_BGR = (200, 80, 30)          # latar biru, jelas bukan kulit


def skin_ycrcb_ok() -> None:
    _, cr, cb = cv2.cvtColor(np.uint8([[SKIN_BGR]]), cv2.COLOR_BGR2YCrCb)[0, 0]
    assert 133 <= cr <= 173 and 77 <= cb <= 127


def scene() -> np.ndarray:
    """Latar biru dengan satu 'wajah' elips warna kulit di (200..300, 100..240) dan satu bintik kulit 3×3."""
    image = np.full((400, 500, 3), BLUE_BGR, np.uint8)
    cv2.ellipse(image, (250, 170), (50, 70), 0, 0, 360, SKIN_BGR, -1)
    image[20:23, 20:23] = SKIN_BGR
    return image


class StubDetector(Detector):
    """Selalu mengembalikan kotak yang sama (koordinat citra masukan) dan mencatat ukuran masukannya."""

    def __init__(self, boxes, scores=None):
        self.boxes, self.scores, self.seen = boxes, scores, []
        self.has_scores = scores is not None

    def detect(self, image_bgr):
        self.seen.append(image_bgr.shape[:2])
        return DetectionResult(boxes=list(self.boxes), scores=self.scores, elapsed_ms=0.0)


def test_skin_color_is_inside_chai_ngan_range():
    skin_ycrcb_ok()


def test_mask_keeps_face_and_drops_small_speck(cfg):
    stages = segment_skin(scene(), cfg.skin_segmentation)
    assert stages.raw[22, 22] == 255                  # bintik terdeteksi di mask mentah
    assert stages.final[22, 22] == 0                  # tetapi hilang setelah opening / buang blob kecil
    assert stages.final[170, 250] == 255              # pusat wajah tetap kulit
    assert stages.final[380, 480] == 0                # latar biru bukan kulit


def test_remove_small_blobs_uses_area_ratio():
    mask = np.zeros((100, 100), np.uint8)
    mask[0:2, 0:2] = 255          # 4 px = 0,04%
    mask[50:70, 50:70] = 255      # 400 px = 4%
    cleaned = remove_small_blobs(mask, 0.01)
    assert cleaned[0, 0] == 0 and cleaned[60, 60] == 255


def test_skin_fraction_counts_pixels_inside_box():
    mask = np.zeros((10, 10), np.uint8)
    mask[:, :5] = 255
    assert skin_fraction(mask, (0, 0, 10, 10)) == pytest.approx(0.5)
    assert skin_fraction(mask, (0, 0, 5, 5)) == pytest.approx(1.0)
    assert skin_fraction(mask, (20, 20, 5, 5)) == 0.0          # di luar foto


def test_merge_overlapping_joins_chains():
    boxes = [(0, 0, 10, 10), (8, 8, 10, 10), (16, 16, 4, 4), (50, 50, 5, 5)]
    assert merge_overlapping(boxes) == [(0, 0, 20, 20), (50, 50, 5, 5)]


def test_skin_regions_add_margin_and_clip():
    mask = np.zeros((100, 100), np.uint8)
    mask[10:30, 0:20] = 255
    (x, y, w, h), = skin_regions(mask, 0.5)
    assert (x, y) == (0, 0)                # perlebaran ke kiri/atas dipotong di tepi foto
    assert (x + w, y + h) == (30, 40)      # 20 px × 0,5 = 10 px tiap sisi


def test_pre_search_maps_crop_coordinates_back(cfg):
    stub = StubDetector([(5, 6, 20, 30)], scores=[0.9])
    detector = SkinPreSearchDetector(stub, cfg.skin_segmentation, "uji")
    result = detector.detect(scene())
    (rx, ry, rw, rh), = result.info["regions"]
    assert stub.seen == [(rh, rw)]                                 # detektor dasar hanya melihat potongan
    assert result.boxes == [(rx + 5, ry + 6, 20, 30)]
    assert result.scores == [0.9]


def test_pre_search_skips_photo_without_skin(cfg):
    stub = StubDetector([(5, 5, 20, 20)])
    result = SkinPreSearchDetector(stub, cfg.skin_segmentation, "uji").detect(np.full((200, 200, 3), BLUE_BGR, np.uint8))
    assert result.boxes == [] and stub.seen == []


def test_post_filter_drops_background_box(cfg):
    face, wall = (215, 120, 70, 100), (380, 300, 80, 80)
    stub = StubDetector([face, wall], scores=[0.9, 0.8])
    result = SkinPostFilterDetector(stub, cfg.skin_segmentation, "uji").detect(scene())
    assert result.boxes == [face] and result.scores == [0.9]
    assert result.info["skin_fractions"][1] == 0.0


def test_keep_skin_boxes_threshold_is_inclusive():
    mask = np.zeros((10, 10), np.uint8)
    mask[:, :4] = 255
    boxes, scores, fractions = keep_skin_boxes(mask, [(0, 0, 10, 10)], None, 0.4)
    assert boxes == [(0, 0, 10, 10)] and scores is None and fractions == [pytest.approx(0.4)]


@pytest.mark.parametrize("variant", ["haar_segA", "haar_segB", "yolo_n_segB"])
def test_build_skin_detector_synthetic(cfg, variant):
    with build_skin_detector(variant, cfg, synthetic=True) as detector:
        result = detector.detect(scene())
    assert isinstance(result, DetectionResult)
    assert detector.name == variant


def test_post_filter_threshold_override(cfg):
    params = dataclasses.replace(cfg.skin_segmentation, skin_fraction=0.9)
    detector = SkinPostFilterDetector(StubDetector([(215, 120, 70, 100)]), params, "uji", threshold=0.1)
    assert detector.threshold == 0.1


def test_mcnemar_exact_known_values():
    from pcdface.evaluation.stats import mcnemar_exact

    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(45, 0) == pytest.approx(2 * 0.5 ** 45)
    assert mcnemar_exact(2, 13) == pytest.approx(mcnemar_exact(13, 2)) == pytest.approx(0.0074, abs=1e-4)
    with pytest.raises(ValueError):
        mcnemar_exact(-1, 2)


def test_eval_seg_synthetic_pipeline(small_cfg, tmp_path):
    """Jalur E10 lengkap (FakeDetector): tabel, uji, grafik, cache, dan pengeluaran foto dari config."""
    import pandas as pd

    from pcdface.synthetic import generate_folder
    from pcdface.tools import eval_segmentation

    paths = dataclasses.replace(small_cfg.paths.with_data_root(tmp_path / "data"), results=tmp_path / "results")
    folder = generate_folder(small_cfg, paths, tmp_path / "foto", photos_per_subject=4)
    excluded = sorted(p.relative_to(folder).as_posix() for p in folder.glob("S01/*.jpg"))[0]
    cfg = dataclasses.replace(small_cfg, skin_segmentation=dataclasses.replace(
        small_cfg.skin_segmentation, exclude=(excluded,), examples=2))
    out = eval_segmentation.evaluate(cfg, paths, folder, synthetic=True, timing=True, plots=True)

    summary = pd.read_csv(out / "e10_ringkasan.csv")
    assert list(summary["varian"]) == ["haar", "haar_segA", "haar_segB", "yolo_n", "yolo_n_segB"]
    assert (summary["foto"] == 15).all()                                   # 16 foto − 1 dikeluarkan
    assert (summary["TP"] + summary["FN"] == 15).all()
    base = summary.set_index("varian")
    for variant, source in (("haar_segB", "haar"), ("yolo_n_segB", "yolo_n")):   # pasca-filter hanya membuang kotak
        assert base.loc[variant, "TP"] <= base.loc[source, "TP"] and base.loc[variant, "FP"] <= base.loc[source, "FP"]
    mcnemar = pd.read_csv(out / "e10_mcnemar.csv")
    assert len(mcnemar) == 6 and mcnemar["p_mcnemar"].between(0, 1).all()
    post = mcnemar[mcnemar["varian"].str.endswith("segB") & (mcnemar["uji"] == "per wajah (terdeteksi)")]
    assert (post["hanya_varian"] == 0).all()                               # B tidak bisa menambah wajah
    sens = pd.read_csv(out / "e10_sensitivitas_ambang.csv")
    assert set(sens["status"]) == {"utama (ditetapkan sebelumnya)", "eksplorasi"}
    for name in ("e10_per_subjek", "e10_wajah_hilang", "e10_lokasi_fp", "e10_kulit_wajah", "e10_mask_kulit"):
        assert (out / f"{name}.csv").exists() and (out / f"{name}.md").exists()
    for name in ("grafik_e10_metrik", "grafik_e10_waktu", "grafik_e10_sensitivitas"):
        assert (out / f"{name}.png").exists()
    assert len(list((out / "contoh_mask").glob("*.jpg"))) == 2
    assert (out / "deteksi" / "haar_segA_ap.jsonl").exists() and (out / "RINGKASAN_E10.md").exists()
