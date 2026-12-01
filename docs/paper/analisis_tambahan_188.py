"""Analisis tambahan naskah Haar vs YOLOv8-face (188 foto) — tindak lanjut review 27 Okt 2026.

Menghitung angka yang dipakai di naskah revisi v3 dan di `VALIDASI_NASKAH_188.md` §12:

1. kategori arah hadap wajah dari 5 landmark YOLOv8-face + recall per kategori (uji eksak Fisher);
2. recall menurut ukuran wajah relatif (tinggi kotak manual ÷ tinggi citra, proksi jarak);
3. konvensi kotak: IoU 0,3/0,4/0,5/0,75, kriteria titik pusat, batas IoU kotak persegi, lebar/tinggi kotak;
4. sapuan minNeighbors Haar 0–10 dan AP dengan skor jumlah tetangga (analisis tambahan, bukan AP utama PRD);
5. akurasi kedua detektor pada sisi terpanjang 640/1280/1920 px;
6. LBPH: galeri sendiri + kotak oracle, dan galeri manual + kotak terbesar (uji McNemar eksak);
7. opsional `--waktu-1thread`: waktu deteksi dengan OpenCV berurutan (setNumThreads(0)).

Jalankan dari akar repo (deteksi titik operasi diambil dari cache `results/e9_deteksi/`):

    python docs/paper/analisis_tambahan_188.py
    python docs/paper/analisis_tambahan_188.py --waktu-1thread     # ±10 menit, jangan jalankan bersamaan proses berat

Keluaran CSV ke `results/paper_188/` (results/ tidak di-commit).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from pcdface.config import load_config
from pcdface.dataset.annotations import folder_annotations_path, load_annotations
from pcdface.dataset.metadata import read_subjects
from pcdface.detection.registry import build_detector
from pcdface.evaluation.average_precision import pool, score_image
from pcdface.evaluation.matching import iou, match_greedy
from pcdface.evaluation.stats import wilson
from pcdface.experiments import e9_folder as E
from pcdface.recognition.lbph import LBPHRecognizer, consenting_subjects, face_patch
from pcdface.tools.paper_e9 import measure_times, resize_long_side

FOLDER = Path("data/DATASET-MUSANG-PCD")
EXCLUDED = ("S01/020",)          # tidak memiliki crop manual valid pada naskah 188 foto
YAW_SIDE, YAW_OBLIQUE, PITCH_UP = 0.45, 0.15, 0.45
SIZE_BINS = [0, 0.45, 0.50, 0.55, 0.60, 1.01]


def ci(k: int, n: int) -> str:
    e = wilson(k, n)
    return f"{e.value:.3f} [{e.low:.3f}; {e.high:.3f}]"


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    return tp / (tp + fp), tp / (tp + fn), 2 * tp / (2 * tp + fp + fn)


def fisher_exact(a: int, b: int, c: int, d: int) -> float:
    """p dua sisi uji eksak Fisher untuk tabel [[a, b], [c, d]]."""
    r1, c1, n = a + b, a + c, a + b + c + d
    pmf = [math.comb(c1, x) * math.comb(n - c1, r1 - x) / math.comb(n, r1)
           for x in range(max(0, r1 + c1 - n), min(r1, c1) + 1)]
    p0 = math.comb(c1, a) * math.comb(n - c1, r1 - a) / math.comb(n, r1)
    return min(1.0, sum(p for p in pmf if p <= p0 * (1 + 1e-9)))


def mcnemar(b: int, c: int) -> float:
    """p eksak dua sisi McNemar (binomial) dari pasangan diskordan."""
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def evaluate(gt: dict, boxes: dict, threshold: float = 0.5) -> tuple[int, int, int]:
    tp = fp = fn = 0
    for key, truth in gt.items():
        m = match_greedy(truth, boxes[key], threshold)
        tp, fp, fn = tp + m.true_positive, fp + m.false_positive, fn + m.false_negative
    return tp, fp, fn


def pose_features(points: np.ndarray) -> tuple[float, float]:
    """(rasio asimetri a, posisi vertikal hidung b) setelah garis mata diluruskan."""
    left_eye, right_eye = points[0], points[1]
    angle = math.atan2(right_eye[1] - left_eye[1], right_eye[0] - left_eye[0])
    rot = np.array([[math.cos(-angle), -math.sin(-angle)], [math.sin(-angle), math.cos(-angle)]])
    le, re_, nose, ml, mr = (points - left_eye) @ rot.T
    dl, dr = nose[0] - le[0], re_[0] - nose[0]
    eye_y, mouth_y = (le[1] + re_[1]) / 2, (ml[1] + mr[1]) / 2
    return (dl - dr) / (dl + dr), (nose[1] - eye_y) / (mouth_y - eye_y)


def pose_category(a: float, b: float, side: float = YAW_SIDE, oblique: float = YAW_OBLIQUE,
                  up: float = PITCH_UP) -> str:
    if abs(a) >= side:
        return "samping"
    if abs(a) >= oblique:
        return "serong"
    return "mendongak" if b < up else "frontal"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--waktu-1thread", action="store_true", help="ukur juga waktu dengan OpenCV berurutan")
    args = parser.parse_args()

    cfg = load_config(Path("configs/experiment.yaml"))
    paths = cfg.paths
    subjects = read_subjects(paths.subjects)
    report = E.load_folder(FOLDER, load_annotations(folder_annotations_path(paths, FOLDER)), subjects)
    photos = [p for p in report.photos if not p.key.upper().startswith(EXCLUDED)]
    keys = {p.key for p in photos}
    operating = {n: {r.key: r for r in E.load_records(E.cache_path(paths.results, n, "operating"), report.photos)
                     if r.key in keys} for n in ("haar", "yolo_n")}
    gt = {p.key: p.gt for p in photos}
    images = {p.key: E.read_image(p) for p in photos}
    out = paths.results / "paper_188"
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(photos)} foto")

    # 1–2. arah hadap dan ukuran relatif
    rows = []
    with build_detector("yolo_n", cfg) as yolo:
        for p in photos:
            result = yolo.detect(images[p.key])
            j = max(range(len(result.boxes)), key=lambda j: iou(p.gt[0], result.boxes[j]))
            a, b = pose_features(np.asarray(result.info["keypoints"][j], dtype=float))
            rows.append({"foto": p.key, "subjek": p.subject, "yaw_a": a, "pitch_b": b,
                         "kategori": pose_category(a, b), "ukuran_relatif": p.gt[0][3] / images[p.key].shape[0],
                         **{f"{n}_tp": match_greedy(p.gt, operating[n][p.key].boxes, 0.5).true_positive
                            for n in operating}})
    faces = pd.DataFrame(rows)
    faces.to_csv(out / "pose_kategori.csv", index=False)
    faces["ukuran"] = pd.cut(faces.ukuran_relatif, SIZE_BINS, right=False)
    for column in ("kategori", "ukuran"):
        for group, part in faces.groupby(column, observed=True):
            print(f"{column} {group}: n={len(part)} recall Haar {ci(int(part.haar_tp.sum()), len(part))} "
                  f"YOLO {int(part.yolo_n_tp.sum())}/{len(part)}")
    front, side = faces[faces.kategori == "frontal"], faces[faces.kategori == "samping"]
    p = fisher_exact(int(front.haar_tp.sum()), int(len(front) - front.haar_tp.sum()),
                     int(side.haar_tp.sum()), int(len(side) - side.haar_tp.sum()))
    print(f"frontal vs samping (Fisher) p = {p:.2e}")
    for side_t, oblique_t, up_t in [(0.40, 0.10, 0.45), (0.50, 0.20, 0.45), (0.45, 0.15, 0.40), (0.45, 0.15, 0.50)]:
        cats = faces.apply(lambda r: pose_category(r.yaw_a, r.pitch_b, side_t, oblique_t, up_t), axis=1)
        print("ambang", (oblique_t, side_t, up_t),
              {c: round(float(faces.haar_tp[cats == c].mean()), 2) for c in sorted(cats.unique())})
    print(pd.crosstab(faces.subjek, faces.kategori, values=faces.haar_tp, aggfunc="mean").round(2))

    # 3. konvensi kotak
    for threshold in (0.3, 0.4, 0.5, 0.75):
        for name in operating:
            tp, fp, fn = evaluate(gt, {k: r.boxes for k, r in operating[name].items()}, threshold)
            print(f"IoU {threshold} {name}: TP {tp} FP {fp} FN {fn} F1 {prf(tp, fp, fn)[2]:.3f}")
    for name in operating:
        tp = 0
        for key, truth in gt.items():
            x, y, w, h = truth[0]
            tp += any(x <= bx + bw / 2 <= x + w and y <= by + bh / 2 <= y + h for bx, by, bw, bh in operating[name][key].boxes)
        fp = sum(len(r.boxes) for r in operating[name].values()) - tp
        print(f"titik pusat {name}: TP {tp} F1 {prf(tp, fp, len(gt) - tp)[2]:.3f}")
    aspect = np.array([t[0][2] / t[0][3] for t in gt.values()])
    r = np.minimum(aspect, 1 / aspect)
    bound = np.sqrt(r) / (2 - np.sqrt(r))
    print(f"aspek manual median {np.median(aspect):.3f}; IoU maks kotak persegi median {np.median(bound):.3f}, "
          f"< 0,75 pada {np.mean(bound < 0.75):.0%} wajah")
    for name in operating:
        ratios = []
        for key, truth in gt.items():
            g = truth[0]
            for _, j, _ in match_greedy(truth, operating[name][key].boxes, 0.5).pairs:
                b = operating[name][key].boxes[j]
                ratios.append((b[2] / g[2], b[3] / g[3], (b[1] + b[3]) < (g[1] + g[3])))
        ratios = np.array(ratios)
        print(f"{name}: lebar {np.median(ratios[:, 0]):.2f}× tinggi {np.median(ratios[:, 1]):.2f}× manual; "
              f"tepi bawah di atas dagu {ratios[:, 2].mean():.0%}")

    # 4. sapuan minNeighbors dan AP skor jumlah tetangga
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    gray = {k: cv2.equalizeHist(cv2.cvtColor(v, cv2.COLOR_BGR2GRAY)) for k, v in images.items()}

    def haar(image_gray: np.ndarray, neighbors: int) -> list[tuple[int, ...]]:
        found = cascade.detectMultiScale(image_gray, scaleFactor=1.1, minNeighbors=neighbors, minSize=(30, 30),
                                         flags=cv2.CASCADE_SCALE_IMAGE)
        return [tuple(int(v) for v in box) for box in found]

    sweep = []
    for neighbors in range(11):
        tp, fp, fn = evaluate(gt, {k: haar(gray[k], neighbors) for k in gt})
        sweep.append({"minNeighbors": neighbors, "TP": tp, "FP": fp, "FN": fn,
                      **dict(zip(("precision", "recall", "f1"), prf(tp, fp, fn)))})
    sweep = pd.DataFrame(sweep)
    sweep.to_csv(out / "haar_sweep_minneighbors.csv", index=False)
    print(sweep.round(3).to_string(index=False))
    scored = []
    for key in gt:
        found, counts = cascade.detectMultiScale2(gray[key], scaleFactor=1.1, minNeighbors=1, minSize=(30, 30),
                                                  flags=cv2.CASCADE_SCALE_IMAGE)
        boxes = [tuple(int(v) for v in box) for box in found]
        scored.append(score_image(key, key[:3], gt[key], boxes, [float(c) for c in np.ravel(counts)], 0.5))
    curve = pool(scored)
    print(f"AP Haar skor jumlah tetangga: {curve.ap:.3f} (recall maks {curve.recall[-1]:.3f})")

    # 5. akurasi per resolusi
    with build_detector("yolo_n", cfg) as yolo:
        for long_side in (640, 1280, 1920, None):
            for name in ("haar", "yolo_n"):
                boxes = {}
                for key in gt:
                    image = resize_long_side(images[key], long_side)
                    scale = image.shape[1] / images[key].shape[1]
                    found = (haar(cv2.equalizeHist(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)), 5) if name == "haar"
                             else yolo.detect(image).boxes)
                    boxes[key] = [tuple(v / scale for v in box) for box in found]
                tp, fp, fn = evaluate(gt, boxes)
                p_, r_, f_ = prf(tp, fp, fn)
                print(f"{long_side or 'asli'} {name}: TP {tp} FP {fp} FN {fn} P {p_:.3f} R {r_:.3f} F1 {f_:.3f}")

    # 6. LBPH
    size = cfg.recognition.face_size
    split = E.split_photos(photos, consenting_subjects(subjects), cfg.experiments.e9.train_fraction, cfg.seed)
    train = [p for p in photos if split.get(p.key) == E.TRAIN]
    test = [p for p in photos if split.get(p.key) == E.TEST]

    def manual(p):
        return face_patch(images[p.key], p.gt[0], size)

    def oracle(name):
        def pick(p):
            box = E.best_match(p.gt[0], operating[name][p.key].boxes, cfg.evaluation.iou_primary)
            return None if box is None else face_patch(images[p.key], box, size)
        return pick

    def largest(name):
        def pick(p):
            boxes = operating[name][p.key].boxes
            return face_patch(images[p.key], max(boxes, key=lambda b: b[2] * b[3]), size) if boxes else None
        return pick

    def run(gallery, probe):
        items = [(gallery(p), p.subject) for p in train]
        items = [(patch, label) for patch, label in items if patch is not None]
        recognizer = LBPHRecognizer(cfg.recognition)
        recognizer.train([patch for patch, _ in items], [label for _, label in items])
        hits = {}
        for p in test:
            patch = probe(p)
            hits[p.key] = patch is not None and recognizer.predict(patch).nearest == p.subject
        return len(items), hits

    _, reference = run(manual, manual)
    rows = []
    for label, gallery, probe in [("manual", manual, manual),
                                  ("haar oracle", oracle("haar"), oracle("haar")),
                                  ("haar galeri manual + terbesar", manual, largest("haar")),
                                  ("yolo_n oracle", oracle("yolo_n"), oracle("yolo_n")),
                                  ("yolo_n galeri manual + terbesar", manual, largest("yolo_n"))]:
        size_gallery, hits = run(gallery, probe)
        b = sum(reference[k] and not hits[k] for k in hits)
        c = sum(hits[k] and not reference[k] for k in hits)
        rows.append({"skenario": label, "galeri": size_gallery, "benar": sum(hits.values()), "uji": len(hits),
                     "akurasi": ci(sum(hits.values()), len(hits)), "b": b, "c": c, "p_mcnemar": mcnemar(b, c)})
    lbph = pd.DataFrame(rows)
    lbph.to_csv(out / "lbph_skenario.csv", index=False)
    print(lbph.to_string(index=False))

    # 7. waktu satu thread
    if args.waktu_1thread:
        cv2.setNumThreads(0)  # backend GCD di macOS: 0 = berurutan
        times = measure_times(cfg, photos, ["haar", "yolo_n"], long_sides=(None, 640))
        times.to_csv(out / "waktu_1thread.csv", index=False)
        for (name, resolution), part in times.groupby(["detektor", "resolusi"], sort=False):
            print(f"1 thread {name} {resolution}: median {part.ms.median():.1f} ms, p90 {part.ms.quantile(0.9):.1f} ms")


if __name__ == "__main__":
    main()
