"""E10 — segmentasi warna kulit sebagai praproses deteksi wajah (PRD §12.2 butir 21–26).

Hipotesis: segmentasi kulit menekan false positive Haar Cascade akibat latar, tetapi bisa
menurunkan recall pada cahaya redup atau wajah berbayang.

Varian (semua pada 188 foto E9, IoU 0,5, protokol metrik E9):

- `haar`, `yolo_n`         — pembanding tanpa segmentasi.
- `haar_segA`             — pra-pencarian: Haar hanya di dalam kotak blob kulit.
- `haar_segB`, `yolo_n_segB` — pasca-filter: kotak dengan proporsi kulit < 0,4 dibuang.

Deteksi varian B diperoleh dengan menyaring deteksi detektor dasar (titik operasi dan run AP)
memakai mask kulit — hasilnya identik dengan menjalankan `SkinPostFilterDetector`, karena kedua
detektor dasar deterministik. Varian A harus dijalankan ulang karena Haar melihat potongan citra.
Waktu proses diukur terpisah untuk kelima varian dengan detektor pembungkus yang sebenarnya.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import cv2
import numpy as np
import pandas as pd

from pcdface.boxes import Box
from pcdface.config import Config
from pcdface.detection.base import Detector
from pcdface.detection.registry import build_detector
from pcdface.detection.skin_seg import VARIANTS, build_skin_detector, keep_skin_boxes, segment_skin, skin_fraction, skin_regions
from pcdface.evaluation.average_precision import pool, score_image
from pcdface.evaluation.matching import match_greedy
from pcdface.evaluation.stats import mcnemar_exact, wilson
from pcdface.experiments import e9_folder
from pcdface.experiments.common import Record
from pcdface.reporting.tables import write_table

BASES = ("haar", "yolo_n")
ORDER = ("haar", "haar_segA", "haar_segB", "yolo_n", "yolo_n_segB")
COMPARISONS = (("haar", "haar_segA"), ("haar", "haar_segB"), ("yolo_n", "yolo_n_segB"))
CACHE_DIR = "deteksi"
LABEL = {
    "haar": "Haar", "haar_segA": "Haar + seg A (pra-pencarian)", "haar_segB": "Haar + seg B (pasca-filter)",
    "yolo_n": "YOLOv8n-face", "yolo_n_segB": "YOLOv8n-face + seg B",
}
SHORT = {"haar": "Haar", "haar_segA": "Haar\n+ seg A", "haar_segB": "Haar\n+ seg B", "yolo_n": "YOLOv8n-face",
         "yolo_n_segB": "YOLOv8n-face\n+ seg B"}
COLOR = {"haar": "#2a78d6", "haar_segA": "#4a3aa7", "haar_segB": "#e87ba4", "yolo_n": "#eda100",
         "yolo_n_segB": "#008300"}


# ---------------------------------------------------------------------------
# Data dan deteksi
# ---------------------------------------------------------------------------
def select_photos(photos: Sequence[e9_folder.FolderPhoto], exclude: Sequence[str]) -> list[e9_folder.FolderPhoto]:
    """Foto E9 tanpa yang dikeluarkan config (cocok tanpa memedulikan ekstensi dan huruf besar/kecil)."""
    stems = {e.rsplit(".", 1)[0].upper() for e in exclude}
    return [p for p in photos if p.key.rsplit(".", 1)[0].upper() not in stems]


def detect_with(detector: Detector, photos: Sequence[e9_folder.FolderPhoto], name: str, mode: str,
                log: Callable[[str], None]) -> list[Record]:
    """Seperti `e9_folder.detect_photos`, tetapi untuk detektor apa pun (termasuk pembungkus segmentasi)."""
    records = []
    for index, photo in enumerate(photos):
        image = e9_folder.read_image(photo)
        if index == 0:
            detector.detect(image)                 # pemanasan: waktu inisialisasi tidak dicatat
        result = detector.detect(image)
        records.append(Record(
            key=photo.key, group=photo.subject, set="folder", gt=list(photo.gt), boxes=list(result.boxes),
            scores=list(result.scores) if result.scores is not None else None, elapsed_ms=result.elapsed_ms,
            width=image.shape[1], height=image.shape[0], labels={"detektor": name, "mode": mode},
        ))
        if (index + 1) % 50 == 0:
            log(f"{name} ({mode}): {index + 1}/{len(photos)} foto")
    return records


def cached_records(out_dir: Path, name: str, mode: str, photos: Sequence[e9_folder.FolderPhoto],
                   make: Callable[[], Detector], log: Callable[[str], None]) -> list[Record]:
    """Deteksi dari cache `out_dir/deteksi/` bila lengkap; bila tidak, jalankan lalu simpan."""
    path = out_dir / CACHE_DIR / f"{name}_{mode}.jsonl"
    records = e9_folder.load_records(path, photos)
    if records is None:
        log(f"deteksi {name} ({mode}) pada {len(photos)} foto")
        with make() as detector:
            records = detect_with(detector, photos, name, mode, log)
        e9_folder.save_records(path, records)
    return records


@dataclass
class PhotoSkin:
    """Hasil segmentasi satu foto yang dibutuhkan analisis (mask penuh tidak disimpan agar hemat memori)."""

    gt_fraction: list[float]                  # proporsi kulit tiap kotak manual
    fractions: dict[tuple[str, str], list[float]]   # (detektor dasar, mode) → proporsi kulit tiap kotak
    regions: list[Box]                        # kotak pencarian varian A
    face_luma: list[float]                    # rata-rata Y (kecerahan) di dalam tiap kotak manual
    skin_ratio: float                         # proporsi piksel foto yang dianggap kulit
    search_ratio: float                       # luas kotak pencarian A ÷ luas foto


def measure_skin(cfg: Config, photos: Sequence[e9_folder.FolderPhoto],
                 base: dict[tuple[str, str], list[Record]]) -> dict[str, PhotoSkin]:
    params = cfg.skin_segmentation
    by_key = {k: {r.key: r for r in records} for k, records in base.items()}
    out = {}
    for photo in photos:
        image = e9_folder.read_image(photo)
        mask = segment_skin(image, params).final
        luma = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)[:, :, 0]
        regions = skin_regions(mask, params.roi_margin)
        out[photo.key] = PhotoSkin(
            gt_fraction=[skin_fraction(mask, g) for g in photo.gt],
            fractions={k: [skin_fraction(mask, b) for b in by_key[k][photo.key].boxes] for k in base},
            regions=regions,
            face_luma=[float(luma[y:y + h, x:x + w].mean()) for x, y, w, h in photo.gt],
            skin_ratio=float(np.count_nonzero(mask)) / mask.size,
            search_ratio=sum(w * h for _, _, w, h in regions) / mask.size,
        )
    return out


def post_filter(records: Sequence[Record], skin: dict[str, PhotoSkin], base: str, mode: str, name: str,
                threshold: float) -> list[Record]:
    """Varian B dari deteksi detektor dasar: buang kotak dengan proporsi kulit < ambang."""
    out = []
    for r in records:
        fractions = skin[r.key].fractions[(base, mode)]
        keep = [i for i, f in enumerate(fractions) if f >= threshold]
        out.append(dataclasses.replace(
            r, boxes=[r.boxes[i] for i in keep], scores=[r.scores[i] for i in keep] if r.scores is not None else None,
            labels={**r.labels, "detektor": name}))
    return out


# ---------------------------------------------------------------------------
# Metrik
# ---------------------------------------------------------------------------
@dataclass
class Outcome:
    """Hasil pencocokan titik operasi per foto (IoU ≥ 0,5)."""

    tp: int
    fp: int
    fn: int
    hits: list[bool]          # per kotak manual: terdeteksi?
    ious: list[float]         # IoU pasangan TP
    fp_boxes: list[Box]


def outcomes(records: Sequence[Record], iou: float) -> dict[str, Outcome]:
    out = {}
    for r in records:
        m = match_greedy(r.gt, r.boxes, iou)
        fp_boxes = [b for b, used in zip(r.boxes, m.pred_matched) if not used]
        out[r.key] = Outcome(m.true_positive, m.false_positive, m.false_negative, list(m.gt_matched),
                             list(m.matched_ious), fp_boxes)
    return out


def counts_row(outs: Sequence[Outcome], level: float) -> dict[str, object]:
    tp, fp, fn = (sum(getattr(o, k) for o in outs) for k in ("tp", "fp", "fn"))
    p, r = wilson(tp, tp + fp, level), wilson(tp, tp + fn, level)
    ious = [v for o in outs for v in o.ious]
    return {"TP": tp, "FP": fp, "FN": fn, "precision": p.value, "precision_low": p.low, "precision_high": p.high,
            "recall": r.value, "recall_low": r.low, "recall_high": r.high,
            "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else math.nan,
            "rerata_iou": float(np.mean(ious)) if ious else math.nan,
            "foto_dengan_fp": sum(o.fp > 0 for o in outs)}


def average_precision(records: Sequence[Record], iou: float) -> tuple[float, np.ndarray, np.ndarray]:
    curve = pool([score_image(r.key, r.group, r.gt, r.boxes, r.scores or [], iou) for r in records])
    return curve.ap, curve.recall, curve.precision


def mcnemar_rows(results: dict[str, dict[str, Outcome]]) -> list[dict[str, object]]:
    rows = []
    for a, b in COMPARISONS:
        ra, rb = results[a], results[b]
        face_b = sum(ha and not hb for k in ra for ha, hb in zip(ra[k].hits, rb[k].hits))
        face_c = sum(hb and not ha for k in ra for ha, hb in zip(ra[k].hits, rb[k].hits))
        fp_b = sum(ra[k].fp > 0 and rb[k].fp == 0 for k in ra)     # FP hilang di varian
        fp_c = sum(ra[k].fp == 0 and rb[k].fp > 0 for k in ra)     # FP muncul di varian
        rows.append({"pembanding": a, "varian": b, "uji": "per wajah (terdeteksi)",
                     "hanya_pembanding": face_b, "hanya_varian": face_c, "p_mcnemar": mcnemar_exact(face_b, face_c)})
        rows.append({"pembanding": a, "varian": b, "uji": "per foto (punya FP)",
                     "hanya_pembanding": fp_b, "hanya_varian": fp_c, "p_mcnemar": mcnemar_exact(fp_b, fp_c)})
    return rows


def lost_faces(results: dict[str, dict[str, Outcome]], records: dict[str, list[Record]],
               skin: dict[str, PhotoSkin], cfg: Config) -> list[dict[str, object]]:
    """Wajah yang terdeteksi pembanding tetapi hilang di varian, beserta dugaan penyebabnya."""
    threshold = cfg.skin_segmentation.skin_fraction
    iou = cfg.evaluation.iou_primary
    rows = []
    for a, b in COMPARISONS:
        base_records = {r.key: r for r in records[a]}
        for key, outcome in results[a].items():
            for i, (hit_a, hit_b) in enumerate(zip(outcome.hits, results[b][key].hits)):
                if not hit_a or hit_b:
                    continue
                gt = base_records[key].gt[i]
                m = match_greedy([gt], base_records[key].boxes, iou)
                box = base_records[key].boxes[m.pairs[0][1]]
                det_fraction = skin[key].fractions[(VARIANTS[b][0], "operating")][m.pairs[0][1]]
                if VARIANTS[b][1] == "post":
                    reason = f"kotak deteksi berkulit {det_fraction:.2f} < {threshold:g}"
                else:
                    cx, cy = gt[0] + gt[2] / 2, gt[1] + gt[3] / 2
                    inside = any(x <= cx <= x + w and y <= cy <= y + h for x, y, w, h in skin[key].regions)
                    reason = "Haar gagal di dalam potongan" if inside else "pusat wajah di luar blob kulit"
                rows.append({"varian": b, "foto": key, "subjek": key.split("/", 1)[0], "alasan": reason,
                             "kulit_kotak_manual": skin[key].gt_fraction[i], "kulit_kotak_deteksi": det_fraction,
                             "kecerahan_wajah_Y": skin[key].face_luma[i], "kotak_deteksi": list(box)})
    return rows


def fp_location_rows(results: dict[str, dict[str, Outcome]], records: dict[str, list[Record]],
                     skin: dict[str, PhotoSkin], cfg: Config) -> list[dict[str, object]]:
    """Diagnostik mekanisme: FP pembanding jatuh di dalam wajah atau di latar, dan berapa yang dibuang B."""
    threshold = cfg.skin_segmentation.skin_fraction
    rows = []
    for base in BASES:
        gts = {r.key: r.gt for r in records[base]}
        boxes = {r.key: r.boxes for r in records[base]}
        inside = outside = removed_in = removed_out = 0
        out_fractions = []
        for key, outcome in results[base].items():
            fractions = dict(zip(map(tuple, boxes[key]), skin[key].fractions[(base, "operating")]))
            for fp in outcome.fp_boxes:
                cx, cy = fp[0] + fp[2] / 2, fp[1] + fp[3] / 2
                in_face = any(x <= cx <= x + w and y <= cy <= y + h for x, y, w, h in gts[key])
                dropped = fractions[tuple(fp)] < threshold
                if in_face:
                    inside, removed_in = inside + 1, removed_in + dropped
                else:
                    outside, removed_out = outside + 1, removed_out + dropped
                    out_fractions.append(fractions[tuple(fp)])
        rows.append({"detektor": base, "fp_total": inside + outside, "fp_di_dalam_wajah": inside,
                     "fp_di_latar": outside, "dibuang_B_di_dalam_wajah": removed_in, "dibuang_B_di_latar": removed_out,
                     "median_kulit_fp_latar": float(np.median(out_fractions)) if out_fractions else math.nan})
    return rows


# ---------------------------------------------------------------------------
# Waktu
# ---------------------------------------------------------------------------
def make_detector(cfg: Config, name: str, mode: str = "operating", synthetic: bool = False,
                  threshold: float | None = None) -> Detector:
    if name in VARIANTS:
        return build_skin_detector(name, cfg, mode=mode, synthetic=synthetic, threshold=threshold)
    return build_detector(name, cfg, mode=mode, synthetic=synthetic)


def measure_times(cfg: Config, photos: Sequence[e9_folder.FolderPhoto], synthetic: bool,
                  log: Callable[[str], None]) -> pd.DataFrame:
    """Median per foto dari `timing_repeats` ulangan setelah `timing_warmup` pemanasan (protokol E9)."""
    warmup, repeats = cfg.experiments.e9.timing_warmup, cfg.experiments.e9.timing_repeats
    rows = []
    for name in ORDER:
        with make_detector(cfg, name, synthetic=synthetic) as detector:
            for photo in photos:
                image = e9_folder.read_image(photo)
                for _ in range(warmup):
                    detector.detect(image)
                times = [detector.detect(image).elapsed_ms for _ in range(repeats)]
                rows.append({"varian": name, "foto": photo.key, "ms": float(np.median(times))})
        log(f"waktu {name} selesai")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Grafik dan contoh visual
# ---------------------------------------------------------------------------
def _plots():
    from pcdface.reporting import plots

    plots._setup()
    return plots


def plot_metrics(summary: pd.DataFrame, out: Path) -> list[Path]:
    plots = _plots()
    import matplotlib.pyplot as plt

    metrics = [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1-score")]
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    x = np.arange(len(metrics), dtype=float)
    width = 0.8 / len(summary)
    for i, row in enumerate(summary.itertuples()):
        offset = x + (i - (len(summary) - 1) / 2) * width
        values = np.array([getattr(row, m) for m, _ in metrics], dtype=float)
        low = np.array([getattr(row, "precision_low"), getattr(row, "recall_low"), np.nan])
        high = np.array([getattr(row, "precision_high"), getattr(row, "recall_high"), np.nan])
        ax.bar(offset, values, width * 0.9, color=COLOR[row.varian], label=LABEL[row.varian])
        has = ~np.isnan(low)
        ax.errorbar(offset[has], values[has], yerr=[values[has] - low[has], high[has] - values[has]], fmt="none",
                    ecolor=plots.INK_2, elinewidth=0.9, capsize=2.5)
        for xi, v, top in zip(offset, values, np.where(has, high, values)):
            ax.annotate(f"{v:.2f}".replace(".", ","), (xi, top), xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7, color=plots.INK)
    ax.set_xticks(x, [label for _, label in metrics])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Nilai (0–1)")
    ax.yaxis.set_major_formatter(plots._comma(1))
    ax.grid(axis="x", visible=False)
    ax.set_title("E10 — Kinerja deteksi dengan dan tanpa segmentasi kulit (IoU ≥ 0,5)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.text(0.01, -0.12, "Galat: Wilson 95% (precision dan recall). F1 tanpa interval.", fontsize=7.5,
             color=plots.MUTED)
    return plots._save(fig, out, "grafik_e10_metrik")


def plot_times(times: pd.DataFrame, out: Path) -> list[Path]:
    plots = _plots()
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 3.8))
    names = [n for n in ORDER if n in set(times.varian)]
    med = np.array([times[times.varian == n].ms.median() for n in names])
    p90 = np.array([times[times.varian == n].ms.quantile(0.9) for n in names])
    ax.bar(range(len(names)), med, 0.6, color=[COLOR[n] for n in names])
    ax.errorbar(range(len(names)), med, yerr=[np.zeros_like(med), p90 - med], fmt="none", ecolor=plots.INK_2,
                elinewidth=0.9, capsize=3)
    for i, (m, top) in enumerate(zip(med, p90)):
        ax.annotate(f"{m:.1f} ms".replace(".", ","), (i, top), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8, color=plots.INK)
    ax.set_xticks(range(len(names)), [SHORT[n] for n in names], fontsize=8)
    ax.set_ylabel("Waktu per foto (ms)")
    ax.grid(axis="x", visible=False)
    ax.set_title("E10 — Waktu proses per foto (median, galat sampai persentil ke-90)")
    fig.text(0.01, -0.06, "1 pemanasan + 5 ulangan per foto, resolusi asli, CPU. Waktu varian termasuk segmentasi.",
             fontsize=7.5, color=plots.MUTED)
    return plots._save(fig, out, "grafik_e10_waktu")


def plot_sensitivity(sens: pd.DataFrame, chosen: float, out: Path) -> list[Path]:
    plots = _plots()
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    for ax, base in zip(axes, BASES):
        part = sens[sens.detektor == base].sort_values("ambang")
        for metric, style in (("precision", "-o"), ("recall", "--s"), ("f1", ":^")):
            ax.plot(part.ambang, part[metric], style, color=COLOR[base] if metric != "recall" else plots.INK_2,
                    label=metric.replace("f1", "F1-score").capitalize() if metric != "f1" else "F1-score")
        ax.axvline(chosen, color=plots.MUTED, lw=1, ls="--")
        ax.annotate("ambang utama", (chosen, 0.02), xytext=(3, 0), textcoords="offset points", fontsize=7.5,
                    color=plots.MUTED)
        ax.set_title(f"{LABEL[base]} + seg B")
        ax.set_xticks(sorted(part.ambang.unique()))
        ax.legend(loc="lower left")
        ax.set_xlabel("Ambang proporsi kulit")
        ax.xaxis.set_major_formatter(plots._comma(1))
        ax.yaxis.set_major_formatter(plots._comma(1))
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Nilai (0–1)")
    fig.suptitle("E10 — Sensitivitas ambang proporsi kulit (EKSPLORASI, bukan hasil utama)", fontsize=10.5)
    fig.text(0.01, -0.04, "Ambang dipilih pada data yang sama; hanya ambang 0,4 yang ditetapkan sebelum melihat hasil.",
             fontsize=7.5, color=plots.MUTED)
    return plots._save(fig, out, "grafik_e10_sensitivitas")


def _draw(canvas: np.ndarray, boxes: Sequence[Box], color: tuple[int, int, int], thickness: int) -> None:
    for x, y, w, h in boxes:
        cv2.rectangle(canvas, (int(x), int(y)), (int(x + w), int(y + h)), color, thickness)


def example_panel(photo: e9_folder.FolderPhoto, cfg: Config, boxes: dict[str, Sequence[Box]], title: str,
                  height: int = 360) -> np.ndarray:
    """[foto (wajah diburamkan) + kotak] | [mask kulit + kotak pencarian A]. Hijau = manual."""
    from pcdface.reporting.report import blur_faces

    image = e9_folder.read_image(photo)
    stages = segment_skin(image, cfg.skin_segmentation)
    left = blur_faces(image, list(photo.gt), margin=0.35)
    thick = max(3, image.shape[1] // 200)
    _draw(left, photo.gt, (0, 190, 0), thick)
    palette = {"haar": (214, 120, 42), "haar_segA": (167, 58, 74), "haar_segB": (164, 123, 232),
               "yolo_n": (0, 161, 237), "yolo_n_segB": (0, 131, 0)}
    for name, b in boxes.items():
        _draw(left, b, palette.get(name, (255, 255, 255)), thick)
    right = cv2.cvtColor(stages.final, cv2.COLOR_GRAY2BGR)
    _draw(right, skin_regions(stages.final, cfg.skin_segmentation.roi_margin), (0, 140, 255), thick * 2)
    scale = height / image.shape[0]
    panels = [cv2.resize(p, (int(p.shape[1] * scale), height), interpolation=cv2.INTER_AREA) for p in (left, right)]
    row = np.hstack([panels[0], np.full((height, 8, 3), 255, np.uint8), panels[1]])
    row = np.hstack([row, np.full((height, max(0, 620 - row.shape[1]), 3), 255, np.uint8)])
    lines = title.split("\n")
    banner = np.full((10 + 22 * len(lines), row.shape[1], 3), 255, np.uint8)
    for i, line in enumerate(lines):
        cv2.putText(banner, line, (8, 24 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
    return np.vstack([banner, row])


# ---------------------------------------------------------------------------
# Jalankan
# ---------------------------------------------------------------------------
def run(cfg: Config, photos: Sequence[e9_folder.FolderPhoto], out: Path, synthetic: bool = False,
        timing: bool = True, plots: bool = True, log: Callable[[str], None] = print) -> dict[str, object]:
    params = cfg.skin_segmentation
    iou, level = cfg.evaluation.iou_primary, cfg.stats.ci_level
    out.mkdir(parents=True, exist_ok=True)

    # 1. Deteksi: pembanding (titik operasi + run AP) dan varian A
    base = {(n, m): cached_records(out, n, m, photos, lambda n=n, m=m: make_detector(cfg, n, m, synthetic), log)
            for n in BASES for m in e9_folder.MODES}
    seg_a = {m: cached_records(out, "haar_segA", m, photos, lambda m=m: make_detector(cfg, "haar_segA", m, synthetic),
                               log) for m in e9_folder.MODES}

    # 2. Mask kulit per foto → varian B dari deteksi pembanding
    log("segmentasi kulit pada semua foto")
    skin = measure_skin(cfg, photos, base)
    records = {"haar": base[("haar", "operating")], "haar_segA": seg_a["operating"],
               "yolo_n": base[("yolo_n", "operating")]}
    ap_records = {"haar": base[("haar", "ap")], "haar_segA": seg_a["ap"], "yolo_n": base[("yolo_n", "ap")]}
    for variant in ("haar_segB", "yolo_n_segB"):
        source = VARIANTS[variant][0]
        records[variant] = post_filter(base[(source, "operating")], skin, source, "operating", variant,
                                       params.skin_fraction)
        ap_records[variant] = post_filter(base[(source, "ap")], skin, source, "ap", variant, params.skin_fraction)
    results = {n: outcomes(records[n], iou) for n in ORDER}

    # 3. Waktu
    times = measure_times(cfg, photos, synthetic, log) if timing else pd.DataFrame(columns=["varian", "foto", "ms"])
    if timing:
        times.to_csv(out / "e10_waktu_per_foto.csv", index=False)

    # 4. Tabel utama
    rows = []
    for name in ORDER:
        row = {"varian": name, "keterangan": LABEL[name], "foto": len(photos)}
        row.update(counts_row(list(results[name].values()), level))
        row["ap"] = average_precision(ap_records[name], iou)[0]
        part = times[times.varian == name].ms
        row["median_ms"] = float(part.median()) if len(part) else math.nan
        row["p90_ms"] = float(part.quantile(0.9)) if len(part) else math.nan
        rows.append(row)
    summary = pd.DataFrame(rows)
    write_table(summary, out, "e10_ringkasan", "E10 — Kinerja deteksi dengan dan tanpa segmentasi kulit (IoU ≥ 0,5)",
                "Precision dan recall: Wilson 95%. F1 dan AP tanpa interval. AP: run ambang rendah (PRD §8.2) yang "
                "disaring/dicari dengan aturan varian yang sama; AP Haar memakai skor levelWeights. "
                "Waktu: median per foto, 1 pemanasan + 5 ulangan, termasuk segmentasi.")
    mcnemar = pd.DataFrame(mcnemar_rows(results))
    write_table(mcnemar, out, "e10_mcnemar", "E10 — Uji McNemar eksak berpasangan",
                "Per wajah: hanya_pembanding = wajah yang hilang di varian; hanya_varian = wajah yang baru terdeteksi. "
                "Per foto: hanya_pembanding = foto yang FP-nya hilang di varian; hanya_varian = foto yang FP-nya muncul.")

    per_subject = []
    for name in ORDER:
        for subject in sorted({p.subject for p in photos}):
            outs = [results[name][p.key] for p in photos if p.subject == subject]
            per_subject.append({"varian": name, "subjek": subject, **counts_row(outs, level)})
    write_table(pd.DataFrame(per_subject), out, "e10_per_subjek", "E10 — Kinerja per subjek (Wilson 95%)")

    lost = pd.DataFrame(lost_faces(results, records, skin, cfg))
    write_table(lost, out, "e10_wajah_hilang", "E10 — Wajah yang terdeteksi pembanding tetapi hilang di varian",
                "kulit_kotak_manual = proporsi piksel kulit di kotak manual; kecerahan_wajah_Y = rata-rata Y (0–255) "
                "di kotak manual.")

    fp_location = pd.DataFrame(fp_location_rows(results, records, skin, cfg))
    write_table(fp_location, out, "e10_lokasi_fp", "E10 — Letak false positive pembanding (diagnostik mekanisme)",
                "Di dalam wajah = titik pusat kotak FP berada di dalam kotak manual. Kolom dibuang_B = FP yang "
                f"dibuang varian B (proporsi kulit < {params.skin_fraction:g}).")

    gt_skin = pd.DataFrame([{"foto": p.key, "subjek": p.subject, "kulit_kotak_manual": skin[p.key].gt_fraction[i],
                             "kecerahan_wajah_Y": skin[p.key].face_luma[i]}
                            for p in photos for i in range(len(p.gt))])
    gt_skin.to_csv(out / "e10_kulit_wajah_per_foto.csv", index=False)
    skin_summary = gt_skin.groupby("subjek").agg(
        wajah=("foto", "size"), median_kulit=("kulit_kotak_manual", "median"),
        wajah_kulit_di_bawah_ambang=("kulit_kotak_manual", lambda v: int((v < params.skin_fraction).sum())),
        median_kecerahan_Y=("kecerahan_wajah_Y", "median")).reset_index()
    write_table(skin_summary, out, "e10_kulit_wajah", "E10 — Proporsi piksel kulit di dalam kotak manual per subjek",
                "Menunjukkan seberapa baik mask kulit menutupi wajah sebenarnya, terlepas dari detektor.")

    mask_rows = pd.DataFrame([{"foto": p.key, "subjek": p.subject, "proporsi_kulit_foto": skin[p.key].skin_ratio,
                               "luas_pencarian_A": skin[p.key].search_ratio, "kotak_pencarian_A": len(skin[p.key].regions)}
                              for p in photos])
    mask_rows.to_csv(out / "e10_mask_per_foto.csv", index=False)
    mask_summary = mask_rows.groupby("subjek").agg(
        foto=("foto", "size"), median_proporsi_kulit_foto=("proporsi_kulit_foto", "median"),
        median_luas_pencarian_A=("luas_pencarian_A", "median"),
        foto_pencarian_A_90persen=("luas_pencarian_A", lambda v: int((v >= 0.9).sum()))).reset_index()
    total = {"subjek": "semua", "foto": len(mask_rows),
             "median_proporsi_kulit_foto": mask_rows.proporsi_kulit_foto.median(),
             "median_luas_pencarian_A": mask_rows.luas_pencarian_A.median(),
             "foto_pencarian_A_90persen": int((mask_rows.luas_pencarian_A >= 0.9).sum())}
    mask_summary = pd.concat([mask_summary, pd.DataFrame([total])], ignore_index=True)
    write_table(mask_summary, out, "e10_mask_kulit", "E10 — Seberapa luas mask kulit (diagnostik varian A)",
                "proporsi_kulit_foto = piksel yang lolos ambang kulit ÷ semua piksel foto. luas_pencarian_A = luas kotak "
                "tempat Haar dijalankan pada varian A ÷ luas foto (1 = seluruh foto tetap dicari).")

    sens = []
    for source in BASES:
        for threshold in params.skin_fraction_sensitivity:
            filtered = post_filter(base[(source, "operating")], skin, source, "operating", f"{source}_segB", threshold)
            row = {"detektor": source, "ambang": threshold,
                   "status": "utama (ditetapkan sebelumnya)" if threshold == params.skin_fraction else "eksplorasi"}
            row.update(counts_row(list(outcomes(filtered, iou).values()), level))
            sens.append(row)
    sens = pd.DataFrame(sens)
    write_table(sens, out, "e10_sensitivitas_ambang", "E10 — Sensitivitas ambang proporsi kulit (EKSPLORASI)",
                "Hanya ambang 0,4 yang ditetapkan sebelum melihat hasil. Ambang lain dipilih pada data yang sama, "
                "sehingga tidak boleh dipakai untuk memilih ambang terbaik lalu dilaporkan sebagai hasil utama.")

    # 5. Grafik dan contoh visual (wajah diburamkan; folder results/ tidak di-commit)
    figures: list[Path] = []
    if plots:
        figures += plot_metrics(summary, out)
        if timing:
            figures += plot_times(times, out)
        figures += plot_sensitivity(sens, params.skin_fraction, out)
        boxes_of = {n: {r.key: r.boxes for r in records[n]} for n in ORDER}
        examples = out / "contoh_mask"
        examples.mkdir(exist_ok=True)
        subjects = sorted({p.subject for p in photos})
        chosen = [next(p for p in photos if p.subject == s) for s in subjects]
        chosen += [p for p in photos if p not in chosen][::max(1, len(photos) // max(1, params.examples))]
        for photo in chosen[:params.examples]:
            panel = example_panel(photo, cfg, {"haar": boxes_of["haar"][photo.key]},
                                  f"{photo.key}: kiri = foto (wajah diburamkan), hijau = manual, biru = Haar\n"
                                  "kanan = mask kulit (putih), oranye = kotak pencarian varian A")
            cv2.imwrite(str(examples / f"{photo.key.replace('/', '_').rsplit('.', 1)[0]}.jpg"), panel)
        lost_dir = out / "contoh_wajah_hilang"
        lost_dir.mkdir(exist_ok=True)
        photo_of = {p.key: p for p in photos}
        for row in lost.itertuples() if len(lost) else ():
            base_name = "yolo_n" if row.varian.startswith("yolo") else "haar"
            panel = example_panel(photo_of[row.foto], cfg,
                                  {base_name: boxes_of[base_name][row.foto], row.varian: boxes_of[row.varian][row.foto]},
                                  f"{row.foto} [{LABEL[row.varian]}]\n{row.alasan}; hijau = manual, "
                                  "biru = pembanding, warna lain = varian")
            cv2.imwrite(str(lost_dir / f"{row.varian}_{row.foto.replace('/', '_').rsplit('.', 1)[0]}.jpg"), panel)

    overview = write_overview(summary, mcnemar, lost, fp_location, gt_skin, mask_summary, params.skin_fraction, out)
    return {"summary": summary, "mcnemar": mcnemar, "lost": lost, "figures": figures, "overview": overview}


def _fmt(value: float, decimals: int = 3) -> str:
    return "–" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:.{decimals}f}".replace(".", ",")


def _p(value: float) -> str:
    return f"{value:.2e}".replace(".", ",") if value < 0.001 else _fmt(value, 3)


def write_overview(summary: pd.DataFrame, mcnemar: pd.DataFrame, lost: pd.DataFrame, fp_location: pd.DataFrame,
                   gt_skin: pd.DataFrame, mask_summary: pd.DataFrame, threshold: float, out: Path) -> Path:
    """RINGKASAN_E10.md: angka utama dan jawaban hipotesis, dihasilkan otomatis dari tabel."""
    s = summary.set_index("varian")
    m = mcnemar.set_index(["varian", "uji"])
    lines = ["# E10 — Segmentasi warna kulit: ringkasan", "",
             "Hipotesis: segmentasi kulit menekan false positive Haar akibat latar, tetapi bisa menurunkan recall "
             "pada cahaya redup atau wajah berbayang.", "", "## Angka utama", "",
             "| Varian | TP | FP | FN | Precision | Recall | F1 | AP | Median ms |", "|---|---|---|---|---|---|---|---|---|"]
    for name, row in s.iterrows():
        lines.append(f"| {LABEL[name]} | {row.TP} | {row.FP} | {row.FN} | {_fmt(row.precision)} | {_fmt(row.recall)} | "
                     f"{_fmt(row.f1)} | {_fmt(row.ap)} | {_fmt(row.median_ms, 1)} |")
    lines += ["", "## Uji berpasangan (McNemar eksak)", ""]
    for (variant, test), row in m.iterrows():
        lines.append(f"- {LABEL[row.pembanding]} vs {LABEL[variant]}, {test}: hanya pembanding = "
                     f"{row.hanya_pembanding}, hanya varian = {row.hanya_varian}, p = {_p(row.p_mcnemar)}")
    lines += ["", "## Jawaban hipotesis", ""]
    for variant in ("haar_segB", "haar_segA"):
        base = s.loc["haar"]
        v = s.loc[variant]
        fp_test, face_test = m.loc[(variant, "per foto (punya FP)")], m.loc[(variant, "per wajah (terdeteksi)")]
        fp_part = ("FP turun signifikan" if v.FP < base.FP and fp_test.p_mcnemar < 0.05
                   else "FP turun tetapi tidak signifikan per foto" if v.FP < base.FP else "FP tidak turun")
        recall_part = ("recall turun signifikan" if v.TP < base.TP and face_test.p_mcnemar < 0.05
                       else "recall turun tetapi tidak signifikan" if v.TP < base.TP
                       else "recall tidak turun" if v.TP == base.TP else "recall naik")
        speed = ("" if math.isnan(v.median_ms) else
                 f" Median waktu {_fmt(base.median_ms, 1)} → {_fmt(v.median_ms, 1)} ms per foto.")
        lines.append(f"- **{LABEL[variant]}**: FP {base.FP} → {v.FP}, TP {base.TP} → {v.TP} — {fp_part}; "
                     f"{recall_part}.{speed}")
    if len(lost):
        dark = lost.kecerahan_wajah_Y.median()
        lines.append(f"- Wajah yang hilang: {len(lost)} kasus; median kecerahan wajah Y = {_fmt(dark, 1)} "
                     f"dan median proporsi kulit kotak manual = {_fmt(lost.kulit_kotak_manual.median(), 2)}.")
    whole = mask_summary[mask_summary.subjek == "semua"].iloc[0]
    lines.append(f"- Mask kulit: median {_fmt(whole.median_proporsi_kulit_foto, 2)} piksel tiap foto dianggap kulit; "
                 f"area pencarian varian A bermedian {_fmt(whole.median_luas_pencarian_A, 2)} luas foto "
                 f"({whole.foto_pencarian_A_90persen} dari {whole.foto} foto ≥ 0,9). Latar yang berwarna mirip kulit "
                 "membuat pra-pencarian hampir tidak mempersempit area.")
    lines.append(f"- Kondisi gelap: proporsi kulit kotak manual minimal {_fmt(gt_skin.kulit_kotak_manual.min(), 3)} "
                 f"(ambang {_fmt(threshold, 1)}); kecerahan wajah Y minimal {_fmt(gt_skin.kecerahan_wajah_Y.min(), 1)}, "
                 f"persentil ke-5 {_fmt(gt_skin.kecerahan_wajah_Y.quantile(0.05), 1)} dari 255. Bila hampir tidak ada "
                 "wajah gelap, bagian kedua hipotesis (recall turun di cahaya redup) belum teruji, bukan terbantah.")
    for row in fp_location.itertuples():
        lines.append(f"- FP {LABEL[row.detektor]}: {row.fp_total} total, {row.fp_di_dalam_wajah} di dalam wajah, "
                     f"{row.fp_di_latar} di latar; varian B membuang {row.dibuang_B_di_latar} FP latar dan "
                     f"{row.dibuang_B_di_dalam_wajah} FP di dalam wajah.")
    lines += ["", "Tabel lengkap: e10_ringkasan, e10_mcnemar, e10_per_subjek, e10_wajah_hilang, e10_lokasi_fp, "
              "e10_kulit_wajah, e10_mask_kulit, e10_sensitivitas_ambang (eksplorasi). Cara membaca: docs/penjelasan_segmentasi.md."]
    path = out / "RINGKASAN_E10.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
