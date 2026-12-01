"""Bahan paper deteksi wajah dari E9 — `python -m pcdface paper-e9 --input data/DATASET-MUSANG-PCD`.

Dijalankan **setelah** `eval-folder` untuk Haar dan YOLO (memakai deteksi tersimpan di
`results/e9_deteksi/`), lalu menulis ke `results/e9/paper/`:

- `tabel3_kinerja`      TP, FP, FN, precision dan recall (Wilson 95%), F1, AP pada IoU 0,5
- `tabel4_kesesuaian`   pasangan TP: rata-rata IoU ± SD, median d dan s (beserta kuartil)
- `tabel5_waktu`        waktu per citra di CPU: median, persentil ke-90, citra per detik
- `tabel6_per_subjek`   TP/FP/FN, precision, recall (Wilson 95%), F1 per subjek dan detektor
- `gambar2_kurva_pr`    kurva precision–recall kedua detektor, AP di legenda, titik operasi
- `gambar3_histogram_iou`  IoU kotak manual dengan deteksi pasangannya, garis di 0,5
- `gambar4_recall_subjek`  recall per subjek, galat Wilson 95%
- `gambar5_contoh`      contoh deteksi: kotak manual vs Haar vs YOLO, **wajah diburamkan**
- `tabel7_akurasi_foto`, `gambar6_metrik`      P, R, F1, AP, dan akurasi per foto kedua detektor
- `gambar7_f1_subjek`   F1 per subjek
- `tabel8_kecepatan_resolusi`, `gambar8_kecepatan`   ms/citra dan FPS pada sisi terpanjang yang disamakan
- `gambar9_sebaran_waktu`   sebaran waktu per citra pada resolusi asli
- `tabel9_dataset`, `gambar10_dataset`   jumlah foto/wajah dan ukuran wajah per subjek
- `tabel10_recall_ukuran`, `gambar11_recall_ukuran`   recall per kuartil ukuran wajah

Definisi (sama dengan PRD §7–§8 dan naskah):

- Titik operasi: pencocokan satu-satu greedy dari IoU tertinggi, TP bila IoU ≥ 0,5
  (`evaluation.matching.match_greedy`). Kurva PR dan AP: run ambang rendah terpisah, prediksi
  diurutkan menurut skor (PASCAL VOC, interpolasi semua titik) — PRD §8.2, CLAUDE.md aturan #7.
- d = ‖c_A − c_B‖ / w_B (pergeseran pusat dinormalisasi lebar kotak manual), s = |A| / |B|
  (rasio luas kotak deteksi terhadap kotak manual), dihitung pada pasangan TP.
- Akurasi per foto: proporsi foto yang semua wajahnya terdeteksi (IoU ≥ 0,5) **dan** tanpa deteksi palsu.
  Akurasi klasik (TP+TN)/semua tidak dipakai karena *true negative* tidak terdefinisi pada deteksi.
- Ukuran wajah = lebar kotak manual ÷ lebar foto; dikelompokkan per kuartil dari kotak manual
  (batasnya tidak bergantung pada hasil detektor).
- Waktu: setiap citra diproses `timing_warmup` kali sebagai pemanasan (tidak dihitung), lalu
  `timing_repeats` kali; waktu citra = median pengulangan. Mencakup praproses detektor
  (abu-abu + ekualisasi untuk Haar; letterbox + blob + dekode untuk YOLO), tidak mencakup baca berkas.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import pandas as pd

from pcdface.boxes import Box
from pcdface.config import Config
from pcdface.dataset.annotations import folder_annotations_path, load_annotations
from pcdface.dataset.metadata import read_subjects
from pcdface.detection.registry import build_detector
from pcdface.evaluation.matching import match_greedy
from pcdface.evaluation.stats import wilson
from pcdface.experiments import e9_folder
from pcdface.experiments.common import Record, ap_summary, operating_summary
from pcdface.reporting.tables import write_table

OUT = "paper"
GT_BGR = (60, 200, 60)
DET_BGR = {"haar": (214, 120, 42), "yolo_n": (0, 161, 237)}     # sama dengan warna grafik (BGR)


# ---------------------------------------------------------------------------
# Tabel
# ---------------------------------------------------------------------------
def performance_table(operating: dict[str, list[Record]], ap: dict[str, list[Record]], cfg: Config) -> pd.DataFrame:
    iou = cfg.evaluation.iou_primary
    rows = []
    for name, records in operating.items():
        summary = operating_summary(records, iou, cfg, bootstrap=False)
        estimate = ap_summary(ap[name], iou, cfg)[0] if name in ap else None
        row = {"detektor": name, "TP": summary.tp, "FP": summary.fp, "FN": summary.fn}
        row.update(summary.precision.as_dict("precision"))
        row.update(summary.recall.as_dict("recall"))
        row["f1"] = summary.f1.value
        row["ap"] = estimate.value if estimate is not None else math.nan
        rows.append(row)
    return pd.DataFrame(rows)


def tp_pairs(records: Sequence[Record], name: str, iou_threshold: float) -> pd.DataFrame:
    """Satu baris per pasangan TP (greedy IoU, satu-satu) dengan IoU, d, dan s."""
    rows = []
    for record in records:
        match = match_greedy(record.gt, record.boxes, iou_threshold)
        for gt_index, pred_index, value in match.pairs:
            gx, gy, gw, gh = record.gt[gt_index]
            px, py, pw, ph = record.boxes[pred_index]
            shift = math.hypot(px + pw / 2 - gx - gw / 2, py + ph / 2 - gy - gh / 2)
            rows.append({"detektor": name, "foto": record.key, "subjek": record.group, "iou": value,
                         "d": shift / gw, "s": (pw * ph) / (gw * gh)})
    return pd.DataFrame(rows, columns=["detektor", "foto", "subjek", "iou", "d", "s"])


def agreement_table(pairs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, part in pairs.groupby("detektor", sort=False):
        rows.append({
            "detektor": name, "pasangan_tp": len(part),
            "iou_rata2": part["iou"].mean(), "iou_sd": part["iou"].std(ddof=1),
            "d_median": part["d"].median(), "d_q1": part["d"].quantile(0.25), "d_q3": part["d"].quantile(0.75),
            "s_median": part["s"].median(), "s_q1": part["s"].quantile(0.25), "s_q3": part["s"].quantile(0.75),
        })
    return pd.DataFrame(rows)


def per_subject_table(operating: dict[str, list[Record]], cfg: Config) -> pd.DataFrame:
    rows = []
    for name, records in operating.items():
        for subject in sorted({r.group for r in records}):
            summary = operating_summary([r for r in records if r.group == subject], cfg.evaluation.iou_primary, cfg,
                                        bootstrap=False)
            row = {"detektor": name, "subjek": subject, "foto": summary.images, "wajah": summary.faces,
                   "TP": summary.tp, "FP": summary.fp, "FN": summary.fn}
            row.update(summary.precision.as_dict("precision"))
            row.update(summary.recall.as_dict("recall"))
            row["f1"] = summary.f1.value
            rows.append(row)
    return pd.DataFrame(rows)


def resize_long_side(image: np.ndarray, long_side: int | None) -> np.ndarray:
    """Perkecil/perbesar dengan rasio aspek tetap sampai sisi terpanjang = `long_side` (None = asli)."""
    if not long_side:
        return image
    scale = long_side / max(image.shape[:2])
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)


def measure_times(cfg: Config, photos: Sequence[e9_folder.FolderPhoto], names: Sequence[str],
                  synthetic: bool = False, log=lambda message: None,
                  long_sides: Sequence[int | None] = (None,)) -> pd.DataFrame:
    """Waktu per citra: pemanasan tidak dihitung, lalu median dari `timing_repeats` pengulangan.

    `long_sides`: None = resolusi asli; angka = citra diubah ukurannya dulu (tidak ikut diukur)."""
    warmup, repeats = cfg.experiments.e9.timing_warmup, cfg.experiments.e9.timing_repeats
    rows = []
    for name in names:
        with build_detector(name, cfg, synthetic=synthetic) as detector:
            for index, photo in enumerate(photos, start=1):
                original = e9_folder.read_image(photo)
                for long_side in long_sides:
                    image = resize_long_side(original, long_side)
                    for _ in range(warmup):
                        detector.detect(image)
                    times = [detector.detect(image).elapsed_ms for _ in range(repeats)]
                    rows.append({"detektor": name, "resolusi": f"{long_side} px" if long_side else "asli",
                                 "foto": photo.key, "lebar": image.shape[1], "tinggi": image.shape[0],
                                 "ms": float(np.median(times))})
                if index % 50 == 0:
                    log(f"waktu {name}: {index}/{len(photos)} foto")
    return pd.DataFrame(rows)


def time_table(times: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    rows = []
    for (name, resolution), part in times.groupby(["detektor", "resolusi"], sort=False):
        median = float(part["ms"].median())
        rows.append({"detektor": name, "resolusi": resolution, "citra": len(part), "median_ms": median,
                     "p90_ms": float(part["ms"].quantile(0.9)), "citra_per_detik": 1000.0 / median,
                     "pemanasan": cfg.experiments.e9.timing_warmup, "pengulangan": cfg.experiments.e9.timing_repeats})
    return pd.DataFrame(rows)


def photo_accuracy_table(operating: dict[str, list[Record]], cfg: Config) -> pd.DataFrame:
    """Akurasi per foto: semua wajah ditemukan (IoU ≥ ambang) dan tidak ada deteksi palsu."""
    rows = []
    for name, records in operating.items():
        correct = 0
        for record in records:
            match = match_greedy(record.gt, record.boxes, cfg.evaluation.iou_primary)
            correct += int(match.false_positive == 0 and match.false_negative == 0)
        row = {"detektor": name, "foto": len(records), "foto_benar": correct}
        row.update(wilson(correct, len(records), cfg.stats.ci_level).as_dict("akurasi_foto"))
        rows.append(row)
    return pd.DataFrame(rows)


def face_rows(operating: dict[str, list[Record]], iou: float) -> pd.DataFrame:
    """Satu baris per kotak manual per detektor: ukuran wajah dan apakah terdeteksi (TP)."""
    rows = []
    for name, records in operating.items():
        for record in records:
            match = match_greedy(record.gt, record.boxes, iou)
            for (x, y, w, h), found in zip(record.gt, match.gt_matched):
                rows.append({"detektor": name, "subjek": record.group, "foto": record.key, "lebar_px": w,
                             "porsi_lebar": w / record.width, "terdeteksi": bool(found)})
    return pd.DataFrame(rows)


def size_bins(faces: pd.DataFrame) -> list[float]:
    """Batas kuartil ukuran wajah dari kotak manual (sama untuk semua detektor)."""
    one = faces[faces["detektor"] == faces["detektor"].iloc[0]]["porsi_lebar"]
    return [0.0, *np.round(one.quantile([0.25, 0.5, 0.75]).to_numpy(), 3).tolist(), 1.0]


def recall_by_size_table(faces: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    bins = size_bins(faces)
    labels = [f"Q{i + 1}: {bins[i]:.2f}–{bins[i + 1]:.2f}".replace(".", ",") for i in range(len(bins) - 1)]
    faces = faces.assign(kelompok=pd.cut(faces["porsi_lebar"], bins, labels=labels, include_lowest=True))
    rows = []
    for (name, group), part in faces.groupby(["detektor", "kelompok"], sort=False, observed=True):
        row = {"detektor": name, "ukuran_wajah": group, "wajah": len(part), "terdeteksi": int(part["terdeteksi"].sum())}
        row.update(wilson(int(part["terdeteksi"].sum()), len(part), cfg.stats.ci_level).as_dict("recall"))
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["detektor", "ukuran_wajah"])


def dataset_table(photos: Sequence[e9_folder.FolderPhoto], faces: pd.DataFrame, total_photos: dict[str, int]) -> pd.DataFrame:
    one = faces[faces["detektor"] == faces["detektor"].iloc[0]]
    rows = []
    for subject in sorted(total_photos):
        part = one[one["subjek"] == subject]
        subject_photos = [p for p in photos if p.subject == subject]
        rows.append({"subjek": subject, "foto_total": total_photos[subject], "foto_berkotak": len(subject_photos),
                     "wajah": len(part), "lebar_wajah_px_median": float(part["lebar_px"].median()),
                     "porsi_lebar_median": float(part["porsi_lebar"].median())})
    one_all = one
    rows.append({"subjek": "total", "foto_total": sum(total_photos.values()), "foto_berkotak": len(photos),
                 "wajah": len(one_all), "lebar_wajah_px_median": float(one_all["lebar_px"].median()),
                 "porsi_lebar_median": float(one_all["porsi_lebar"].median())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Gambar
# ---------------------------------------------------------------------------
def _plots():
    from pcdface.reporting import plots

    plots._setup()
    return plots


def plot_pr(operating: dict[str, list[Record]], ap: dict[str, list[Record]], cfg: Config, out: Path) -> list[Path]:
    plots = _plots()
    plt = plots.plt
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    for name, records in ap.items():
        color, marker = plots._style(name)
        estimate, recall, precision = ap_summary(records, cfg.evaluation.iou_primary, cfg)
        ax.plot(recall, precision, color=color, label=f"{plots._label(name)} (AP = {estimate.value:.3f})".replace(".", ","))
        if name in operating:
            point = operating_summary(operating[name], cfg.evaluation.iou_primary, cfg, bootstrap=False)
            ax.plot(point.recall.value, point.precision.value, marker=marker, color=color, markersize=9,
                    markeredgecolor=plots.SURFACE, markeredgewidth=1.2, zorder=5)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.xaxis.set_major_formatter(plots._comma(1))
    ax.yaxis.set_major_formatter(plots._comma(1))
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Kurva precision–recall pada IoU ≥ 0,5", loc="left")
    ax.legend(loc="lower left")
    fig.text(0.01, -0.03, "Garis: run ambang rendah (kurva PR). Titik: titik operasi (parameter bawaan).",
             color=plots.INK_2, fontsize=8, ha="left")
    return plots._save(fig, out, "gambar2_kurva_pr")


def plot_iou_hist(operating: dict[str, list[Record]], out: Path) -> list[Path]:
    """IoU setiap kotak manual dengan deteksi pasangannya (greedy satu-satu, IoU > 0)."""
    plots = _plots()
    plt = plots.plt
    fig, ax = plt.subplots(figsize=(6.0, 3.9))
    bins = np.linspace(0, 1, 21)
    for name, records in operating.items():
        values = [v for r in records for _, _, v in match_greedy(r.gt, r.boxes, 1e-9).pairs]
        color, _ = plots._style(name)
        ax.hist(values, bins=bins, color=color, alpha=0.45, edgecolor=color, linewidth=1.0,
                label=f"{plots._label(name)} (n = {len(values)})")
    ax.axvline(0.5, color=plots.INK_2, linestyle="--", linewidth=1)
    ax.annotate("IoU 0,5", (0.5, ax.get_ylim()[1] * 0.95), xytext=(4, 0), textcoords="offset points", fontsize=8,
                color=plots.INK_2)
    ax.xaxis.set_major_formatter(plots._comma(1))
    ax.set_xlabel("IoU kotak detektor terhadap kotak manual")
    ax.set_ylabel("Jumlah wajah")
    ax.set_title("Sebaran IoU kotak detektor terhadap anotasi manual", loc="left")
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)
    fig.text(0.01, -0.03, "Di kiri garis: kotak terlalu meleset (dihitung FN). Wajah tanpa deteksi sama sekali tidak "
             "masuk histogram.", color=plots.INK_2, fontsize=8, ha="left")
    return plots._save(fig, out, "gambar3_histogram_iou")


def plot_recall_subject(per_subject: pd.DataFrame, out: Path) -> list[Path]:
    plots = _plots()
    plt = plots.plt
    names = list(dict.fromkeys(per_subject["detektor"]))
    order = (per_subject[per_subject["detektor"] == names[0]].sort_values("recall")["subjek"].tolist())
    x = np.arange(len(order), dtype=float)
    width = 0.6 / max(len(names), 1)
    fig, ax = plt.subplots(figsize=(max(4.8, 1.2 * len(order) + 2.4), 3.9))
    for i, name in enumerate(names):
        part = per_subject[per_subject["detektor"] == name].set_index("subjek").reindex(order)
        color, marker = plots._style(name)
        value = part["recall"].to_numpy(float)
        err = np.vstack([value - part["recall_low"].to_numpy(float), part["recall_high"].to_numpy(float) - value])
        offset = x + (i - (len(names) - 1) / 2) * width
        ax.bar(offset, value, width * 0.85, color=color, alpha=0.25, edgecolor=color)
        ax.errorbar(offset, value, yerr=err, fmt=marker, color=color, ecolor=color, capsize=2.5, elinewidth=1.0,
                    label=plots._label(name))
    labels = [f"{s}\n(n={int(per_subject[(per_subject['subjek'] == s)]['wajah'].iloc[0])})" for s in order]
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(plots._comma(1))
    ax.set_ylabel("Recall")
    ax.grid(axis="x", visible=False)
    ax.set_title("Recall per subjek, galat = Wilson 95%", loc="left", pad=22)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncols=len(names))
    return plots._save(fig, out, "gambar4_recall_subjek")


def _grouped_bars(ax, categories: list[str], series: dict[str, tuple[np.ndarray, np.ndarray | None]], plots,
                  decimals: int = 2) -> None:
    """Batang berkelompok per detektor; nilai di atas batang (di atas galat bila ada); galat (2 × n) opsional."""
    x = np.arange(len(categories), dtype=float)
    width = 0.7 / max(len(series), 1)
    for i, (name, (values, errors)) in enumerate(series.items()):
        color, _ = plots._style(name)
        offset = x + (i - (len(series) - 1) / 2) * width
        ax.bar(offset, values, width * 0.9, color=color, alpha=0.85, label=plots._label(name))
        tops = values.copy()
        if errors is not None:
            has_error = np.nan_to_num(errors).sum(axis=0) > 1e-9          # tanpa interval → tanpa garis galat
            if has_error.any():
                ax.errorbar(offset[has_error], values[has_error], yerr=errors[:, has_error], fmt="none",
                            ecolor=plots.INK_2, elinewidth=0.9, capsize=2.5)
            tops = np.where(has_error, values + np.nan_to_num(errors[1]), values)
        for xi, v, top in zip(offset, values, tops):
            if not np.isnan(v):
                ax.annotate(f"{v:.{decimals}f}".replace(".", ","), (xi, top), xytext=(0, 3), textcoords="offset points",
                            ha="center", va="bottom", fontsize=7.5, color=plots.INK)
    ax.set_xticks(x, categories)
    ax.grid(axis="x", visible=False)


def plot_metrics(performance: pd.DataFrame, accuracy: pd.DataFrame, out: Path) -> list[Path]:
    """P, R, F1, AP, akurasi per foto — galat Wilson untuk P, R, akurasi."""
    plots = _plots()
    plt = plots.plt
    merged = performance.merge(accuracy, on="detektor")
    metrics = [("precision", "Precision", True), ("recall", "Recall", True), ("f1", "F1-score", False),
               ("ap", "AP", False), ("akurasi_foto", "Akurasi per foto", True)]
    series = {}
    for _, row in merged.iterrows():
        values = np.array([row[m] for m, _, _ in metrics], float)
        low = np.array([row[f"{m}_low"] if ci else row[m] for m, _, ci in metrics], float)
        high = np.array([row[f"{m}_high"] if ci else row[m] for m, _, ci in metrics], float)
        series[row["detektor"]] = (values, np.vstack([values - low, high - values]))
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    _grouped_bars(ax, [label for _, label, _ in metrics], series, plots)
    ax.set_ylim(0, 1.12)
    ax.yaxis.set_major_formatter(plots._comma(1))
    ax.set_ylabel("Nilai (0–1)")
    ax.set_title("Perbandingan kinerja deteksi Haar Cascade vs YOLOv8-face (IoU ≥ 0,5)", loc="left", pad=22)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncols=len(series))
    fig.text(0.01, -0.03, "Galat: Wilson 95% (precision, recall, akurasi per foto). Akurasi per foto = semua wajah "
             "ditemukan dan tanpa deteksi palsu.", color=plots.INK_2, fontsize=8, ha="left")
    return plots._save(fig, out, "gambar6_metrik")


def plot_f1_subject(per_subject: pd.DataFrame, out: Path) -> list[Path]:
    plots = _plots()
    plt = plots.plt
    subjects = sorted(per_subject["subjek"].unique())
    series = {name: (part.set_index("subjek").reindex(subjects)["f1"].to_numpy(float), None)
              for name, part in per_subject.groupby("detektor", sort=False)}
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    _grouped_bars(ax, subjects, series, plots)
    ax.set_ylim(0, 1.12)
    ax.yaxis.set_major_formatter(plots._comma(1))
    ax.set_ylabel("F1-score")
    ax.set_title("F1-score per subjek", loc="left", pad=22)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncols=len(series))
    return plots._save(fig, out, "gambar7_f1_subjek")


def plot_speed(speed: pd.DataFrame, out: Path) -> list[Path]:
    """(a) median ms/citra dengan galat sampai p90, (b) citra per detik, per resolusi."""
    plots = _plots()
    plt = plots.plt
    order = list(dict.fromkeys(speed["resolusi"]))
    names = list(dict.fromkeys(speed["detektor"]))
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.0, 4.0))
    ms, fps = {}, {}
    for name in names:
        part = speed[speed["detektor"] == name].set_index("resolusi").reindex(order)
        median = part["median_ms"].to_numpy(float)
        ms[name] = (median, np.vstack([np.zeros_like(median), part["p90_ms"].to_numpy(float) - median]))
        fps[name] = (part["citra_per_detik"].to_numpy(float), None)
    _grouped_bars(left, order, ms, plots, decimals=1)
    left.set_ylim(0, max(np.nanmax(m[0] + m[1][1]) for m in ms.values()) * 1.15)
    left.set_ylabel("Waktu per citra (ms)")
    left.set_title("(a) Waktu deteksi: median, galat sampai p90", loc="left", fontsize=10)
    left.yaxis.set_major_formatter(plots._comma(0))
    _grouped_bars(right, order, fps, plots, decimals=0)
    right.set_ylim(0, max(np.nanmax(f[0]) for f in fps.values()) * 1.15)
    right.axhline(30, color=plots.INK_2, linestyle="--", linewidth=1, label="30 citra/detik (real-time)")
    right.legend(loc="upper right")
    right.set_ylabel("Citra per detik")
    right.set_title("(b) Kecepatan (1000 ÷ median ms)", loc="left", fontsize=10)
    right.yaxis.set_major_formatter(plots._comma(0))
    for ax in (left, right):
        ax.set_xlabel("Sisi terpanjang citra")
    left.legend(loc="upper left")
    fig.suptitle("Kecepatan Haar Cascade vs YOLOv8-face di CPU", x=0.01, ha="left", fontsize=11.5, color=plots.INK)
    fig.text(0.01, -0.04, "Setiap citra: 1 pemanasan + 5 pengulangan, median. YOLO selalu di-letterbox ke 640×640, "
             "jadi waktunya hampir tetap; waktu Haar naik dengan resolusi.", color=plots.INK_2, fontsize=8, ha="left")
    return plots._save(fig, out, "gambar8_kecepatan")


def plot_time_spread(times: pd.DataFrame, out: Path) -> list[Path]:
    plots = _plots()
    plt = plots.plt
    original = times[times["resolusi"] == "asli"]
    names = list(dict.fromkeys(original["detektor"]))
    fig, ax = plt.subplots(figsize=(5.6, 3.9))
    rng = np.random.default_rng(0)
    for i, name in enumerate(names):
        color, marker = plots._style(name)
        values = original.loc[original["detektor"] == name, "ms"].to_numpy(float)
        ax.boxplot(values, positions=[i], widths=0.45, showfliers=False, patch_artist=True,
                   boxprops={"facecolor": color, "alpha": 0.2, "edgecolor": color},
                   medianprops={"color": color, "linewidth": 2}, whiskerprops={"color": color}, capprops={"color": color})
        ax.scatter(i + rng.uniform(-0.15, 0.15, values.size), values, s=10, color=color, alpha=0.6, linewidths=0)
    ax.set_xticks(range(len(names)), [plots._label(n) for n in names])
    ax.set_ylabel("Waktu per citra (ms)")
    ax.yaxis.set_major_formatter(plots._comma(0))
    ax.grid(axis="x", visible=False)
    ax.set_title("Sebaran waktu deteksi per citra (resolusi asli)", loc="left")
    return plots._save(fig, out, "gambar9_sebaran_waktu")


def plot_dataset(dataset: pd.DataFrame, faces: pd.DataFrame, out: Path) -> list[Path]:
    plots = _plots()
    plt = plots.plt
    table = dataset[dataset["subjek"] != "total"]
    subjects = table["subjek"].tolist()
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.0, 3.9))
    x = np.arange(len(subjects))
    left.bar(x - 0.2, table["foto_total"], 0.38, color=plots.MUTED, alpha=0.6, label="foto total")
    left.bar(x + 0.2, table["foto_berkotak"], 0.38, color=plots.INK_2, alpha=0.85, label="foto dengan crop manual")
    for xi, total, used in zip(x, table["foto_total"], table["foto_berkotak"]):
        left.annotate(str(total), (xi - 0.2, total), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
        left.annotate(str(used), (xi + 0.2, used), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    left.set_xticks(x, subjects)
    left.set_ylabel("Jumlah foto")
    left.set_title("(a) Jumlah foto per subjek", loc="left", fontsize=10)
    left.legend(loc="lower left")
    left.grid(axis="x", visible=False)
    one = faces[faces["detektor"] == faces["detektor"].iloc[0]]
    data = [one.loc[one["subjek"] == s, "porsi_lebar"].to_numpy(float) for s in subjects]
    right.boxplot(data, positions=x, widths=0.5, showfliers=True, patch_artist=True,
                  boxprops={"facecolor": plots.GRID, "edgecolor": plots.INK_2}, medianprops={"color": plots.INK})
    right.set_xticks(x, subjects)
    right.set_ylabel("Lebar wajah ÷ lebar foto")
    right.yaxis.set_major_formatter(plots._comma(2))
    right.set_title("(b) Ukuran wajah (dari kotak manual)", loc="left", fontsize=10)
    right.grid(axis="x", visible=False)
    fig.suptitle("Karakteristik dataset", x=0.01, ha="left", fontsize=11.5, color=plots.INK)
    return plots._save(fig, out, "gambar10_dataset")


def plot_recall_size(by_size: pd.DataFrame, out: Path) -> list[Path]:
    plots = _plots()
    plt = plots.plt
    groups = sorted(by_size["ukuran_wajah"].astype(str).unique())
    series = {}
    for name, part in by_size.groupby("detektor", sort=False):
        part = part.assign(ukuran_wajah=part["ukuran_wajah"].astype(str)).set_index("ukuran_wajah").reindex(groups)
        value = part["recall"].to_numpy(float)
        series[name] = (value, np.vstack([value - part["recall_low"].to_numpy(float),
                                          part["recall_high"].to_numpy(float) - value]))
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    _grouped_bars(ax, groups, series, plots)
    ax.set_ylim(0, 1.15)
    ax.yaxis.set_major_formatter(plots._comma(1))
    ax.set_ylabel("Recall")
    ax.set_xlabel("Kuartil ukuran wajah (lebar wajah ÷ lebar foto)")
    ax.set_title("Recall menurut ukuran wajah, galat = Wilson 95%", loc="left", pad=22)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncols=len(series))
    return plots._save(fig, out, "gambar11_recall_ukuran")


def _blur(image: np.ndarray, boxes: Sequence[Box], margin: float = 0.35) -> np.ndarray:
    from pcdface.reporting.report import blur_faces

    return blur_faces(image, list(boxes), margin=margin)


def _example_panel(photo: e9_folder.FolderPhoto, records: dict[str, Record], title: str, height: int = 420) -> np.ndarray:
    image = e9_folder.read_image(photo)
    every_box = list(photo.gt) + [box for record in records.values() for box in record.boxes]
    canvas = _blur(image, every_box)                      # semua wajah dan semua kotak diburamkan dulu
    thickness = max(2, int(round(max(image.shape[:2]) / 300)))
    for box in photo.gt:
        x, y, w, h = box
        cv2.rectangle(canvas, (x, y), (x + w, y + h), GT_BGR, thickness * 2)
    for name, record in records.items():
        for x, y, w, h in record.boxes:
            cv2.rectangle(canvas, (x, y), (x + w, y + h), DET_BGR.get(name, (255, 255, 255)), thickness)
    scale = height / canvas.shape[0]
    canvas = cv2.resize(canvas, (int(canvas.shape[1] * scale), height), interpolation=cv2.INTER_AREA)
    header = np.full((34, canvas.shape[1], 3), 255, np.uint8)
    font_scale = 0.6
    while font_scale > 0.3 and cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)[0][0] > canvas.shape[1] - 12:
        font_scale -= 0.05                                  # judul selalu muat di panel sempit (foto potret)
    cv2.putText(header, title, (6, 23), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (30, 30, 30), 1, cv2.LINE_AA)
    return np.vstack([header, canvas])


def pick_examples(operating: dict[str, list[Record]], iou: float) -> list[tuple[str, str]]:
    """(kunci foto, judul): keduanya benar; Haar terlewat tetapi YOLO benar; Haar deteksi palsu."""
    haar = {r.key: r for r in operating.get("haar", [])}
    yolo = {r.key: r for r in operating.get("yolo_n", [])}
    picks: list[tuple[str, str]] = []

    def result(record: Record):
        match = match_greedy(record.gt, record.boxes, iou)
        return match.true_positive, match.false_positive, match.false_negative

    keys = sorted(set(haar) & set(yolo))
    rules = [
        ("(a) kedua detektor benar", lambda h, y: h[1] == h[2] == 0 and y[1] == y[2] == 0),
        ("(b) Haar terlewat, YOLO benar", lambda h, y: h[2] > 0 and y[2] == 0 and y[1] == 0),
        ("(c) Haar deteksi palsu", lambda h, y: h[1] > 0 and y[1] == 0),
    ]
    for title, rule in rules:
        for key in keys:
            if rule(result(haar[key]), result(yolo[key])) and key not in [k for k, _ in picks]:
                picks.append((key, title))
                break
    return picks


def write_examples(photos: Sequence[e9_folder.FolderPhoto], operating: dict[str, list[Record]], cfg: Config,
                   out: Path) -> Path | None:
    by_key = {p.key: p for p in photos}
    records = {name: {r.key: r for r in recs} for name, recs in operating.items()}
    panels = [_example_panel(by_key[key], {name: recs[key] for name, recs in records.items()}, title)
              for key, title in pick_examples(operating, cfg.evaluation.iou_primary)]
    if not panels:
        return None
    gap = np.full((panels[0].shape[0], 12, 3), 255, np.uint8)
    sheet = panels[0]
    for panel in panels[1:]:
        if panel.shape[0] != sheet.shape[0]:
            panel = cv2.resize(panel, (int(panel.shape[1] * sheet.shape[0] / panel.shape[0]), sheet.shape[0]))
        sheet = np.hstack([sheet, gap, panel])
    legend = np.full((40, sheet.shape[1], 3), 255, np.uint8)
    x = 8
    for label, color in (("kotak manual", GT_BGR), ("Haar Cascade", DET_BGR["haar"]), ("YOLOv8-face", DET_BGR["yolo_n"])):
        cv2.rectangle(legend, (x, 12), (x + 28, 28), color, 3)
        cv2.putText(legend, label, (x + 36, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1, cv2.LINE_AA)
        x += 60 + 11 * len(label)
    cv2.putText(legend, "wajah diburamkan", (x + 10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (110, 110, 110), 1, cv2.LINE_AA)
    path = out / "gambar5_contoh.png"
    cv2.imwrite(str(path), np.vstack([sheet, legend]))
    return path


# ---------------------------------------------------------------------------
# Jalankan
# ---------------------------------------------------------------------------
def build_paper(cfg: Config, paths, folder: Path, synthetic: bool = False, measure: bool = True,
                log=print) -> Path:
    report = e9_folder.load_folder(folder, load_annotations(folder_annotations_path(paths, folder)),
                                   read_subjects(paths.subjects))
    if not report.photos:
        raise ValueError("tidak ada foto beranotasi — jalankan import-crops dulu")
    operating, ap = {}, {}
    for name in cfg.experiments.e9.detectors:
        records = e9_folder.load_records(e9_folder.cache_path(paths.results, name, "operating"), report.photos)
        scored = e9_folder.load_records(e9_folder.cache_path(paths.results, name, "ap"), report.photos)
        if records is None or scored is None:
            raise ValueError(f"deteksi {name} belum mencakup semua foto beranotasi — jalankan dulu: "
                             f"python -m pcdface eval-folder --input {folder} --detectors {name}")
        operating[name], ap[name] = records, scored
    out = paths.results / "e9" / OUT
    out.mkdir(parents=True, exist_ok=True)
    iou = cfg.evaluation.iou_primary

    write_table(performance_table(operating, ap, cfg), out, "tabel3_kinerja",
                "Tabel 3 — Kinerja deteksi pada IoU 0,5 (precision dan recall: Wilson 95%)")
    pairs = pd.concat([tp_pairs(records, name, iou) for name, records in operating.items()], ignore_index=True)
    write_table(agreement_table(pairs), out, "tabel4_kesesuaian",
                "Tabel 4 — Kesesuaian kotak pada pasangan TP",
                "d = pergeseran pusat ÷ lebar kotak manual; s = luas kotak detektor ÷ luas kotak manual (s > 1: lebih besar).")
    write_table(pairs, out, "tp_per_pasangan", "Pasangan TP (audit)")
    per_subject = per_subject_table(operating, cfg)
    write_table(per_subject, out, "tabel6_per_subjek", "Tabel 6 — Kinerja per subjek (Wilson 95%)")
    performance = performance_table(operating, ap, cfg)
    accuracy = photo_accuracy_table(operating, cfg)
    write_table(accuracy, out, "tabel7_akurasi_foto", "Tabel 7 — Akurasi per foto (Wilson 95%)",
                "Foto benar = semua wajah terdeteksi (IoU ≥ 0,5) dan tanpa deteksi palsu.")
    faces = face_rows(operating, iou)
    total_photos = {}
    for path in sorted(p for p in folder.iterdir() if p.is_dir() and not p.name.startswith(".")):
        total_photos[path.name] = sum(1 for f in path.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"))
    dataset = dataset_table(report.photos, faces, total_photos)
    write_table(dataset, out, "tabel9_dataset", "Tabel 9 — Dataset per subjek",
                "porsi_lebar = lebar wajah ÷ lebar foto (median, dari kotak manual).")
    by_size = recall_by_size_table(faces, cfg)
    write_table(by_size, out, "tabel10_recall_ukuran", "Tabel 10 — Recall menurut kuartil ukuran wajah (Wilson 95%)")
    if measure:
        sides = [None, *cfg.experiments.e9.timing_long_sides]
        log(f"mengukur waktu: {cfg.experiments.e9.timing_warmup} pemanasan + {cfg.experiments.e9.timing_repeats} "
            f"pengulangan per citra, {len(report.photos)} citra × {len(operating)} detektor × {len(sides)} resolusi …")
        times = measure_times(cfg, report.photos, list(operating), synthetic, log, long_sides=sides)
        write_table(times, out, "waktu_per_citra", "Waktu per citra (audit)")
        speed = time_table(times, cfg)
        write_table(speed[speed["resolusi"] == "asli"], out, "tabel5_waktu", "Tabel 5 — Waktu proses per citra di CPU (resolusi asli)")
        write_table(speed, out, "tabel8_kecepatan_resolusi", "Tabel 8 — Kecepatan pada resolusi yang disamakan",
                    "Resolusi = sisi terpanjang citra setelah diubah ukurannya (rasio aspek tetap); waktu ubah ukuran tidak dihitung.")
        plot_speed(speed, out)
        plot_time_spread(times, out)
    plot_metrics(performance, accuracy, out)
    plot_f1_subject(per_subject, out)
    plot_dataset(dataset, faces, out)
    plot_recall_size(by_size, out)
    plot_pr(operating, ap, cfg, out)
    plot_iou_hist(operating, out)
    plot_recall_subject(per_subject, out)
    write_examples(report.photos, operating, cfg, out)
    return out


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input", required=True, help="Folder foto per kode peserta, mis. data/DATASET-MUSANG-PCD")
    parser.add_argument("--no-timing", action="store_true", help="Lewati pengukuran waktu (tabel 5)")


def run(args: argparse.Namespace, cfg: Config) -> int:
    folder = Path(args.input)
    if not folder.is_dir():
        print(f"[GAGAL] folder tidak ada: {folder}", file=sys.stderr)
        return 2
    try:
        out = build_paper(cfg, cfg.paths, folder, measure=not args.no_timing)
    except ValueError as error:
        print(f"[GAGAL] {error}", file=sys.stderr)
        return 1
    print(f"Bahan paper: {out}")
    print("  tabel3_kinerja.md, tabel4_kesesuaian.md, tabel5_waktu.md, tabel6_per_subjek.md")
    print("  gambar2_kurva_pr, gambar3_histogram_iou, gambar4_recall_subjek, gambar6_metrik, gambar7_f1_subjek,")
    print("  gambar8_kecepatan, gambar9_sebaran_waktu, gambar10_dataset, gambar11_recall_ukuran (.png + .pdf),")
    print("  gambar5_contoh.png; tabel7_akurasi_foto, tabel8_kecepatan_resolusi, tabel9_dataset, tabel10_recall_ukuran")
    return 0
