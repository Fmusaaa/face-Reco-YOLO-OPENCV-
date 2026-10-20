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

Definisi (sama dengan PRD §7–§8 dan naskah):

- Titik operasi: pencocokan satu-satu greedy dari IoU tertinggi, TP bila IoU ≥ 0,5
  (`evaluation.matching.match_greedy`). Kurva PR dan AP: run ambang rendah terpisah, prediksi
  diurutkan menurut skor (PASCAL VOC, interpolasi semua titik) — PRD §8.2, CLAUDE.md aturan #7.
- d = ‖c_A − c_B‖ / w_B (pergeseran pusat dinormalisasi lebar kotak manual), s = |A| / |B|
  (rasio luas kotak deteksi terhadap kotak manual), dihitung pada pasangan TP.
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


def measure_times(cfg: Config, photos: Sequence[e9_folder.FolderPhoto], names: Sequence[str],
                  synthetic: bool = False, log=lambda message: None) -> pd.DataFrame:
    """Waktu per citra: pemanasan tidak dihitung, lalu median dari `timing_repeats` pengulangan."""
    warmup, repeats = cfg.experiments.e9.timing_warmup, cfg.experiments.e9.timing_repeats
    rows = []
    for name in names:
        with build_detector(name, cfg, synthetic=synthetic) as detector:
            for index, photo in enumerate(photos, start=1):
                image = e9_folder.read_image(photo)
                for _ in range(warmup):
                    detector.detect(image)
                times = [detector.detect(image).elapsed_ms for _ in range(repeats)]
                rows.append({"detektor": name, "foto": photo.key, "lebar": image.shape[1], "tinggi": image.shape[0],
                             "ms": float(np.median(times))})
                if index % 50 == 0:
                    log(f"waktu {name}: {index}/{len(photos)} foto")
    return pd.DataFrame(rows)


def time_table(times: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    rows = []
    for name, part in times.groupby("detektor", sort=False):
        median = float(part["ms"].median())
        rows.append({"detektor": name, "citra": len(part), "median_ms": median,
                     "p90_ms": float(part["ms"].quantile(0.9)), "citra_per_detik": 1000.0 / median,
                     "pemanasan": cfg.experiments.e9.timing_warmup, "pengulangan": cfg.experiments.e9.timing_repeats})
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
    if measure:
        log(f"mengukur waktu: {cfg.experiments.e9.timing_warmup} pemanasan + {cfg.experiments.e9.timing_repeats} "
            f"pengulangan per citra, {len(report.photos)} citra × {len(operating)} detektor …")
        times = measure_times(cfg, report.photos, list(operating), synthetic, log)
        write_table(times, out, "waktu_per_citra", "Waktu per citra (audit)")
        write_table(time_table(times, cfg), out, "tabel5_waktu", "Tabel 5 — Waktu proses per citra di CPU")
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
    print("  gambar2_kurva_pr, gambar3_histogram_iou, gambar4_recall_subjek (.png + .pdf), gambar5_contoh.png")
    return 0
