"""`python -m pcdface eval-seg` — E10: segmentasi warna kulit sebagai praproses (lihat `experiments/e10_skin_segmentation.py`).

    python -m pcdface eval-seg --input data/DATASET-MUSANG-PCD              # semua varian, hasil ke results/segmentation/
    python -m pcdface eval-seg --input data/DATASET-MUSANG-PCD --no-timing  # tanpa uji waktu (lebih cepat)
    python -m pcdface eval-seg --synthetic                                  # uji jalur, tanpa model dan foto asli

Deteksi disimpan di `results/segmentation/deteksi/`; hasil eksperimen lama (`results/e9*`, `results/paper_188`)
tidak disentuh.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

from pcdface.config import Config
from pcdface.dataset.annotations import folder_annotations_path, load_annotations
from pcdface.dataset.metadata import read_subjects
from pcdface.detection.registry import model_missing
from pcdface.experiments import e9_folder
from pcdface.experiments import e10_skin_segmentation as e10
from pcdface.paths import ProjectPaths

OUT = "segmentation"


def evaluate(cfg: Config, paths: ProjectPaths, folder: Path, synthetic: bool = False, timing: bool = True,
             plots: bool = True) -> Path:
    report = e9_folder.load_folder(folder, load_annotations(folder_annotations_path(paths, folder)),
                                   read_subjects(paths.subjects))
    photos = e10.select_photos(report.photos, cfg.skin_segmentation.exclude)
    if not photos:
        raise ValueError(f"tidak ada foto beranotasi di {folder} — jalankan dulu import-crops atau annotate --folder")
    out = paths.results / OUT
    start = time.perf_counter()
    print(f"== E10 segmentasi kulit pada {len(photos)} foto → {out}", flush=True)
    result = e10.run(cfg, photos, out, synthetic=synthetic, timing=timing, plots=plots,
                     log=lambda message: print(f"  [e10] {message}", flush=True))
    print(f"selesai dalam {time.perf_counter() - start:.0f} s; ringkasan: {result['overview']}")
    return out


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input", default=None, help="Folder berisi subfolder per kode peserta (S01/, S02/, …)")
    parser.add_argument("--no-timing", action="store_true", help="Lewati uji waktu (1 pemanasan + 5 ulangan per foto)")
    parser.add_argument("--no-plots", action="store_true", help="Tabel saja, tanpa grafik dan contoh visual")
    parser.add_argument("--synthetic", action="store_true", help="Folder sintetis + FakeDetector (uji jalur)")


def run(args: argparse.Namespace, cfg: Config) -> int:
    with tempfile.TemporaryDirectory(prefix="pcdface_e10_") as temp:
        if args.synthetic:
            from pcdface.synthetic import generate_folder

            paths = cfg.paths.with_data_root(Path(temp) / "data")
            folder = generate_folder(cfg, paths, Path(temp) / "foto")
        else:
            if not args.input:
                print("[GAGAL] --input wajib, mis. --input data/DATASET-MUSANG-PCD", file=sys.stderr)
                return 2
            missing = [name for name in e10.BASES if model_missing(name, cfg)]
            if missing:
                print(f"[GAGAL] model {', '.join(missing)} belum ada — python -m pcdface download-models", file=sys.stderr)
                return 1
            paths, folder = cfg.paths, Path(args.input)
            if not folder.is_dir():
                print(f"[GAGAL] folder tidak ada: {folder}", file=sys.stderr)
                return 2
        try:
            out = evaluate(cfg, paths, folder, synthetic=args.synthetic, timing=not args.no_timing,
                           plots=not args.no_plots)
        except (ValueError, FileNotFoundError) as error:
            print(f"[GAGAL] {error}", file=sys.stderr)
            return 1
    print(f"\nHasil: {out}")
    if args.synthetic:
        print("Catatan: run sintetis hanya menguji jalur; angkanya BUKAN hasil penelitian.")
    else:
        print("Contoh visual memburamkan wajah, tetapi folder results/ tetap tidak boleh di-commit.")
    return 0
