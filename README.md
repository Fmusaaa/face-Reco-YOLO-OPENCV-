# Deteksi, Crop, dan Pengenalan Wajah: Haar Cascade vs MediaPipe BlazeFace vs YOLO

> **Daftar semua perintah terminal (akurasi, demo, eval, crop):** [docs/PANDUAN_PERINTAH.md](docs/PANDUAN_PERINTAH.md)
> **Dokumentasi lengkap untuk dipelajari (konsep, metrik, cara membaca hasil, FAQ presentasi):** [docs/DOKUMENTASI.md](docs/DOKUMENTASI.md)

Proyek UTS Pengolahan Citra Digital (+ bahan jurnal). Membandingkan **OpenCV Haar Cascade**,
**MediaPipe BlazeFace** (short-range, full-range), dan **YOLOv8-face lewat OpenCV DNN** berdasarkan
jarak, jumlah wajah, pencahayaan, resolusi, kecepatan, pose kepala, ekspresi, penutup wajah, dan
blur gerak; memotong setiap wajah per foto; lalu mengenali **siapa** orangnya dengan **LBPH**
(seperti repo [MariyaSha/FaceRecognition](https://github.com/MariyaSha/FaceRecognition)) — hanya
dengan kode peserta `S01`, `S02`, … dan hanya untuk peserta yang mengizinkan.

Spesifikasi lengkap: [`docs/PRD.md`](docs/PRD.md). Konteks untuk Claude Code: [`CLAUDE.md`](CLAUDE.md).

## Persiapan (sekali)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python -m pcdface download-models
python -m pcdface selftest
```

- Python dari python.org perlu menjalankan `Install Certificates.command` sekali, kalau tidak
  `download-models` gagal dengan `CERTIFICATE_VERIFY_FAILED`.
- **Hanya** `opencv-contrib-python<5` — jangan pasang `opencv-python`, `ultralytics`, atau PyTorch di `.venv`
  yang sama. YOLO dijalankan lewat OpenCV DNN (`yolov8n-face.onnx` ikut diunduh `download-models`).
- Opsional — model repo referensi (`yolov8m-face`, detektor `yolo_m`): `python -m pcdface export-yolo`.
  Alat ini membuat venv terpisah `.venv-yolo-export/` berisi ultralytics (±1 GB), mengekspor `.pt` ke
  `.onnx`, lalu memeriksanya dengan OpenCV DNN. `.venv` utama tidak tersentuh.
- MediaPipe 1.0.1 di macOS berjalan lewat GPU (Metal); delegate CPU-nya crash (PRD §5.2).
- **Windows / Linux:** `delegate: auto` otomatis memakai CPU. Aktivasi venv di Windows:
  `.venv\Scripts\activate`. Jalur ini belum pernah diuji — jalankan `pytest` dan
  `python -m pcdface run all --synthetic` dulu, lalu kabari bila gagal. Angka hasil penelitian
  tetap dijalankan di Mac proyek (PRD §12.2 butir 11).


## Hari pengambilan data

1. Setiap peserta menandatangani [formulir persetujuan](docs/FORMULIR_PERSETUJUAN.md) **versi 4**. Formulir
   berisi nama asli — simpan di luar folder proyek. Bagian 7 (izin pengenalan identitas) terpisah;
   peserta yang sudah menandatangani versi lama perlu mengisi bagian 7 sebelum wajahnya dipakai `enroll`/E8.
2. Isi `data/subjects.csv` — kode peserta dan izinnya saja, **tanpa nama** (lihat [`data/README.md`](data/README.md)).
3. Matikan **Center Stage, Studio Light, Portrait** (Control Center → Video Effects saat kamera aktif).
   Tempel lakban di lantai pada 50, 100, 150, 200, 250, 300 cm, dan titik penanda toleh di dinding
   setinggi mata (30° dan 60°, PRD §6.4).
4. Rekam. Data boleh diambil di beberapa pertemuan — beri satu kode sesi per pertemuan dan rekam
   **seluruh set jarak, cahaya, pose, ekspresi, dan oklusi seorang peserta dalam sesi yang sama** (PRD §6.2).
   Siapkan satu masker dan satu kacamata hitam. Contoh untuk satu peserta (±40 menit):

```bash
SESI=2026-10-01-sore
for d in 50 100 150 200 250 300; do python -m pcdface capture --session $SESI --set jarak --subject S01 --distance $d; done
for l in terang redup backlight; do python -m pcdface capture --session $SESI --set cahaya --subject S01 --lighting $l; done
for d in 100 200; do python -m pcdface capture --session $SESI --set pose --subject S01 --distance $d --pose semua; done
python -m pcdface capture --session $SESI --set ekspresi --subject S01 --expression semua
python -m pcdface capture --session $SESI --set oklusi --subject S01 --occlusion semua
```

   `--pose/--expression/--occlusion semua` merekam semua level berurutan (3 frame per level);
   instruksi berikutnya tampil di bagian atas layar. Kiri/kanan = kiri/kanan **peserta**.

   Multi-wajah — urutan `--subjects` adalah urutan **kiri → kanan di layar** (pratinjau tidak dicerminkan):

```bash
python -m pcdface capture --session $SESI --set multi --formation F5 --subjects S02,S05,S01
python -m pcdface capture --session $SESI --set kosong --count 20
```

   Tombol: SPASI simpan, q keluar. Frame yang bukan 1280×720 ditolak; peserta yang belum terdaftar
   di `subjects.csv` tidak bisa direkam.

## Setelah pengambilan data

```bash
python -m pcdface annotate          # kotak manual: garis rambut → dagu, pipi → pipi, tanpa telinga
python -m pcdface validate          # harus 0 galat sebelum eksperimen
python -m pcdface crop              # ekspor crop + lebar wajah per jarak
python -m pcdface enroll            # latih LBPH dari foto kondisi acuan peserta berizin → data/recognition/
python -m pcdface run all           # E1–E8 (E7 blur simulasi, E8 pengenalan LBPH)
python -m pcdface report            # results/RINGKASAN.md + 15 grafik
python -m pcdface report --examples 4   # contoh gambar; wajah tanpa izin publikasi diburamkan
python -m pcdface demo --detector yolo_n   # demo webcam; 1/2/3/4 atau d = ganti detektor, r = kenali
```

### Crop wajah per foto (YOLO + OpenCV)

```bash
python -m pcdface crop-faces                               # semua foto data/raw/ → results/crop_wajah/
python -m pcdface crop-faces --input foto_kelas/ --margin 0.2
python -m pcdface crop-faces --input foto_kelas/ --recognize   # crop dikelompokkan ke S01/, S02/, …, unknown/
```

Setiap wajah menjadi `<nama foto>_f<N>.jpg` (N urut kiri → kanan) dan dicatat di `crop_wajah.csv`
(kotak, skor, identitas, jarak LBPH). Gaya repo referensi juga didukung: `python -m pcdface enroll
--folder faces/` dengan subfolder `faces/S01/`, `faces/S02/` (nama folder harus kode peserta, bukan nama).

### Foto lepas per peserta: OpenCV vs YOLO, crop manual vs otomatis (E9)

Untuk foto di luar protokol `capture` (mis. foto ponsel dari Drive) di `data/DATASET-MUSANG-PCD/S01/*.jpg`, …:

```bash
# 1. crop manual: potong wajah sendiri di aplikasi apa saja, simpan ke data/crop_manual/S01/001.jpg
#    (nama sama dengan foto asal; wajah kedua di foto yang sama: 001_2.jpg), lalu:
python -m pcdface import-crops --input data/DATASET-MUSANG-PCD
#    (alternatif tanpa aplikasi lain: python -m pcdface annotate --folder data/DATASET-MUSANG-PCD)
python -m pcdface eval-folder --input data/DATASET-MUSANG-PCD --detectors haar     # 2. model OpenCV
python -m pcdface eval-folder --input data/DATASET-MUSANG-PCD --detectors yolo_n   # 3. model YOLO → tabel pembanding
```

Hasil di `results/e9/`: `RINGKASAN_E9.md`, akurasi deteksi (precision/recall/F1/AP + interval),
crop otomatis vs crop manual (IoU, geser, rasio ukuran), akurasi LBPH dengan crop manual vs crop otomatis
(pembagian 70/30 per peserta), grafik 16–19, dan `banding_crop/` (crop manual | Haar | YOLO berdampingan —
berisi wajah, internal saja).

### Segmentasi warna kulit sebagai praproses (E10)

Menguji apakah segmentasi warna kulit menekan false positive Haar (dan YOLO) pada 188 foto E9 yang sama:

```bash
python -m pcdface eval-seg --input data/DATASET-MUSANG-PCD              # ±5 menit, hasil ke results/segmentation/
python -m pcdface eval-seg --input data/DATASET-MUSANG-PCD --no-timing  # tanpa uji waktu
```

Mask kulit: BGR → YCrCb, kulit = 133 ≤ Cr ≤ 173 dan 77 ≤ Cb ≤ 127 (Chai & Ngan, 1999), lalu opening dan closing
dengan elips 5×5, lalu blob < 0,2% luas foto dibuang. Parameter di bagian `skin_segmentation` config dan
ditetapkan sebelum melihat hasil (PRD §12.2 butir 21–26).

| Varian | Definisi |
|---|---|
| `haar`, `yolo_n` | pembanding tanpa segmentasi (sama dengan paper) |
| `haar_segA` | pra-pencarian: Haar hanya dijalankan di kotak tiap blob kulit (+15% tiap sisi, yang bertumpuk digabung) |
| `haar_segB` | pasca-filter: Haar di seluruh foto, lalu kotak dengan proporsi piksel kulit < 0,4 dibuang |
| `yolo_n_segB` | YOLOv8n-face + pasca-filter yang sama |

Hasil: `RINGKASAN_E10.md`, `e10_ringkasan` (TP/FP/FN, P/R Wilson, F1, AP, rata-rata IoU, waktu), `e10_mcnemar`
(per wajah dan per foto ber-FP), `e10_per_subjek`, `e10_wajah_hilang`, `e10_lokasi_fp`, `e10_kulit_wajah`,
`e10_mask_kulit`, `e10_sensitivitas_ambang` (ambang 0,2–0,5, **eksplorasi**), grafik, `contoh_mask/` dan
`contoh_wajah_hilang/` (wajah diburamkan, tetap internal). Penjelasan konsep, kode, dan cara membaca hasil:
[`docs/penjelasan_segmentasi.md`](docs/penjelasan_segmentasi.md).

Rujukan ambang: D. Chai and K. N. Ngan, "Face segmentation using skin-color map in videophone applications,"
*IEEE Trans. Circuits Syst. Video Technol.*, vol. 9, no. 4, pp. 551–564, 1999, doi: 10.1109/76.767122.

Keluaran per eksperimen di `results/<eN>/`: tabel `.csv` + `.md` (interval Wilson / bootstrap),
grafik `.png` 300 dpi + `.pdf`, `config_snapshot.yaml` (config + versi perangkat lunak), `deteksi.jsonl`.

Uji jalur tanpa data asli: `python -m pcdface run all --synthetic && python -m pcdface report --synthetic`
(hasil di `results/synthetic/`, angkanya **bukan** hasil penelitian).

## Privasi

- Nama asli tidak pernah masuk ke folder proyek; hanya kode `S01`, `S02`, ….
- `data/` dan `results/` tidak pernah di-commit (lihat `.gitignore`).
- Peserta menarik diri: `python -m pcdface forget S03` — menghapus foto, foto multi-wajah yang
  memuatnya, crop, metadata, anotasi, barisnya di `subjects.csv`, dan model LBPH bila memuatnya.
  Lalu jalankan ulang `enroll`, `run all`, dan `report`. Foto lepas E9 tidak ditangani `forget`: hapus
  subfolder `data/DATASET-MUSANG-PCD/S03/`, `results/e9_deteksi/`, dan `results/e9/` secara manual, lalu
  jalankan ulang `eval-folder`.
- Model LBPH (`data/recognition/`) adalah templat biometrik: tidak pernah di-commit atau dibagikan.
  Hanya peserta dengan `consent_recognition = ya` yang masuk; `validate` memberi GALAT bila model memuat
  peserta tanpa izin. Wajah yang tidak cocok selalu berlabel `unknown` — sistem tidak pernah menebak nama.

## Tes

```bash
pytest               # tanpa model: metrik (nilai acuan hitungan tangan), alat data, jalur sintetis
pytest -m models     # butuh models/*.tflite + yolov8n-face.onnx; PCDFACE_SMOKE_IMAGE=<foto satu wajah>
```

## Struktur

```
configs/experiment.yaml   semua faktor, level, ambang, seed
src/pcdface/              paket (lihat CLAUDE.md § Peta kode)
tests/                    pytest
data/                     foto, metadata, anotasi — lokal saja
models/                   .tflite, .onnx, .pt (lokal) + checksums.txt
results/                  keluaran eksperimen — lokal saja
```
