# Panduan Perintah Terminal — pcdface

Semua perintah dijalankan dari **Terminal** (macOS) atau terminal VS Code, satu per satu, dari folder proyek.
Kelompok: 4 peserta (`S01`–`S04`). Foto ada di `data/DATASET-MUSANG-PCD/S01…S04/`.

> **Privasi:** semua isi `data/` dan `results/` berisi wajah dan **tidak pernah** di-commit atau dibagikan.
> Di paper hanya pakai tabel dan grafik; jangan menampilkan foto atau crop wajah.

---

## 0. Setiap kali membuka Terminal

```bash
cd ~/face-Reco-YOLO-OPENCV-
```
```bash
source .venv/bin/activate
```

Pastikan di awal baris muncul `(.venv)`. Tanpa ini, perintah `python -m pcdface …` tidak jalan.

---

## 1. Persiapan awal (sekali saja, di laptop baru)

```bash
python3 -m venv .venv
```
```bash
source .venv/bin/activate
```
```bash
pip install -r requirements.txt
```
```bash
pip install -e .
```
```bash
python -m pcdface download-models
```

Cek bahwa semuanya terpasang dengan benar (tanpa kamera, tanpa data):

```bash
python -m pcdface selftest
```
```bash
python -m pcdface demo --selftest
```

Keduanya harus berakhir dengan **LULUS**.

> Python dari python.org: kalau unduhan model gagal dengan `CERTIFICATE_VERIFY_FAILED`, buka
> `Applications/Python 3.x/Install Certificates.command` sekali, lalu ulangi `download-models`.

---

## 2. Alur utama untuk paper: crop manual → Haar vs YOLO → akurasi

### 2.1 Siapkan crop manual (jawaban benar)

Potong wajah sendiri di **Preview** dari foto di `data/DATASET-MUSANG-PCD/Sxx/`
(seret kotak garis rambut → dagu, pipi → pipi, tekan ⌘K, lalu **File → Export**),
simpan ke `data/crop-manual/Sxx/` dengan nama sama dengan fotonya. Lalu:

```bash
python -m pcdface import-crops --input data/DATASET-MUSANG-PCD
```

- Mencari letak setiap crop manual di foto aslinya (10–20 menit).
- Ringkasan di akhir: tiap peserta sebaiknya punya **≥ 10 crop "diterima"**.
- "TANPA FOTO ASAL" = crop tidak dipotong dari file di folder dataset (mis. dari galeri HP/WhatsApp) → potong ulang dari file di folder.
- Laporan per crop: `results/e9_impor_crop.csv`.

**Alternatif** tanpa aplikasi lain — gambar kotaknya langsung di program
(jalankan **setelah** `import-crops`, karena `import-crops` menulis ulang berkas kotak dari nol):

```bash
python -m pcdface annotate --folder data/DATASET-MUSANG-PCD
```

Tombol: seret mouse = kotak · klik kanan = hapus · `n`/→ berikutnya · `p`/← sebelumnya ·
`g` = lompat ke foto yang belum berkotak · `z` = zoom · `u` = batal · `q` = simpan & keluar.

### 2.2 Jalankan model OpenCV (Haar)

```bash
python -m pcdface eval-folder --input data/DATASET-MUSANG-PCD --detectors haar
```

### 2.3 Jalankan model YOLO (sekaligus membandingkan keduanya)

```bash
python -m pcdface eval-folder --input data/DATASET-MUSANG-PCD --detectors yolo_n
```

### 2.4 Lihat hasil

```bash
open results/e9
```
```bash
cat results/e9/RINGKASAN_E9.md
```

| Untuk paper | Berkas di `results/e9/` | Isi |
|---|---|---|
| Ringkasan semua angka | `RINGKASAN_E9.md` | Semua hasil dalam kalimat |
| **F1 deteksi** | `e9_deteksi.md` | Precision, recall, **F1**, AP, rerata IoU, waktu — pakai baris **IoU 0,5** |
| Uji beda Haar vs YOLO | `e9_selisih_detektor.md` | Interval memuat 0 → "tidak dapat disimpulkan" |
| **Crop manual vs otomatis** | `e9_crop.md` | IoU, geser pusat, rasio ukuran kotak |
| **Akurasi klasifikasi** | `e9_pengenalan.md` | Akurasi LBPH (S01–S04) dari crop manual / Haar / YOLO |
| Grafik | `grafik16`–`grafik19` (.png/.pdf) | F1·P·R·AP, sebaran IoU, konvensi kotak, akurasi |
| Bukti untuk dosen (bukan untuk paper) | `banding_crop/`, `crop/manual/`, `crop/haar/`, `crop/yolo_n/` | Crop berdampingan dengan IoU |

### 2.5 Hanya memperbaiki crop manual (tanpa deteksi ulang)

```bash
python -m pcdface import-crops --input data/DATASET-MUSANG-PCD
```
```bash
python -m pcdface eval-folder --input data/DATASET-MUSANG-PCD --compare-only
```

Ada **foto baru**? Ulangi 2.1 → 2.2 → 2.3 (deteksi harus mencakup foto baru).

---

## 3. Crop otomatis saja (semua foto)

```bash
python -m pcdface crop-faces --input data/DATASET-MUSANG-PCD --detector yolo_n --output results/crop_otomatis/yolo_n
```
```bash
python -m pcdface crop-faces --input data/DATASET-MUSANG-PCD --detector haar --output results/crop_otomatis/haar
```
```bash
open results/crop_otomatis
```

Tambahkan `--margin 0.2` untuk crop yang lebih longgar. Setiap folder punya `crop_wajah.csv` (kotak + skor).

---

## 4. Demo realtime (webcam)

Pertama kali: izinkan kamera untuk Terminal/VS Code di **System Settings → Privacy & Security → Camera**.

```bash
python -m pcdface demo --detector yolo_n
```
```bash
python -m pcdface demo --detector haar
```

Tombol saat demo:

| Tombol | Fungsi |
|---|---|
| `1` `2` `3` `4` atau `d` | Ganti detektor (haar, mp_short, mp_full, yolo_n) |
| `e` | Enhancement: none ↔ CLAHE |
| `r` | Pengenalan identitas LBPH aktif/mati (butuh langkah 5) |
| `s` | Simpan tangkapan ke `results/demo/` |
| `q` / ESC | Keluar |

HUD menampilkan **FPS tampilan** (mengikuti kamera, maks ±30) dan **FPS deteksi**.
YOLO di demo memakai masukan 416 (±30 FPS); eksperimen tetap 640.

```bash
python -m pcdface demo --detector yolo_n --yolo-input 320
```
```bash
python -m pcdface demo --detector yolo_n --yolo-input 640
```
```bash
python -m pcdface demo --detector yolo_n --sync
```

(320 = lebih cepat, wajah jauh lebih sulit · 640 = sama dengan eksperimen, ±15 FPS · `--sync` = tanpa thread.)

---

## 5. Pengenalan wajah di demo dan crop per orang (LBPH)

Latih model LBPH dari semua foto peserta yang berizin (`data/subjects.csv`, kolom `consent_recognition = ya`):

```bash
python -m pcdface enroll --folder data/DATASET-MUSANG-PCD
```

Lalu di demo tekan `r` — wajah diberi kode `S01`…`S04`, wajah lain `unknown`.

Crop otomatis yang langsung dikelompokkan per orang:

```bash
python -m pcdface crop-faces --input data/DATASET-MUSANG-PCD --recognize --output results/crop_per_orang
```

> Model LBPH (`data/recognition/`) adalah templat biometrik: jangan dibagikan atau di-commit.
> Angka akurasi untuk paper diambil dari `eval-folder` (langkah 2), **bukan** dari demo — model
> `enroll` dilatih dengan semua foto, jadi akurasinya terlalu optimistis.

---

## 6. Pemeriksaan dan perawatan data

```bash
python -m pcdface validate --no-images
```
```bash
python -m pcdface forget S03 --dry-run
```

`forget S03` (tanpa `--dry-run`) menghapus data terstruktur satu peserta yang menarik diri dan
model LBPH yang memuatnya. Foto di `data/DATASET-MUSANG-PCD/S03/` dan `data/crop-manual/S03/`
dihapus manual, lalu jalankan ulang langkah 2.

---

## 7. Uji program (untuk pengembang)

```bash
pytest
```
```bash
pytest -m models
```
```bash
python -m pcdface eval-folder --synthetic
```

`--synthetic` memakai foto sintetis dan detektor tiruan — hanya menguji jalur, **angkanya bukan hasil penelitian**.

---

## 8. Eksperimen terkontrol E1–E8 (opsional, butuh data `capture`)

Hanya bila data direkam dengan protokol jarak/cahaya/pose (`capture`) — belum dipakai kelompok ini.

```bash
python -m pcdface run all --synthetic
```
```bash
python -m pcdface report --synthetic
```

---

## 9. GitHub

```bash
git status
```
```bash
git pull
```

Pastikan `git status` **tidak** menampilkan berkas dari `data/` atau `results/` sebelum `git add`.

---

## Masalah umum

| Pesan | Solusi |
|---|---|
| `command not found: python` / `No module named pcdface` | Belum `source .venv/bin/activate` (langkah 0) |
| `model ... belum ada` | `python -m pcdface download-models` |
| `tidak ada foto beranotasi` | Jalankan `import-crops` (2.1) dulu |
| `deteksi ... belum mencakup semua foto` | Ada foto/crop baru → ulangi 2.2 dan 2.3 |
| `TANPA FOTO ASAL` | Crop tidak dipotong dari file di folder dataset → potong ulang dari file itu |
| Kamera tidak terbuka | Izinkan kamera di System Settings → Privacy & Security → Camera |
| FPS demo rendah | Tambah cahaya ruangan (kamera Mac menurunkan FPS saat redup) atau `--yolo-input 320` |
