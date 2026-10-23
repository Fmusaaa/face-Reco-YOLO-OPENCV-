# Dokumentasi Lengkap — Deteksi Wajah Haar Cascade vs YOLOv8-Face

Dokumen belajar untuk kelompok 3 (S01–S04), UTS Pengolahan Citra Digital + paper.
Isinya dari konsep dasar sampai cara membaca setiap angka. Daftar perintah singkat ada di
[PANDUAN_PERINTAH.md](PANDUAN_PERINTAH.md); spesifikasi teknis lengkap ada di [PRD.md](PRD.md).

> Angka contoh di dokumen ini diambil dari run **21 Oktober 2026** (189 foto). Kalau data atau crop
> berubah lalu pipeline dijalankan ulang, angka di `results/` akan berbeda — selalu pakai yang terbaru.

---

## Daftar isi

1. [Gambaran proyek](#1-gambaran-proyek)
2. [Konsep dasar](#2-konsep-dasar)
3. [Dataset, crop manual, dan etika](#3-dataset-crop-manual-dan-etika)
4. [Alur kerja dari awal sampai akhir](#4-alur-kerja-dari-awal-sampai-akhir)
5. [Referensi perintah](#5-referensi-perintah)
6. [Membaca hasil: setiap tabel dan grafik](#6-membaca-hasil-setiap-tabel-dan-grafik)
7. [Hasil penelitian saat ini](#7-hasil-penelitian-saat-ini)
8. [Peta kode](#8-peta-kode)
9. [Konfigurasi `configs/experiment.yaml`](#9-konfigurasi-configsexperimentyaml)
10. [Keputusan desain dan keterbatasan](#10-keputusan-desain-dan-keterbatasan)
11. [Masalah umum](#11-masalah-umum)
12. [Persiapan presentasi: pertanyaan yang mungkin ditanyakan](#12-persiapan-presentasi-pertanyaan-yang-mungkin-ditanyakan)
13. [Glosarium](#13-glosarium)
14. [Referensi](#14-referensi)

---

## 1. Gambaran proyek

### 1.1 Apa yang dikerjakan

Program ini membandingkan dua **detektor wajah**, yaitu program yang mencari *di mana* letak wajah pada foto:

| | Haar Cascade | YOLOv8-face |
|---|---|---|
| Jenis | Metode klasik (2001) | *Deep learning* / CNN (2023) |
| Dari mana | Bawaan pustaka OpenCV | Bobot pralatih komunitas (derronqi/yolov8-face), dijalankan lewat modul DNN OpenCV |
| Dilatih ulang? | Tidak | Tidak |
| Kode di proyek | `src/pcdface/detection/haar.py` | `src/pcdface/detection/yolo.py` |

Keduanya dinilai terhadap **crop manual** — potongan wajah yang kalian buat sendiri dengan tangan.
Crop manual dianggap jawaban benar (*ground truth*).

### 1.2 Tiga pertanyaan penelitian

1. Seberapa akurat kedua detektor? → *precision, recall, F1, AP*, akurasi per foto.
2. Seberapa mirip kotak detektor dengan crop manual? → IoU, pergeseran pusat *d*, rasio luas *s*.
3. Seberapa cepat? → milidetik per foto dan foto per detik di CPU.

Tambahan (masih tersedia di program, tidak wajib di paper deteksi): **pengenalan identitas LBPH** —
setelah wajah dicrop, siapa orangnya (S01, S02, S03, S04)? Ini yang dimaksud dosen dengan
"1 label = 1 mahasiswa … untuk uji coba klasifikasi".

### 1.3 Hasil singkat (run 21 Oktober)

| | Haar Cascade | YOLOv8-face |
|---|---|---|
| F1-score | 0,776 | **0,995** |
| Akurasi per foto | 66,1 % | **98,9 %** |
| Rata-rata IoU dengan crop manual | 0,707 | **0,872** |
| Kecepatan (resolusi asli) | **21,0 ms → 48 foto/detik** | 27,8 ms → 36 foto/detik |

Kesimpulan satu kalimat: **YOLOv8-face jauh lebih akurat; Haar sedikit lebih cepat pada foto
kecil, tetapi keunggulannya hilang pada foto besar.**

---

## 2. Konsep dasar

### 2.1 Citra digital

- Foto = matriks piksel. Foto 1440×960 punya 1.382.400 piksel.
- OpenCV menyimpan warna dalam urutan **BGR** (bukan RGB). Haar bekerja pada citra **abu-abu**
  (*grayscale*); YOLO memakai citra berwarna.
- **Resolusi** memengaruhi kecepatan Haar (lihat §2.12). Dataset kalian sebagian besar 1440×960
  (178 dari 189 foto), sisanya foto ponsel yang lebih besar (sampai 4032×3024).

### 2.2 Deteksi, crop, dan pengenalan — tiga hal berbeda

```
foto ──► DETEKSI ──► kotak [x, y, w, h] ──► CROP ──► potongan wajah ──► PENGENALAN ──► "S02"
         (Haar / YOLO)                     (OpenCV)                     (LBPH)
```

- **Deteksi**: mencari letak wajah → keluarannya kotak (*bounding box*) dan (kadang) skor keyakinan.
  Labelnya hanya satu kelas: "wajah".
- **Crop**: memotong isi kotak dari foto.
- **Pengenalan / klasifikasi**: menebak *siapa* orangnya dari potongan wajah. Labelnya per orang (S01–S04).

LBPH **tidak** mendeteksi atau memotong wajah; ia hanya mengenali.

### 2.3 Haar Cascade (Viola–Jones, 2001)

Cara kerjanya:

1. **Fitur Haar-like** — pola kotak terang–gelap (mis. area mata lebih gelap dari pipi). Nilai fitur =
   jumlah piksel area putih − jumlah piksel area hitam.
2. **Citra integral** — trik agar jumlah piksel di kotak mana pun bisa dihitung dengan 4 operasi, sehingga
   ribuan fitur bisa dievaluasi cepat.
3. **AdaBoost** — memilih fitur-fitur paling berguna dari ratusan ribu kandidat.
4. **Cascade (bertingkat)** — puluhan tahap; jendela yang jelas bukan wajah langsung ditolak di tahap awal.
   Inilah yang membuatnya cepat.
5. **Jendela geser + piramida citra** — jendela 24×24 digeser ke seluruh foto, lalu foto diperkecil
   berulang-ulang (faktor `scaleFactor`) supaya wajah besar juga tertangkap.

Parameter yang dipakai (dari config):

| Parameter | Nilai | Arti |
|---|---|---|
| Model | `haarcascade_frontalface_default.xml` | Dilatih untuk **wajah tampak depan** |
| `scaleFactor` | 1,1 | Tiap tingkat piramida foto diperkecil 10% |
| `minNeighbors` | 5 | Kandidat diterima bila ditemukan ≥ 5 jendela bertetangga (mengurangi deteksi palsu) |
| `minSize` | 30×30 px | Wajah lebih kecil diabaikan |
| `equalize` | ya | Histogram abu-abu diratakan dulu (`equalizeHist`) agar tahan beda kecerahan |

Kelemahan: tidak punya skor keyakinan bawaan, kotaknya **selalu persegi**, dan mudah gagal bila wajah
menoleh, menunduk/mendongak, atau tertutup — karena model dilatih pada wajah frontal.

Untuk kurva PR, Haar diberi skor dari `detectMultiScale3(outputRejectLevels=True)` → `levelWeights`
(seberapa yakin tahap terakhir cascade). Skor ini **bukan probabilitas** (lihat §10).

### 2.4 YOLOv8-face

- **YOLO** = *You Only Look Once*: CNN yang memprediksi semua kotak dalam **satu kali** proses jaringan.
- **YOLOv8-face** = arsitektur YOLOv8 (Ultralytics) yang dilatih pada **WIDER FACE** — 32 ribu foto
  dengan 393 ribu wajah berbagai ukuran, pose, dan oklusi. Itu sebabnya ia tahan wajah menoleh.
- Varian yang dipakai: **YOLOv8n-face** (*nano*, paling ringan, ±3 juta parameter).

Langkah di program (`detection/yolo.py`):

1. **Letterbox** — foto diperkecil dengan rasio tetap dan diberi pinggiran abu-abu sampai **640×640**.
   Semua foto, sekecil atau sebesar apa pun, menjadi 640×640 → waktu proses YOLO hampir tetap.
2. **Inferensi** lewat `cv2.dnn.readNetFromONNX` (OpenCV DNN, di CPU). Model berupa berkas `.onnx`.
3. **Dekode** keluaran pada tiga skala grid (stride 8, 16, 32) — kotak dihitung dengan DFL
   (*distribution focal loss*): setiap sel memprediksi jarak ke 4 tepi kotak.
4. **Ambang keyakinan 0,25** — kandidat berskor ≤ 0,25 dibuang.
5. **NMS 0,7** (*non-maximum suppression*) — kotak yang saling tumpang tindih IoU > 0,7 disisakan satu
   (skor tertinggi).

Kenapa **tidak** memakai paket `ultralytics`? Paket itu menarik PyTorch dan `opencv-python` yang
merusak `opencv-contrib-python` proyek (CLAUDE.md aturan #3). Jadi YOLO dijalankan murni dengan OpenCV.

### 2.5 Kotak dan IoU

Kotak ditulis `[x, y, w, h]`: pojok kiri-atas (x, y), lebar w, tinggi h, dalam piksel.

**IoU** (*Intersection over Union*) mengukur seberapa tumpang tindih dua kotak:

```
IoU = luas irisan ÷ luas gabungan          (0 = tidak bersentuhan, 1 = sama persis)
```

Contoh hitung: kotak manual `[100, 100, 100, 100]`, kotak detektor `[130, 140, 100, 100]`.

- Irisan: lebar 200 − 130 = 70, tinggi 200 − 140 = 60 → **4.200**
- Gabungan: 10.000 + 10.000 − 4.200 = **15.800**
- IoU = 4.200 ÷ 15.800 = **0,27** → di bawah 0,5 → **bukan** deteksi benar.

Ambang **IoU ≥ 0,5** adalah standar PASCAL VOC dan dipakai di seluruh penelitian ini.

### 2.6 Mencocokkan kotak: TP, FP, FN

Per foto, setiap kotak detektor dipasangkan dengan paling banyak satu kotak manual (satu-ke-satu),
mulai dari pasangan dengan IoU tertinggi (`evaluation/matching.py::match_greedy`):

| Istilah | Arti | Contoh |
|---|---|---|
| **TP** (*true positive*) | Kotak detektor cocok dengan wajah manual (IoU ≥ 0,5) | Wajah ditemukan dengan benar |
| **FP** (*false positive*) | Kotak detektor tanpa pasangan | Haar mengira pola di dinding adalah wajah |
| **FN** (*false negative*) | Wajah manual tanpa pasangan | Wajah terlewat, atau kotaknya terlalu meleset |

Catatan: kotak yang meleset (IoU < 0,5) dihitung **dua kali salah** — 1 FP (kotaknya) dan 1 FN (wajahnya).

### 2.7 Precision, recall, F1 — dengan angka Haar kalian

Haar: TP = 144, FP = 38, FN = 45.

```
Precision = TP / (TP + FP) = 144 / 182 = 0,791   → dari semua kotak Haar, 79% benar wajah
Recall    = TP / (TP + FN) = 144 / 189 = 0,762   → dari semua wajah, 76% ditemukan
F1        = 2·TP / (2·TP + FP + FN) = 288 / 371 = 0,776   → rata-rata harmonik precision & recall
```

- Precision tinggi = jarang salah tunjuk. Recall tinggi = jarang melewatkan wajah.
- F1 tinggi hanya bila **keduanya** tinggi.

### 2.8 Kurva precision–recall dan AP

Detektor yang punya skor bisa diurutkan dari kotak paling yakin ke paling ragu. Setiap kali ambang skor
diturunkan, recall naik tetapi precision biasanya turun. Plot semua pasangan (recall, precision) =
**kurva PR**.

**AP** (*average precision*) = luas di bawah kurva PR (interpolasi semua titik, PASCAL VOC). AP = 1 berarti
semua wajah ditemukan sebelum ada satu pun deteksi palsu.

Penting: kurva PR dibuat dari **run terpisah dengan ambang rendah** (YOLO keyakinan 0,05; Haar
`minNeighbors` 0 + NMS 0,3), supaya kurvanya lengkap. P, R, F1 tetap dari run titik operasi
(parameter bawaan). Mencampur keduanya dilarang (CLAUDE.md aturan #7).

### 2.9 Akurasi per foto

Akurasi klasik `(TP + TN) / semua` **tidak bisa** dipakai untuk deteksi, karena *true negative*
("bukan wajah yang benar ditolak") tidak terhitung — ada jutaan jendela bukan wajah di setiap foto.

Sebagai gantinya: **akurasi per foto** = proporsi foto yang **semua wajahnya terdeteksi dan tanpa
deteksi palsu**. Haar 125/189 = 66,1%; YOLO 187/189 = 98,9%.

### 2.10 Interval kepercayaan 95%

Angka seperti `0,762 [0,696; 0,817]` artinya: perkiraan terbaik 0,762, dan dengan keyakinan 95% nilai
sebenarnya ada di antara 0,696 dan 0,817. Makin sedikit data, makin lebar intervalnya.

- **Wilson** (untuk proporsi seperti precision, recall, akurasi):

  ```
  pusat ± lebar = ( p̂ + z²/2n ± z·√( p̂(1−p̂)/n + z²/4n² ) ) / (1 + z²/n),   z = 1,96
  ```

  Lebih akurat daripada rumus biasa `p̂ ± 1,96·√(p̂(1−p̂)/n)`, terutama bila p̂ dekat 0 atau 1
  (YOLO recall 1,000 tetap punya batas bawah 0,980, bukan 1,000 [1,000; 1,000]).
- **Bootstrap per subjek** (untuk F1 dan AP): data diambil ulang per orang ribuan kali. Dengan hanya
  4 orang, intervalnya lebar — wajar.
- **Selisih berpasangan**: "Haar − YOLO" dihitung pada foto yang sama. Kalau interval selisih **tidak
  memuat 0**, perbedaannya meyakinkan ("berbeda"). Kalau memuat 0 → "tidak dapat disimpulkan".

### 2.11 Kemiripan kotak: IoU, d, s

Dihitung hanya pada pasangan TP:

| Ukuran | Rumus | Arti | Haar | YOLO |
|---|---|---|---|---|
| Rata-rata IoU | rerata IoU pasangan TP | Makin dekat 1 makin mirip crop manual | 0,707 | 0,872 |
| *d* | jarak pusat kotak ÷ lebar kotak manual | Pergeseran pusat; 0,10 = meleset 10% lebar wajah | 0,104 | 0,050 |
| *s* | luas kotak detektor ÷ luas kotak manual | > 1 = lebih besar, < 1 = lebih kecil | 1,057 | 0,957 |

Haar kotaknya **persegi** sedangkan wajah (crop manual) lebih tinggi daripada lebarnya, jadi IoU Haar
selalu tertahan meski wajahnya ketemu.

### 2.12 Kecepatan

- **Pemanasan**: proses pertama (memuat model ke cache) tidak dihitung.
- **5 pengulangan per foto, ambil median** → tahan terhadap gangguan sesaat.
- **Median** = waktu "khas"; **p90** = 90% foto selesai di bawah angka ini (gambaran foto yang berat).
- **Foto per detik** = 1000 ÷ median ms. ≥ 30 dianggap *real-time*.

Kenapa YOLO hampir tetap ±28 ms di semua resolusi? Karena semua foto di-letterbox ke 640×640.
Kenapa Haar makin lambat di foto besar? Karena Haar memindai foto di resolusi aslinya — jumlah jendela
naik sebanding luas foto. Di 640 px Haar 6,7 ms; di 1920 px 31,5 ms (lebih lambat dari YOLO).

### 2.13 Template matching (cara program membaca crop manual kalian)

Crop manual adalah berkas gambar terpisah. Untuk menghitung IoU, program perlu tahu **di mana** potongan
itu berada di foto asli. Caranya `cv2.matchTemplate` (TM_CCOEFF_NORMED): crop digeser di atas foto dan
dihitung kemiripannya (−1 sampai 1) di setiap posisi. Posisi dengan skor tertinggi = letak crop.

- Dicoba di banyak skala (0,25–4×) dan 4 rotasi → crop yang diperkecil atau berputar tetap ketemu.
- Diterima bila skor **≥ 0,9**. Crop yang benar biasanya 0,99+; potongan dari foto lain ±0,7–0,8.
- Ditolak bila kotaknya ≥ 90% luas foto (foto utuh yang lupa dipotong).
- Satu wajah di satu foto hanya untuk satu crop (sisanya "duplikat").

### 2.14 LBPH (pengenalan identitas, opsional)

*Local Binary Pattern Histogram*: wajah diubah ke abu-abu 200×200, setiap piksel dibandingkan dengan 8
tetangganya → kode 8-bit tekstur lokal; wajah dibagi grid 8×8 dan histogram tiap sel digabung. Dua wajah
dibandingkan dengan jarak antar-histogram; jarak > 65 → `unknown`. LBPH bergantung pada **posisi**
sel grid, jadi crop yang meleset menurunkan akurasinya — inilah alasan crop manual vs otomatis penting.

---

## 3. Dataset, crop manual, dan etika

### 3.1 Struktur folder data

```
data/
├── DATASET-MUSANG-PCD/        foto asli, satu subfolder per orang (nama = kode)
│   ├── S01/001.JPG …          54 foto
│   ├── S02/…                  40 foto
│   ├── S03/…                  51 foto
│   └── S04/…                  48 foto
├── crop-manual/               crop yang kalian potong sendiri (nama berkas bebas)
│   └── S01/ … S04/
├── annotations/
│   └── folder_DATASET-MUSANG-PCD.json   kotak manual hasil import-crops: {"S01/001.JPG": [[x, y, w, h]]}
├── subjects.csv               kode + izin (penelitian, publikasi, pengenalan)
└── recognition/               model LBPH (templat biometrik) — jangan dibagikan
```

Isi `data/` dan `results/` **tidak pernah** masuk GitHub (`.gitignore`), karena berisi wajah.

### 3.2 Aturan crop manual

- Batas atas **garis tumbuh rambut**, bawah **ujung dagu**, kiri-kanan **tepi pipi**, tanpa telinga dan leher.
- Potong dari berkas di `data/DATASET-MUSANG-PCD/Sxx/` (bukan dari galeri HP/WhatsApp — versi berbeda tidak cocok).
- Di Preview: seret kotak → ⌘K → **File → Export** ke `data/crop-manual/Sxx/` (jangan ⌘S, itu menimpa foto asli).
- Satu file per wajah. Foto berisi dua orang → dua file crop.

### 3.3 Etika dan privasi

- Semua subjek adalah anggota kelompok sendiri dan menandatangani formulir persetujuan
  (`docs/FORMULIR_PERSETUJUAN.md`).
- Identitas hanya kode **S01–S04**; nama asli tidak ditulis di kode, berkas, atau paper.
- `subjects.csv` mencatat izin publikasi wajah = **tidak**, jadi semua gambar di paper **diburamkan**
  (`gambar5_contoh.png`). Kalau ingin menampilkan wajah jelas, isi dulu izin publikasi di formulir, lalu
  ubah kolom `consent_publication` menjadi `ya`.
- Dasar hukum: UU No. 27 Tahun 2022 tentang Pelindungan Data Pribadi — gambar wajah termasuk data
  biometrik (data pribadi spesifik).

---

## 4. Alur kerja dari awal sampai akhir

```
 foto asli (DATASET-MUSANG-PCD)           crop tangan (crop-manual)
          │                                         │
          │                  ┌──────────────────────┘
          ▼                  ▼
   ┌─────────────────────────────────┐
   │ 1. import-crops                 │  cari letak setiap crop di foto asli (template matching)
   └─────────────────────────────────┘  → kotak manual (ground truth)
          │
          ▼
   ┌─────────────────────────────────┐
   │ 2. eval-folder --detectors haar │  Haar mendeteksi semua foto → disimpan
   │ 3. eval-folder --detectors yolo_n│ YOLO mendeteksi semua foto → disimpan + dibandingkan
   └─────────────────────────────────┘  → results/e9/ (P/R/F1/AP, crop, LBPH, grafik 16–19)
          │
          ▼
   ┌─────────────────────────────────┐
   │ 4. paper-e9                     │  tabel 3–10 + gambar 2–11 untuk paper, ukur kecepatan
   └─────────────────────────────────┘  → results/e9/paper/
```

Perintahnya (dari folder proyek, setelah `source .venv/bin/activate`):

```bash
python -m pcdface import-crops --input data/DATASET-MUSANG-PCD
```
```bash
python -m pcdface eval-folder --input data/DATASET-MUSANG-PCD --detectors haar
```
```bash
python -m pcdface eval-folder --input data/DATASET-MUSANG-PCD --detectors yolo_n
```
```bash
python -m pcdface paper-e9 --input data/DATASET-MUSANG-PCD
```

Kapan harus mengulang apa:

| Yang berubah | Ulangi langkah |
|---|---|
| Crop manual diperbaiki / ditambah | 1 → `eval-folder --compare-only` → 4 |
| Foto baru ditambahkan | 1 → 2 → 3 → 4 |
| Hanya ingin grafik/tabel ulang | 4 |

`paper-e9` mengukur kecepatan — jalankan ketika laptop tidak sedang menjalankan program berat lain.

---

## 5. Referensi perintah

Semua perintah: `python -m pcdface <perintah> [opsi]`. Bantuan: `python -m pcdface <perintah> --help`.

| Perintah | Fungsi | Opsi penting |
|---|---|---|
| `selftest` | Uji metrik dan jalur tanpa kamera/model | `-v` |
| `download-models` | Unduh model `.tflite` dan `yolov8n-face.onnx` (dengan SHA-256) | — |
| `import-crops` | Crop tangan → kotak manual | `--input`, `--crops` (bawaan `data/crop_manual` atau `data/crop-manual`) |
| `annotate --folder` | Alternatif: gambar kotak manual di jendela program | `--folder`, `--start`, `--display-scale` |
| `eval-folder` | Deteksi + bandingkan dengan kotak manual (E9) | `--detectors haar,yolo_n`, `--compare-only`, `--no-crops`, `--no-plots`, `--synthetic` |
| `paper-e9` | Tabel 3–10 dan gambar 2–11 untuk paper | `--no-timing` (lewati ukur waktu) |
| `crop-faces` | Crop otomatis semua foto | `--detector`, `--output`, `--margin`, `--recognize` |
| `demo` | Demo webcam realtime | `--detector`, `--yolo-input 416`, `--sync`, `--enhance clahe` |
| `enroll` | Latih LBPH untuk demo tombol `r` | `--folder data/DATASET-MUSANG-PCD` |
| `validate` | Periksa konsistensi data | `--no-images` |
| `forget` | Hapus data satu subjek | `--dry-run`, `--yes` |
| `run`, `report`, `capture`, `crop`, `export-yolo` | Eksperimen terkontrol E1–E8 (belum dipakai kelompok ini) | — |

Uji program: `pytest` (162 tes tanpa model) dan `pytest -m models` (tes yang memakai berkas model).

---

## 6. Membaca hasil: setiap tabel dan grafik

### 6.1 `results/e9_impor_crop.csv` — hasil import-crops

| Kolom | Arti |
|---|---|
| `crop` | Berkas crop tangan |
| `foto` | Foto asal yang ditemukan program (bisa beda nomor dengan nama crop!) |
| `x, y, w, h` | Letak crop di foto asal (piksel) |
| `skor` | Kemiripan template (≥ 0,9 diterima) |
| `skala` | Ukuran di foto ÷ ukuran berkas crop (1,0 = tidak diubah ukurannya) |
| `rotasi` | Derajat rotasi yang dibutuhkan (0 = tegak) |
| `status` | `diterima` · `duplikat` (wajah itu sudah punya crop lain — tidak error) · `tidak ada foto asal` (crop dari foto yang tidak ada di dataset) · `ditolak: belum dipotong` (foto utuh) |

Hitung status: `cut -d, -f10 results/e9_impor_crop.csv | cut -d' ' -f1 | sort | uniq -c`

### 6.2 `results/e9/` — hasil eval-folder

| Berkas | Isi |
|---|---|
| `RINGKASAN_E9.md` | Semua angka dalam kalimat |
| `e9_deteksi.md` | P, R, F1, AP, IoU, waktu — baris **iou 0,5** adalah hasil utama; 0,3 dan 0,4 uji sensitivitas |
| `e9_selisih_detektor.md` | Selisih Haar − YOLO dengan interval; "berbeda" = meyakinkan |
| `e9_crop.md`, `e9_crop_per_wajah.csv` | Kemiripan crop otomatis vs manual |
| `e9_pengenalan.md` | Akurasi LBPH (rank-1, DIR) per sumber crop |
| `grafik16`–`grafik19` | Akurasi deteksi, IoU crop, konvensi kotak, akurasi pengenalan |
| `crop/`, `banding_crop/` | Gambar crop manual | Haar | YOLO (berisi wajah — internal) |

### 6.3 `results/e9/paper/` — bahan paper

| Berkas | Untuk | Cara membaca |
|---|---|---|
| `tabel3_kinerja` | Tabel kinerja utama | TP/FP/FN + P, R (interval Wilson), F1, AP |
| `tabel4_kesesuaian` | Kemiripan kotak | rata-rata IoU ± SD, median *d* dan *s* (dengan kuartil) |
| `tabel5_waktu` | Kecepatan resolusi asli | median, p90, foto/detik |
| `tabel6_per_subjek` | Kinerja per orang | cari subjek yang paling sulit |
| `tabel7_akurasi_foto` | Akurasi per foto | foto benar ÷ semua foto |
| `tabel8_kecepatan_resolusi` | Kecepatan pada 640/1280/1920 px | perbandingan adil di resolusi sama |
| `tabel9_dataset` | Deskripsi dataset | jumlah foto, wajah, ukuran wajah per subjek |
| `tabel10_recall_ukuran` | Recall per ukuran wajah | kuartil Q1 (wajah terkecil) … Q4 (terbesar) |
| `gambar2_kurva_pr` | Kurva PR | makin tinggi dan ke kanan makin baik; titik = titik operasi |
| `gambar3_histogram_iou` | Sebaran IoU | batang di kanan garis 0,5 = kotak tepat |
| `gambar4_recall_subjek` | Recall per orang | galat = Wilson 95% |
| `gambar5_contoh.png` | Contoh deteksi | hijau = manual, biru = Haar, oranye = YOLO; wajah diburamkan |
| `gambar6_metrik` | Ringkasan P, R, F1, AP, akurasi | grafik utama perbandingan akurasi |
| `gambar7_f1_subjek` | F1 per orang | |
| `gambar8_kecepatan` | ms dan foto/detik di 4 resolusi | garis putus = 30 foto/detik (real-time) |
| `gambar9_sebaran_waktu` | Sebaran waktu tiap foto | kotak = kuartil, titik = foto |
| `gambar10_dataset` | Jumlah foto dan ukuran wajah per orang | |
| `gambar11_recall_ukuran` | Recall per kuartil ukuran wajah | |
| `tp_per_pasangan`, `waktu_per_citra` | Data mentah untuk audit | |

Tiap tabel ada dalam `.md` (dibaca, koma desimal) dan `.csv` (diolah, titik desimal). Tiap grafik ada
dalam `.png` (300 dpi) dan `.pdf` (vektor, pakai ini di Word bila bisa).

---

## 7. Hasil penelitian saat ini

Run 21 Oktober 2026 · 193 foto, 189 punya crop manual (189 wajah) · 4 subjek · MacBook Air M4 (CPU),
macOS 27.0, Python 3.14.0, OpenCV 4.14.0.

### 7.1 Kinerja deteksi (IoU ≥ 0,5)

| Detektor | TP | FP | FN | Precision [IK 95%] | Recall [IK 95%] | F1 | AP | Akurasi per foto |
|---|---|---|---|---|---|---|---|---|
| Haar Cascade | 144 | 38 | 45 | 0,791 [0,726; 0,844] | 0,762 [0,696; 0,817] | 0,776 | 0,594 | 0,661 [0,591; 0,725] |
| YOLOv8-face | 189 | 2 | 0 | 0,990 [0,963; 0,997] | 1,000 [0,980; 1,000] | 0,995 | 1,000 | 0,989 [0,962; 0,997] |

Selisih F1 Haar − YOLO = −0,218 [−0,360; −0,150] → **berbeda meyakinkan** (bootstrap berpasangan per subjek).

### 7.2 Kemiripan kotak (pasangan TP)

| Detektor | Pasangan TP | Rata-rata IoU ± SD | Median *d* | Median *s* |
|---|---|---|---|---|
| Haar Cascade | 144 | 0,707 ± 0,061 | 0,104 | 1,057 |
| YOLOv8-face | 189 | 0,872 ± 0,055 | 0,050 | 0,957 |

Kotak YOLO meleset rata-rata 5% lebar wajah dan 4% lebih kecil dari crop manual; Haar meleset 10% dan
6% lebih besar (serta persegi).

### 7.3 Kecepatan (CPU, median ms per foto → foto per detik)

| Sisi terpanjang | Haar | YOLOv8-face |
|---|---|---|
| Asli (umumnya 1440) | 21,0 ms → 48 | 27,8 ms → 36 |
| 640 px | 6,7 ms → 150 | 27,7 ms → 36 |
| 1280 px | 17,5 ms → 57 | 27,9 ms → 36 |
| 1920 px | 31,5 ms → 32 | 27,8 ms → 36 |

### 7.4 Per subjek (F1)

| | S01 | S02 | S03 | S04 |
|---|---|---|---|---|
| Haar | 0,800 | **0,508** | 0,849 | 0,851 |
| YOLOv8-face | 0,991 | 0,986 | 1,000 | 1,000 |

S02 paling sulit bagi Haar (recall 0,444). YOLO stabil di semua subjek.

### 7.5 Recall menurut ukuran wajah

YOLO 1,000 di semua kuartil. Haar 0,71–0,87 tanpa pola naik-turun yang jelas → kegagalan Haar di dataset
ini **bukan** karena wajah kecil (wajah semua cukup besar, ±29% lebar foto), melainkan faktor lain
(pose, ekspresi, cahaya) — yang tidak dicatat sebagai label sehingga hanya bisa dibahas dari contoh.

### 7.6 Pengenalan LBPH (tambahan)

Pembagian 70% latih / 30% uji per subjek (56 foto uji): akurasi rank-1 crop manual 0,911, crop YOLO
0,857, crop Haar 0,679 (13 wajah uji tidak terdeteksi Haar). Selisih manual − Haar meyakinkan; manual −
YOLO tidak dapat disimpulkan → crop YOLO hampir setara crop manual untuk pengenalan.

### 7.7 Cara menuliskannya di paper

- **Jangan** menulis "YOLO pasti lebih baik" tanpa interval; tulis angka + interval, dan sebut uji selisih.
- Kecepatan: "Haar lebih cepat pada citra beresolusi rendah–sedang (±1,3× pada resolusi asli, ±4× pada
  640 px), tetapi waktu YOLO tetap ±28 ms berapa pun resolusinya sehingga pada 1920 px YOLO justru
  sedikit lebih cepat (27,8 vs 31,5 ms)."
- Keterbatasan wajib: 4 subjek dari satu kelompok, foto tidak dikontrol, tanpa label pose/cahaya,
  satu perangkat, AP Haar memakai levelWeights.

---

## 8. Peta kode

```
src/pcdface/
├── cli.py                     daftar perintah python -m pcdface …
├── config.py, paths.py        membaca configs/experiment.yaml dan lokasi folder
├── boxes.py                   tipe Box (x, y, w, h), potong ke batas citra, urut kiri→kanan
├── detection/
│   ├── base.py                DetectionResult(boxes, scores, elapsed_ms, …) — format keluaran semua detektor
│   ├── haar.py                Haar Cascade: detectMultiScale (titik operasi) / detectMultiScale3 (skor)
│   ├── yolo.py                YOLOv8-face lewat OpenCV DNN: letterbox, dekode DFL, NMS
│   ├── mediapipe_detector.py  BlazeFace (dipakai eksperimen E1–E8 dan demo)
│   ├── fake.py                detektor tiruan untuk tes
│   └── registry.py            nama detektor → objek detektor sesuai config
├── evaluation/
│   ├── matching.py            IoU, pencocokan greedy (titik operasi) dan per skor (AP)
│   ├── operating_point.py     TP/FP/FN, precision, recall, F1
│   ├── average_precision.py   kurva PR dan AP
│   └── stats.py               interval Wilson, bootstrap per kelompok, selisih berpasangan
├── experiments/
│   ├── common.py              Record (hasil satu detektor pada satu foto), ringkasan metrik
│   ├── e9_folder.py           E9: deteksi foto lepas, crop manual vs otomatis, LBPH 70/30
│   └── e1…e8, runner.py       eksperimen terkontrol (butuh data capture)
├── recognition/lbph.py        LBPH cv2.face: latih, prediksi, izin, simpan/muat
├── reporting/                 tabel (CSV+MD), grafik, ringkasan
└── tools/
    ├── import_crops.py        crop tangan → kotak manual (template matching)
    ├── eval_folder.py         perintah eval-folder
    ├── paper_e9.py            perintah paper-e9 (tabel 3–10, gambar 2–11)
    ├── annotate.py            gambar kotak manual di jendela
    ├── crop_faces.py          crop otomatis semua foto
    ├── demo_realtime.py       demo webcam (thread deteksi, HUD FPS)
    └── enroll.py, validate.py, forget.py, download_models.py, …
tests/                         162 tes otomatis (pytest)
```

Jalur satu foto di `eval-folder`: `e9_folder.load_folder` → `detect_photos` (per detektor) →
disimpan di `results/e9_deteksi/<detektor>_<mode>.jsonl` → `operating_summary` / `ap_summary` →
`crop_agreement` → `recognize` → tabel + grafik.

---

## 9. Konfigurasi `configs/experiment.yaml`

Semua angka penting diatur di sini (tidak ada angka "tersembunyi" di kode). Yang relevan untuk E9:

| Kunci | Nilai | Fungsi |
|---|---|---|
| `detectors.haar.*` | 1,1 · 5 · 30×30 · equalize | Parameter Haar (§2.3) |
| `detectors.yolo_n.*` | 640 · 0,25 · NMS 0,7 · max 300 | Parameter YOLO (§2.4) |
| `evaluation.iou_primary` | 0,5 | Ambang TP |
| `evaluation.iou_sensitivity` | 0,3 · 0,4 | Uji sensitivitas konvensi kotak |
| `evaluation.ap_run.*` | YOLO 0,05 · Haar minNeighbors 0, NMS 0,3 | Run ambang rendah untuk kurva PR |
| `experiments.e9.detectors` | haar, yolo_n | Detektor bawaan eval-folder |
| `experiments.e9.train_fraction` | 0,7 | Pembagian latih/uji LBPH |
| `experiments.e9.manual_crop_min_score` | 0,9 | Ambang template matching |
| `experiments.e9.manual_crop_max_area` | 0,9 | Crop ≥ 90% foto = belum dipotong |
| `experiments.e9.timing_*` | 1 pemanasan · 5 ulangan · 640/1280/1920 | Protokol kecepatan |
| `recognition.*` | 200×200 · radius 1 · 8 tetangga · grid 8×8 · ambang 65 | LBPH |
| `demo.yolo_input_size` | 416 | YOLO di demo (lebih cepat; eksperimen tetap 640) |
| `seed` | 42 | Pengacakan yang bisa diulang |

---

## 10. Keputusan desain dan keterbatasan

| Keputusan | Alasan |
|---|---|
| Kedua detektor pralatih, tanpa pelatihan ulang | Membandingkan "siap pakai"; data 4 orang terlalu sedikit untuk melatih |
| Semua foto jadi data uji deteksi (tanpa split) | Detektor tidak dilatih pada data ini, jadi tidak ada kebocoran |
| YOLO lewat OpenCV DNN, bukan ultralytics | Menjaga satu pustaka (OpenCV) dan menghindari konflik paket |
| Kurva PR dari run terpisah | Kurva lengkap tanpa mengubah metrik titik operasi |
| Interval kepercayaan di semua proporsi | Dengan 189 foto, selisih kecil bisa kebetulan |
| Crop manual dicari dengan template matching | Memenuhi ketentuan dosen (crop tangan) sekaligus mendapat koordinat untuk IoU |
| Ambang template 0,9 | Dari impor pertama: pasangan benar ≥ 0,99, salah 0,80–0,83 |

Keterbatasan yang perlu disebut di paper:

1. Hanya 4 subjek dari satu kelompok — hasil belum tentu berlaku pada populasi lain.
2. Foto tidak dikontrol dan **tanpa label kondisi** (pose, cahaya, ekspresi) — analisis per kondisi tidak
   bisa dilakukan; pembahasan penyebab kegagalan Haar hanya dari contoh.
3. **AP Haar memakai levelWeights** yang bukan probabilitas; titik operasi Haar bahkan berada di atas
   kurva PR-nya karena kurva berasal dari run `minNeighbors` 0. AP Haar tidak setara langsung dengan AP YOLO.
4. Crop manual mengikuti satu aturan yang berbeda dari konvensi data latih kedua detektor (Haar persegi,
   YOLO gaya WIDER FACE) — IoU sebagian dipengaruhi konvensi, bukan murni kesalahan.
5. Kecepatan diukur di satu perangkat (CPU M4); di laptop lain angkanya berbeda.
6. LBPH: galeri dan foto uji berasal dari sesi foto yang sama → akurasi bisa terlalu optimistis.

---

## 11. Masalah umum

| Gejala | Penyebab | Solusi |
|---|---|---|
| `command not found: python` / `No module named pcdface` | venv belum aktif | `source .venv/bin/activate` |
| `model ... belum ada` | Model belum diunduh | `python -m pcdface download-models` |
| `tidak ada foto beranotasi` | import-crops belum dijalankan | Jalankan import-crops |
| `deteksi ... belum mencakup semua foto` | Ada foto/crop baru | Ulangi eval-folder haar dan yolo_n |
| `TANPA FOTO ASAL` | Crop dipotong dari versi lain foto (galeri HP, WhatsApp, screenshot) | Potong ulang dari berkas di `data/DATASET-MUSANG-PCD/` |
| `BELUM DIPOTONG` | Berkas crop = foto utuh | Potong wajahnya lalu Export ulang |
| `duplikat` | Dua crop dari wajah yang sama | Tidak error; cek foto mana yang belum punya crop |
| Recall satu subjek anjlok aneh | Crop manual subjek itu bermasalah (mis. foto utuh) | Cek `tabel6_per_subjek` dan `e9_crop_per_wajah.csv` (IoU sangat kecil) |
| FPS demo rendah | Ruangan redup (kamera menurunkan FPS) atau YOLO 640 | Tambah cahaya, `--yolo-input 416/320` |
| Kamera tidak terbuka | Izin kamera | System Settings → Privacy & Security → Camera |

---

## 12. Persiapan presentasi: pertanyaan yang mungkin ditanyakan

**"Kenapa tidak pakai akurasi biasa?"**
Pada deteksi tidak ada *true negative* yang terhitung, jadi akurasi (TP+TN)/semua tidak terdefinisi.
Kami pakai precision, recall, F1, AP (standar PASCAL VOC/WIDER FACE), plus akurasi per foto.

**"Kenapa YOLO tidak dilatih ulang?"**
Tujuan kami membandingkan detektor siap pakai; data 4 orang terlalu sedikit untuk melatih, dan bobot
YOLOv8-face sudah dilatih pada WIDER FACE (393 ribu wajah).

**"Apa itu IoU 0,5?"**
Kotak detektor dianggap benar bila irisannya dengan crop manual minimal setengah dari gabungannya —
standar PASCAL VOC. Kami juga menguji 0,3 dan 0,4.

**"Bagaimana crop manual dibandingkan dengan crop otomatis?"**
Crop manual kami potong sendiri; program mencari letaknya di foto asli dengan template matching
(skor ≥ 0,9), lalu membandingkan kotaknya dengan kotak Haar/YOLO lewat IoU, pergeseran pusat, dan rasio luas.

**"Kenapa Haar lebih cepat tapi kurang akurat?"**
Haar hanya menjumlah piksel dengan citra integral dan menolak area non-wajah lebih awal (cascade), jadi
murah. YOLO menjalankan jaringan saraf ±8 GFLOPs per foto. Tetapi Haar memindai resolusi asli, sehingga
pada foto 1920 px kecepatannya sudah sama dengan YOLO.

**"Apakah YOLO real-time di laptop tanpa GPU?"**
Ya — ±28 ms per foto → ±36 foto per detik di CPU M4. Di demo, masukan 416 memberi ±30 FPS stabil.

**"Kenapa interval F1 lebar?"**
Interval F1 dan AP dihitung dengan bootstrap per subjek, dan subjeknya hanya 4. Interval Wilson untuk
precision/recall per wajah lebih sempit karena n = 189.

**"Kenapa Haar paling buruk di S02?"**
Tidak ada label kondisi, jadi kami hanya bisa menduga dari contoh (pose/ekspresi/cahaya S02). Ini dicatat
sebagai keterbatasan.

**"Apakah data wajah aman?"**
Semua subjek setuju tertulis, identitas berupa kode S01–S04, data tidak diunggah, dan gambar di paper diburamkan.

---

## 13. Glosarium

| Istilah | Arti singkat |
|---|---|
| *Bounding box* | Kotak persegi panjang penanda letak objek `[x, y, w, h]` |
| *Ground truth* | Jawaban benar acuan penilaian — di sini crop manual |
| IoU | Irisan ÷ gabungan dua kotak |
| TP / FP / FN | Deteksi benar / deteksi palsu / wajah terlewat |
| Precision | TP ÷ (TP + FP) |
| Recall | TP ÷ (TP + FN) |
| F1-score | 2TP ÷ (2TP + FP + FN) |
| AP | Luas di bawah kurva precision–recall |
| Titik operasi | Hasil detektor dengan parameter bawaannya |
| NMS | Membuang kotak tumpang tindih, sisakan skor tertinggi |
| Letterbox | Mengubah ukuran dengan rasio tetap + pinggiran abu-abu |
| ONNX | Format berkas model jaringan saraf yang bisa dibaca OpenCV DNN |
| Cascade | Rangkaian tahap penolak cepat pada Haar |
| Citra integral | Tabel jumlah kumulatif piksel untuk hitung fitur cepat |
| Interval Wilson | Interval kepercayaan untuk proporsi |
| Bootstrap | Mengambil ulang data secara acak berkali-kali untuk menaksir ketidakpastian |
| Template matching | Mencari letak potongan gambar di gambar lain |
| LBPH | Pengenal wajah berbasis histogram pola biner lokal |
| Rank-1 | Tebakan pertama pengenal = orang yang benar |
| DIR | Dikenali benar **dan** jaraknya di bawah ambang |
| Median / p90 | Nilai tengah / nilai yang dilampaui hanya 10% data |
| Pseudonim | Kode pengganti nama (S01…) |

---

## 14. Referensi

- P. Viola dan M. Jones, "Rapid object detection using a boosted cascade of simple features," CVPR, 2001.
- J. Redmon dkk., "You only look once: Unified, real-time object detection," CVPR, 2016.
- G. Jocher, A. Chaurasia, dan J. Qiu, *Ultralytics YOLOv8*, 2023.
- derronqi, *yolov8-face* (bobot YOLOv8n-face), GitHub.
- S. Yang dkk., "WIDER FACE: A face detection benchmark," CVPR, 2016.
- M. Everingham dkk., "The PASCAL visual object classes (VOC) challenge," IJCV, 2010.
- E. B. Wilson, "Probable inference, the law of succession, and statistical inference," JASA, 1927.
- T. Ahonen, A. Hadid, dan M. Pietikäinen, "Face description with local binary patterns," IEEE TPAMI, 2006.
- Undang-Undang RI No. 27 Tahun 2022 tentang Pelindungan Data Pribadi.

Rujukan pendukung paper (2021–2026, dengan status SINTA/Scopus) ada di
[paper/DRAF_LATAR_BELAKANG.md](paper/DRAF_LATAR_BELAKANG.md).
