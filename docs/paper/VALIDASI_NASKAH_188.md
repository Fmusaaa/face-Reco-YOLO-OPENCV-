# Laporan Validasi Naskah — Haar Cascade vs YOLOv8-Face (dataset 188 foto)

Naskah yang divalidasi: `Draft Paper Haar Cascade vs YOLOv8-Face untuk Deteksi Wajah-2.docx` (26 Okt 2026),
bersama laporan review Claude (`Review Naskah_ Evaluasi Komparatif ….md`).
Validasi: 26 Oktober 2026. Setiap angka dihitung ulang langsung dari data dan kode proyek.

---

## 0. Putusan singkat

**Data inti sahih.** Tabel 3 (kecuali satu sel), Tabel 6, akurasi per foto, histogram IoU, Gambar 2/3/5, dan
seluruh klaim contoh kasus di 4.5 **cocok** dengan hitung ulang pada 188 foto.

**Yang salah ada 4 kelompok:**

1. **Tabel 4 dan angka IoU di teks memakai run lama** (20 Oktober, ketika 20 crop S02 masih berupa foto utuh):
   0,703/0,868, *d* 0,07/0,04, *s* 1,15/1,05. Nilai yang benar untuk 188 foto: **0,707/0,872, *d* 0,104/0,051,
   *s* 1,053/0,956**. Akibatnya klaim "kedua detektor menghasilkan kotak lebih besar" **salah** — kotak YOLO justru
   ±4% lebih kecil daripada kotak manual.
2. **Angka usang/salah ketik di teks**: TP YOLO 187 (→ 188), TP Haar 142 (→ 143), F1 0,778/0,79 (→ 0,779/0,78),
   recall/precision YOLO 0,894/0,889 (→ 1,000/0,989), recall Haar 0,723 (→ 0,761), jumlah foto 193/198 (→ 188),
   waktu Haar "17,5 ms pada ukuran asli" (→ 20,8 ms; 17,5 ms adalah baris 1280 px).
3. **Metode belum sesuai implementasi**: cara pencocokan, cara Haar dijalankan, ambang NMS (0,7, bukan
   placeholder/0,45), asal interval F1, prosedur anotasi (template matching), versi perangkat lunak.
4. **Etika**: Gambar 6 menampilkan wajah tanpa disamarkan, padahal naskah menyatakan wajah disamarkan.

Rekomendasi: **revisi minor–sedang**. Setelah butir di §9 diterapkan, naskah layak dikumpulkan.

---

## 1. Dasar validasi

| Hal | Nilai |
|---|---|
| Foto dikumpulkan | 193 (S01 54, S02 40, S03 51, S04 48) |
| Foto dievaluasi | **188** (S01 53, S02 36, S03 51, S04 48), 188 wajah, 1 wajah per foto |
| Foto dikeluarkan (5) | S01/020, S02/002, S02/004, S02/005, S02/006 — tidak memiliki crop manual yang valid pada set data ini |
| Sumber deteksi | `results/e9_deteksi/*.jsonl` (deteksi Haar dan YOLO tersimpan). Deteksi bersifat **deterministik**, jadi angka 188 foto dapat direproduksi persis |
| Resolusi foto | 177 foto 1440×960; 11 foto ponsel 1737×3088 s.d. 4032×3024 (sisi terpanjang: min 1440, median 1440, maks 4032) |
| Lingkungan aktual | MacBook Air M4 (CPU, 10 *thread* OpenCV), **macOS 27.0.1**, **Python 3.14.0**, **OpenCV 4.14.0** (`opencv-contrib-python` 4.14.0.94), **NumPy 2.5.3** |

Keterbatasan validasi: **waktu proses** (Tabel 5) berasal dari satu run pengukuran tim yang tidak tersimpan;
angkanya tidak bisa direproduksi persis karena waktu berubah sedikit antar-run. Yang divalidasi: konsistensi
internal (ms ↔ citra/detik, rasio, urutan) dan kewajaran terhadap dua run lain di laptop yang sama.

---

## 2. Validasi tabel

### Tabel 3 — Kinerja deteksi (IoU ≥ 0,5)

| Sel | Naskah | Hitung ulang | Status |
|---|---|---|---|
| Haar TP/FP/FN | 143 / 36 / 45 | 143 / 36 / 45 | ✅ |
| Haar *precision* | 0,799 [0,734; 0,851] | 0,799 [0,734; 0,851] | ✅ |
| Haar *recall* | 0,761 [0,695; 0,816] | 0,761 [0,695; 0,816] | ✅ (hapus "]" ganda di sel) |
| Haar F1 | 0,779 [0,631; 0,850] | 0,779, *bootstrap* per subjek [0,631; 0,850] | ✅ angka benar, **metode intervalnya belum dijelaskan** |
| Haar AP | 0,593 | 0,593 (*bootstrap* per subjek [0,486; 0,717]) | ✅ |
| YOLO TP/FP/FN | **187** / 2 / 0 | **188** / 2 / 0 | ❌ TP harus 188 (TP + FN = 188 wajah) |
| YOLO *precision* | 0,989 [0,962; 0,997] | 0,989 [0,962; 0,997] | ✅ (hapus koma di akhir sel) |
| YOLO *recall* | 1,000 [0,980; 1,000] | 1,000 [0,980; 1,000] | ✅ |
| YOLO F1 | 0,995 [0,989; 1,000] | 0,995, *bootstrap* [0,989; 1,000] | ✅ (metode interval perlu dijelaskan) |
| YOLO AP | 1,000 | 1,000 | ✅ |

Catatan interval F1: angka [0,631; 0,850] berasal dari **bootstrap persentil per subjek** (1.000 resampel,
*seed* 42) — unit resampel adalah subjek, bukan foto. Karena subjek hanya 4, interval ini lebar. Pilih salah satu:
(a) jelaskan di Metode (teks di §9), atau (b) hapus interval F1 dari Tabel 3.

### Tabel 4 — Kesesuaian kotak pada pasangan TP ❌ seluruh angka harus diganti

| Detektor | Naskah | **Hitung ulang (188 foto)** |
|---|---|---|
| Haar — pasangan TP | 143 | 143 |
| Haar — rata-rata IoU ± SD | 0,703 ± 0,065 | **0,707 ± 0,061** |
| Haar — median *d* | 0,07 | **0,104** (Q1–Q3: 0,062–0,136) |
| Haar — median *s* | 1,15 | **1,053** (Q1–Q3: 0,978–1,221) |
| YOLO — pasangan TP | 188 | 188 |
| YOLO — rata-rata IoU ± SD | 0,868 ± 0,056 | **0,872 ± 0,055** |
| YOLO — median *d* | 0,04 | **0,051** (Q1–Q3: 0,028–0,076) |
| YOLO — median *s* | 1,05 | **0,956** (Q1–Q3: 0,910–1,041) |

Angka 0,703/0,868 adalah "rerata IoU" run 20 Oktober (crop S02 masih rusak); 0,07/0,04 dan 1,15/1,05 tidak
berasal dari rumus *d* dan *s* yang didefinisikan di persamaan (5). Definisi yang dipakai kode:
*d* = jarak Euclidean titik pusat ÷ lebar kotak manual; *s* = luas kotak detektor ÷ luas kotak manual.

### Tabel 5 — Waktu proses

| Pemeriksaan | Hasil |
|---|---|
| Citra/detik = 1000 ÷ median | ✅ semua baris (48, 35, 152, 36, 57, 35, 31, 35) |
| Rasio di teks 4.3 (1,36×; 4,24×; 1,61×; 1,13×) | ✅ cocok dengan Tabel 5 |
| Kewajaran (dua run lain di laptop yang sama) | ✅ Haar asli 21,0–21,2 ms; 640 px 6,7 ms; 1280 px 17,5–17,8 ms; 1920 px 31,5–32,5 ms; YOLO 27,7–31,7 ms |
| Format | ❌ baris 640–1920 px memakai titik desimal (6.6; 8.8 …) — ganti koma |
| Gambar kecepatan (Gambar 4) | ✅ angkanya sama dengan Tabel 5, tetapi **belum ada keterangan gambar** |

### Tabel 6 — Kinerja per subjek ✅ semua sel cocok

Seluruh 8 baris (TP, FP, FN, *precision*, *recall* dengan IK Wilson, F1) sama persis dengan hitung ulang.
Jumlah per kolom juga cocok dengan Tabel 3 (TP Haar 45+16+45+37 = 143; FP 13+11+10+2 = 36; FN 8+20+6+11 = 45).
Kurang: **judul tabel** belum ada.

### Akurasi per foto, histogram, gambar

| Item | Naskah | Hitung ulang | Status |
|---|---|---|---|
| Akurasi per foto Haar | 0,66 [0,59; 0,73] | 125/188 = 0,665 [0,595; 0,728] | ✅ |
| Akurasi per foto YOLO | 0,99 [0,96; 1,00] | 186/188 = 0,989 [0,962; 0,997] | ✅ |
| Histogram IoU (Gambar 3) | Haar n = 147, YOLO n = 188 | sama | ✅ |
| "4 kotak Haar di kiri garis 0,5" | 4 | 4 | ✅ |
| "YOLO terkonsentrasi 0,80–0,95" | — | 86% pasangan YOLO di 0,80–0,95 | ✅ |
| "Haar di 0,60–0,80" | — | 89% pasangan Haar di 0,60–0,80 | ✅ |
| Gambar 2 (diagram batang) | 0,80/0,76/0,78/0,59/0,66 vs 0,99/1,00/0,99/1,00/0,99 | sama | ✅ angka; ❌ **keterangannya "kurva precision-recall"** |
| Gambar 5 (recall per subjek) | — | sama dengan Tabel 6 | ✅ |

### Contoh kasus 4.5 ✅ semua klaim terverifikasi

| Foto | Klaim naskah | Hitung ulang |
|---|---|---|
| S04/032 | manual 380×496; IoU Haar 0,78, YOLO 0,87 | ✅ manual 380×496 (aspek 0,77); Haar 423×423 IoU 0,78 (lebar 1,11×); YOLO 346×492 IoU 0,87 (aspek 0,70) |
| S02/019 | manual 503×682; IoU Haar 0,75, YOLO 0,93 | ✅ aspek 0,74; Haar 624×624 IoU 0,75 (lebar 1,24×); YOLO 481×661 IoU 0,93 (aspek 0,73) |
| S01/003 | manual 1245×1831; Haar FN; YOLO 0,92 | ✅ Haar tidak mendeteksi apa pun; YOLO IoU 0,92 |
| S03/020 | manual 270×364; Haar FN; YOLO 0,89 | ✅ Haar tidak mendeteksi apa pun; YOLO IoU 0,89 |
| Rasio aspek manual 0,74–0,77, YOLO 0,70–0,73, lebar Haar 1,11–1,24× | | ✅ |

---

## 3. Validasi angka di teks

| Lokasi | Tertulis | Seharusnya |
|---|---|---|
| Abstrak | "ku alitas" | "kualitas" |
| Abstrak (ID & EN) | "terutama pada wajah dari samping dan dari bawah" | Hapus, atau ubah jadi indikatif (pose tidak dilabeli — lihat §4) |
| Abstrak (ID & EN) | placeholder implikasi praktis | Isi (usulan di §9) |
| 3.2 | "Seluruh 198 citra" | "Dari 193 foto yang dikumpulkan, 188 foto memiliki crop manual valid dan dievaluasi" |
| 3.3 | "Sebanyak 193 foto dianotasi" | "188 foto (188 wajah) dianotasi" |
| 3.6 | "Mac os 27.0, Python 3.14, OpenCV 4.8" | "macOS 27.0.1, Python 3.14.0, OpenCV 4.14.0 (opencv-contrib-python 4.14.0.94), NumPy 2.5.3" |
| Pembuka Bab 4 | rata-rata IoU 0,868 / 0,703 | 0,872 / 0,707 |
| Pembuka Bab 4 | F1 Haar 0,778 | 0,779 |
| Pembuka Bab 4 | "pada ukuran citra asli … 17,5 ms" | 20,8 ms (17,5 ms = 1280 px) |
| 4.1 | "F1-score 0,79 (0,779)" | 0,78 (0,779) — pembulatan salah |
| 4.1 | "142 true positive" | 143 |
| 4.1 | "187 TP" | 188 |
| 4.1 | "IK tidak tumpang tindih … membuktikan … nyata secara statistik" | Ganti dengan uji yang tepat (§5) |
| 4.2 | IoU 0,868 (± 0,056) / 0,703 (± 0,065); *d* 0,04 / 0,07 | 0,872 (± 0,055) / 0,707 (± 0,061); *d* 0,051 / 0,104 |
| 4.2 | "*s* di atas 1 (1,15 dan 1,05) … kedua detektor lebih besar" | Haar *s* = 1,053 (lebih besar), YOLO *s* = 0,956 (±4% **lebih kecil**) |
| 4.4 | "disebabkan oleh … sudut menyamping … latar berbayang" | Ubah jadi dugaan dari pengamatan visual (pose tidak dilabeli) |
| 5.1 | "YOLOv8-face mencapai recall 0,894 dan precision 0,889" | recall 1,000 dan precision 0,989 |
| 5.1 par. 2 | "Keduanya berbeda secara sistematis dari aturan anotasi manual" | Hanya Haar yang berbeda sistematis (persegi, lebar 1,11–1,24×); kotak YOLO mendekati kotak manual (*s* 0,956, *d* 0,051) |
| 5.2 | "recall Haar … 0,723" | 0,761 |
| 5.2 | "[9] … membuktikan YOLO lebih tangguh terhadap perubahan pose" | [9] mengukur akurasi klasifikasi kantuk dari ROI mata, bukan ketangguhan pose — hapus [9] dari kalimat ini |
| 5.3 | "Haar (17,5 ms/citra pada resolusi asli dan 20,8 ms/citra pada 640 piksel)" | "20,8 ms/citra pada resolusi asli dan 6,6 ms/citra pada 640 piksel" |
| 6 Kesimpulan | "193 foto" | "188 foto" |
| 6 Kesimpulan | "YOLOv8-face … mengungguli … dengan F1-score 0,78 berbanding 0,99" | "F1-score 0,995 berbanding 0,779" (urutan dibalik) |
| 6 Kesimpulan | "Haar … 17,5 ms per citra (57 citra per detik)" | "20,8 ms per citra (48 citra per detik) pada resolusi asli" |
| 6 Kesimpulan | butir ketiga (pose) | Ganti dengan temuan per subjek (S02) + catatan indikatif |
| Ucapan terima kasih | "Mahasiswa kelas … yang bersedia menjadi subjek" | Subjeknya adalah para penulis sendiri — hapus frasa ini |

---

## 4. Validasi metode (deskripsi vs implementasi)

| Bagian | Di naskah | Yang sebenarnya dilakukan program | Perbaikan |
|---|---|---|---|
| 3 (pembuka) | *purposive sampling* | Subjek = 4 anggota kelompok | *convenience sampling* |
| 3.2/3.3 | "satu annotator … skrip Python hanya untuk visualisasi" | Crop dipotong manual di aplikasi gambar; **letak crop di foto asli dicari otomatis dengan *template matching*** (`cv2.matchTemplate`, TM_CCOEFF_NORMED, multi-skala 0,25–4×, 4 rotasi), diterima bila skor ≥ 0,9; crop yang menutupi ≥ 90% foto ditolak; kotak disimpan sebagai JSON `[x, y, w, h]` | Tulis prosedur ini (teks §9) |
| 3.3 | "[garis tumbuh rambut / dahi]" | Aturan proyek: garis tumbuh rambut s.d. ujung dagu, tepi pipi kiri–kanan, tanpa telinga | "garis tumbuh rambut" |
| 3.3 | "[CSV xyxy / YOLO txt / COCO JSON]" | JSON, kotak `[x, y, w, h]` piksel | "JSON [x, y, w, h]" |
| 3.4 | Haar: BGR → *grayscale* | Juga **ekualisasi histogram** (`equalizeHist`) sebelum deteksi | Tambahkan |
| Tabel 2 | Haar dijalankan `detectMultiScale3` | **Titik operasi**: `detectMultiScale` (scaleFactor 1,1; minNeighbors 5; minSize 30×30). **Kurva PR/AP**: run terpisah `detectMultiScale3(outputRejectLevels=True)` dengan minNeighbors 0 + NMS 0,3 pada *levelWeights* | Pisahkan dua baris |
| Tabel 2 | NMS YOLO "[nilai]" | **0,7** (bawaan Ultralytics); ambang keyakinan 0,25 (titik operasi) dan 0,05 (run kurva PR); maks. 300 deteksi | Isi 0,7 — **jangan** 0,45 seperti saran review |
| 3.5 | "dicocokkan … berurutan dari skor keyakinan tertinggi" | **Titik operasi** (TP/FP/FN, P, R, F1): pencocokan satu-ke-satu *greedy* dari IoU tertinggi (Haar mode bawaan tidak punya skor). **AP**: gaya PASCAL VOC, prediksi diurutkan menurut skor | Tulis keduanya |
| 3.5 | Interval F1 tidak didefinisikan | *Bootstrap* persentil per subjek, 1.000 resampel, *seed* 42 | Tambahkan atau hapus interval F1 |
| 3.5 | Akurasi per foto tidak didefinisikan | Foto dihitung benar bila semua wajah TP (IoU ≥ 0,5) dan FP = 0 | Tambahkan definisi |
| 3.4 | "koordinat dipetakan kembali … sebelum dievaluasi" | Evaluasi akurasi selalu pada resolusi asli; variasi 640/1280/1920 px **hanya** untuk uji waktu | Perjelas |
| 3.6 | Waktu | 1 pemanasan + 5 ulangan per citra, median; mencakup praproses (abu-abu + ekualisasi; *letterbox* + *blob*) dan pascaproses (dekode + NMS); tidak mencakup baca berkas | ✅ sudah benar; tambahkan "10 *thread* OpenCV" |

**Klaim kausal pose.** Data tidak memiliki label pose/cahaya per foto, sehingga klaim "Haar gagal karena wajah
menyamping/mendongak" tidak terukur. Contoh 4.5 sah sebagai **ilustrasi**, bukan bukti. Pertanyaan penelitian
ketiga ("antar kondisi pengambilan gambar") perlu diubah menjadi "antarsubjek", atau labeli pose pada 188 foto.

---

## 5. Statistik yang disarankan (sudah dihitung)

**Uji McNemar eksak per wajah (terverifikasi).** Dari 188 wajah: 45 wajah hanya terdeteksi YOLO (b = 45),
0 wajah hanya terdeteksi Haar (c = 0). p eksak dua sisi = 2 × 0,5⁴⁵ = **5,7 × 10⁻¹⁴**.

**Selisih berpasangan (bootstrap per subjek, 1.000 resampel)** — sudah dihasilkan program (`e9_selisih_detektor`):

| Metrik | Haar − YOLO [IK 95%] | Kesimpulan |
|---|---|---|
| *Precision* | −0,191 [−0,298; −0,104] | berbeda |
| *Recall* | −0,239 [−0,415; −0,135] | berbeda |
| F1 | −0,215 [−0,360; −0,150] | berbeda |
| AP | −0,407 [−0,514; −0,283] | berbeda |

**Sensitivitas ambang IoU** (memperkuat argumen kualitas kotak):

| Ambang IoU | Haar F1 | YOLO F1 |
|---|---|---|
| 0,3 / 0,4 / 0,5 | 0,779 | 0,995 |
| **0,75** | **0,207** (TP 38) | **0,963** (TP 182) |

Pada IoU 0,75 hampir semua kotak Haar gagal, sedangkan YOLO tetap 0,963 — bukti kuantitatif bahwa keunggulan
YOLO juga pada ketepatan letak kotak, bukan hanya menemukan wajah.

---

## 6. Penilaian atas laporan review Claude

| Butir review | Penilaian | Catatan |
|---|---|---|
| TL;DR: YOLO 188/188, Haar 143/188 | ✅ Benar | |
| A: "akurasi per foto 0,66 setara 124/188" | ⚠️ Keliru kecil | Yang benar 125/188 = 0,665 |
| B1: ganti klaim IK tumpang tindih dengan McNemar (b = 45, c = 0, p ≈ 5,7×10⁻¹⁴) | ✅ Benar, terverifikasi | Tambahkan juga selisih *bootstrap* per subjek (§5) |
| B2: interval [0,631; 0,850] "milik F1 yang bergeser ke kolom AP" | ⚠️ Sebagian | Di docx interval itu **sudah** di kolom F1 dan nilainya benar; masalahnya hanya **belum didefinisikan**. Saran review "10.000 resampel, unit foto" **tidak sesuai** dengan yang dihitung (1.000 resampel, unit subjek) |
| B3: jumlah foto 188/193/198 | ✅ Benar | Lebih tepat: 193 dikumpulkan, 188 dievaluasi, 5 dikeluarkan |
| B4: TP YOLO 188, TP Haar 143, F1 0,779 | ✅ Benar | |
| B5: angka usang 5.1/5.2 | ✅ Benar | |
| B6: waktu asli/640/1280 tertukar | ✅ Benar | |
| B7: *real-time* hanya berlaku untuk median | ✅ Benar | p90 Haar 1920 px = 48,2 ms ≈ 21 citra/detik |
| B8: resolusi asli tidak dijelaskan | ✅ Benar | 177 foto 1440×960; 11 foto 1737×3088 s.d. 4032×3024 |
| B9: klaim pose tanpa label | ✅ Benar | |
| B10: Gambar 6 tidak disamarkan | ✅ Benar | Terlihat jelas di keempat panel |
| B11: [4] dikutip sebagai YOLO | ❌ Tidak berlaku | Naskah ini sudah menyebut [4] sebagai Haar vs MTCNN dengan benar |
| B11: [9] salah konteks | ⚠️ Sebagian | Tabel 1 sudah benar ("akurasi klasifikasi"); yang salah hanya kalimat 5.2 |
| B11: [10] deteksi mata | ✅ Sudah benar di naskah | Naskah sudah menulis "deteksi area mata" |
| B12: Python 3.14 + OpenCV 4.8 tidak masuk akal | ✅ Kesimpulan benar | Versi sebenarnya OpenCV **4.14.0**, NumPy 2.5.3, macOS **27.0.1**. Info "OpenCV 5.0 terbaru" tidak relevan — proyek sengaja memakai seri 4.x karena OpenCV 5 tidak menyertakan berkas Haar |
| B13: NMS "mis. 0,45" | ❌ Keliru | Nilai di kode **0,7** |
| B14: judul Gambar 2 tidak sesuai isi | ✅ Benar | Kurva PR versi 188 foto sudah dibuat: `results/paper_188/gambar2_kurva_pr.png` |
| B14: "kurva PR Haar berhenti di recall 0,761 karena minNeighbors = 5" | ❌ Keliru | Kurva PR berasal dari **run terpisah** dengan minNeighbors 0 (+ NMS 0,3), bukan dari run minNeighbors 5; kurva Haar justru mencapai *recall* ±0,85. Titik operasi Haar (R 0,761; P 0,799) berada **di atas** kurvanya — ini yang perlu dicatat sebagai keterbatasan |
| B15: histogram n = 147 vs TP 143 | ✅ Benar | 4 pasangan IoU < 0,5 |
| B16: "*s* 1,15 vs 1,05; *d* 0,07 vs 0,04" | ❌ Angka keliru (mengutip Tabel 4 yang salah) | Yang benar *s* 1,053 vs 0,956, *d* 0,104 vs 0,051. Arah argumennya tetap tepat: selisih IoU berasal dari bias kotak Haar (persegi, lebih lebar) |
| B17, C (ejaan, istilah, format) | ✅ Benar | |
| E5: sensitivitas IoU 0,75 | ✅ Saran baik | Sudah dihitung di §5 |
| E6: jumlah *thread*, cakupan waktu | ✅ Saran baik | 10 *thread*; mencakup pra- dan pascaproses |
| D: verifikasi rujukan dan afiliasi | ⚠️ Tidak divalidasi ulang di sini | Butir bibliografi [2], [5], [10], afiliasi: cek sendiri di laman resmi sebelum final |

---

## 7. Etika dan gambar

- `data/subjects.csv` mencatat izin publikasi wajah = **tidak** untuk S01–S04, dan naskah menyatakan wajah
  disamarkan. Gambar 6 (empat panel crop manual | Haar | YOLO) menampilkan wajah jelas → **bertentangan**.
- Pilihan perbaikan:
  1. **Disarankan:** ganti Gambar 6 dengan `results/e9/paper/gambar5_contoh.png` (wajah diburamkan, kotak tetap
     terlihat), atau buramkan wajah pada gambar yang ada.
  2. Bila keempat anggota memang setuju wajahnya dipublikasikan: isi bagian izin publikasi di formulir
     persetujuan, ubah `consent_publication` menjadi `ya`, dan ganti pernyataan menjadi "Seluruh subjek adalah
     penulis naskah ini dan memberikan persetujuan tertulis untuk publikasi wajah." Kalimat "wajah disamarkan"
     tidak boleh dipertahankan bila gambar tidak disamarkan.
- **Keputusan tim (26 Okt 2026):** Gambar 6 **tidak** diburamkan karena naskah hanya untuk tugas mata kuliah dan
  belum tentu dipublikasikan. Kalimat "wajah disamarkan" di 3.2 dan di bagian Pernyataan diganti menjadi: subjek
  adalah para penulis, foto ditampilkan atas persetujuan mereka untuk tugas mata kuliah, dan wajah akan disamarkan
  bila naskah kelak dipublikasikan. `data/subjects.csv` tidak diubah (`consent_publication` tetap `tidak`), jadi
  sebelum publikasi apa pun Gambar 6 tetap harus diganti dengan versi terburam.

---

## 8. Pemeriksaan format (makalah tugas mata kuliah, gaya IEEE)

| Butir | Status | Perbaikan |
|---|---|---|
| Struktur (Judul, penulis, Abstrak ID/EN, Kata kunci, Pendahuluan, Penelitian Terkait, Metode, Hasil, Pembahasan, Kesimpulan, Pernyataan, Daftar Pustaka) | ✅ | — |
| Panjang abstrak | ✅ ±170 kata | Isi placeholder implikasi |
| Placeholder tersisa | ❌ | Nama penulis dalam kurung siku, email, "[garis tumbuh rambut / dahi]", format anotasi, annotator kedua, NMS "[nilai]", implikasi abstrak (ID & EN), catatan internal di awal Daftar Pustaka |
| Keterangan tabel di atas, gambar di bawah | ⚠️ | Tabel 6 tanpa judul; Gambar 3 dan 5 masih dalam kurung siku; gambar kecepatan (Gambar 4) tanpa keterangan |
| Penomoran gambar | ❌ | Teks merujuk "Gambar 4" yang belum diberi keterangan; Gambar 2 berjudul kurva PR padahal diagram batang |
| "Histogram Reccal Per Subjek" | ❌ | "Gambar 5. *Recall* per subjek, galat = IK Wilson 95%" (diagram batang, bukan histogram) |
| Desimal | ❌ | Tabel 5 baris 640–1920 px memakai titik; seragamkan koma |
| Jumlah desimal | ⚠️ | Campur 2 dan 3 desimal (0,79 vs 0,779). Pakai 3 desimal di tabel, 2–3 konsisten di teks |
| Persamaan | ⚠️ | Pastikan bernomor (1)–(6) rata kanan dan dirujuk di teks |
| Istilah asing miring | ⚠️ | *bounding box, ground truth, precision, recall, F1-score, letterbox, bootstrap, real-time* |
| Ejaan | ❌ | ku alitas, speed.., ekstrim → ekstrem, diatas → di atas, antar subjek → antarsubjek, module → modul, annotator → anotator, Mac os → macOS, YOLOv8-Face/YOLOv8-face → satu bentuk |
| 5.3 heading | ❌ | Masih paragraf tebal, samakan dengan heading lain |
| 5.4 butir 4 | ❌ | Dua keterbatasan tergabung dalam satu butir — pisahkan |
| Kesimpulan | ⚠️ | Tambahkan 1–2 kalimat saran penelitian lanjutan |
| Rujukan [15] | ❌ | "Perlindungan" → "Pelindungan" |

---

## 9. Teks pengganti siap tempel

**Tabel 2 (baris yang berubah)**

| Parameter | Haar Cascade | YOLOv8-face |
|---|---|---|
| Cara menjalankan | Titik operasi: `cv2.CascadeClassifier.detectMultiScale`; kurva PR: `detectMultiScale3(outputRejectLevels=True)` | `cv2.dnn.readNetFromONNX` (CPU) |
| Parameter utama | scaleFactor 1,1; minNeighbors 5; ukuran minimum 30×30 px; ekualisasi histogram | Masukan 640×640 px (*letterbox*); ambang keyakinan 0,25; ambang NMS 0,7; maks. 300 deteksi |
| Run kurva PR | minNeighbors 0, NMS 0,3 pada *levelWeights* | ambang keyakinan 0,05 |

**Tabel 3** — ubah TP YOLO menjadi 188; bersihkan "]" dan koma; tambahkan catatan di bawah tabel:
"IK *precision* dan *recall*: Wilson 95%. IK F1: *bootstrap* persentil per subjek (1.000 resampel)."

**Tabel 4**

| Detektor | Jumlah pasangan TP | Rata-rata IoU (± SD) | Median pergeseran pusat *d* | Median rasio luas *s* |
|---|---|---|---|---|
| Haar Cascade | 143 | 0,707 (± 0,061) | 0,104 | 1,053 |
| YOLOv8-face | 188 | 0,872 (± 0,055) | 0,051 | 0,956 |

**3.2 Dataset (kalimat jumlah foto)**
> Sebanyak 193 foto dikumpulkan dari keempat subjek. Lima foto tidak memiliki *crop* manual yang valid sehingga
> dikeluarkan, dan 188 foto (188 wajah; S01 = 53, S02 = 36, S03 = 51, S04 = 48) digunakan seluruhnya sebagai
> data uji. Sebanyak 177 foto berukuran 1440×960 piksel dan 11 foto berukuran 1737×3088 hingga 4032×3024 piksel.

**3.3 Anotasi ground truth**
> Setiap wajah dipotong secara manual menggunakan aplikasi penampil gambar dengan aturan: batas atas garis tumbuh
> rambut, batas bawah ujung dagu, serta tepi pipi kiri dan kanan, tanpa telinga dan leher. Letak setiap potongan
> pada foto asli kemudian ditentukan secara otomatis dengan *template matching* (`cv2.matchTemplate`, koefisien
> korelasi ternormalisasi) pada beberapa skala dan rotasi; potongan diterima bila skor kemiripannya ≥ 0,9, dan
> potongan yang menutupi ≥ 90% luas foto ditolak. Koordinat kotak disimpan dalam format JSON [x, y, w, h].
> Anotasi dibuat tanpa merujuk pada keluaran detektor mana pun.

**3.5 Protokol evaluasi (pengganti kalimat pertama + tambahan)**
> Pada titik operasi, setiap kotak detektor dipasangkan dengan paling banyak satu kotak manual secara *greedy*
> mulai dari pasangan dengan IoU tertinggi; pasangan dengan IoU ≥ 0,5 dihitung sebagai TP [16]. Untuk kurva
> *precision–recall* dan AP, kedua detektor dijalankan ulang dengan ambang rendah (YOLOv8-face: keyakinan 0,05;
> *Haar Cascade*: minNeighbors 0 dengan NMS 0,3 pada *levelWeights*), lalu prediksi diurutkan menurut skor
> mengikuti PASCAL VOC. Akurasi per foto adalah proporsi foto yang seluruh wajahnya terdeteksi (IoU ≥ 0,5) dan
> tanpa deteksi palsu. IK F1 diestimasi dengan *bootstrap* persentil per subjek (1.000 resampel). Perbedaan
> kedua detektor diuji secara berpasangan dengan uji McNemar eksak pada tingkat wajah dan dengan *bootstrap*
> berpasangan per subjek atas selisih metrik.

**3.6 Lingkungan**
> Eksperimen dijalankan pada MacBook Air M4 dengan kedua detektor berjalan di CPU (10 *thread* OpenCV),
> menggunakan macOS 27.0.1, Python 3.14.0, OpenCV 4.14.0, dan NumPy 2.5.3.

**4.1 (pengganti kalimat "Rentang interval … nyata secara statistik")**
> Uji McNemar eksak pada tingkat wajah menunjukkan perbedaan *recall* yang signifikan: 45 wajah hanya terdeteksi
> oleh YOLOv8-face dan tidak ada wajah yang hanya terdeteksi oleh *Haar Cascade* (b = 45, c = 0;
> p = 5,7 × 10⁻¹⁴). *Bootstrap* berpasangan per subjek juga memberi selisih F1 *Haar Cascade* − YOLOv8-face
> sebesar −0,215 (IK 95%: −0,360 sampai −0,150), yang tidak memuat nol.

**4.2 (kalimat rasio luas)**
> Median rasio luas *s* sebesar 1,053 pada *Haar Cascade* menunjukkan kotaknya sedikit lebih besar dan selalu
> berbentuk persegi, sedangkan *s* = 0,956 pada YOLOv8-face menunjukkan kotaknya sedikit lebih kecil dan
> proporsinya mendekati kotak manual. Pada ambang IoU 0,75, F1 *Haar Cascade* turun menjadi 0,207, sedangkan
> YOLOv8-face tetap 0,963.

**Abstrak (kalimat hasil + implikasi)**
> Hasil menunjukkan YOLOv8-face mengungguli *Haar Cascade* dalam akurasi deteksi (F1 0,995 vs 0,779; AP 1,000 vs
> 0,593) dan ketepatan kotak (rata-rata IoU 0,872 vs 0,707), sedangkan *Haar Cascade* lebih cepat pada resolusi
> rendah–sedang (20,8 vs 28,2 ms per citra pada resolusi asli). Temuan ini menunjukkan *Haar Cascade* cukup untuk
> wajah frontal tunggal pada perangkat terbatas, sedangkan YOLOv8-face lebih tepat bila pose bervariasi atau
> kesalahan deteksi harus ditekan, dan tetap dapat berjalan *real-time* di CPU.

**Kesimpulan**
> Penelitian ini membandingkan *Haar Cascade* dan YOLOv8-face pada 188 foto wajah dari 4 subjek. Pertama,
> YOLOv8-face lebih akurat (F1 0,995 vs 0,779; AP 1,000 vs 0,593; uji McNemar p < 0,001), sedangkan *Haar
> Cascade* lebih cepat pada resolusi asli (20,8 vs 28,2 ms per citra; 48 vs 35 citra per detik); pada 1920 piksel
> keunggulan kecepatan *Haar Cascade* hilang (32,1 vs 28,3 ms). Kedua, kotak YOLOv8-face lebih sesuai dengan
> anotasi manual (rata-rata IoU 0,872 vs 0,707; median *d* 0,051 vs 0,104). Ketiga, kinerja *Haar Cascade* paling
> bervariasi antarsubjek (F1 0,508 pada S02 hingga 0,851 pada S04), sedangkan YOLOv8-face stabil (F1 ≥ 0,986);
> pengamatan visual mengindikasikan kegagalan *Haar Cascade* terjadi pada wajah tidak frontal, tetapi hal ini
> belum diukur secara sistematis. Penelitian lanjutan dapat memberi label pose dan pencahayaan, menambah subjek,
> serta menguji skenario multi-wajah.

**Keterbatasan tambahan (5.4)**
> 5. Pose, pencahayaan, dan ekspresi tidak dilabeli per foto, sehingga penyebab kegagalan *Haar Cascade* hanya
>    dapat diduga dari contoh.
> 6. Kurva PR *Haar Cascade* berasal dari run ambang rendah (minNeighbors 0) dan mencapai *recall* ±0,85; titik
>    operasinya (minNeighbors 5) berada di atas kurva tersebut, sehingga AP *Haar Cascade* (0,593) lebih
>    mencerminkan pengurutan *levelWeights* daripada kinerja titik operasi, dan tidak setara langsung dengan AP
>    YOLOv8-face.
> 7. Interval Wilson mengasumsikan foto saling bebas, padahal foto dari subjek yang sama berkorelasi; karena itu
>    disertakan *bootstrap* per subjek.

---

## 10. Daftar periksa akhir

Semua butir di bawah sudah diterapkan sebagai *track changes* (penulis "Claude", 10 komentar) di salinan
`Draft Paper Haar Cascade vs YOLOv8-Face untuk Deteksi Wajah-2 - revisi Claude.docx` (26 Okt 2026). Naskah asli
tidak diubah.

- [x] Tabel 3: TP YOLO 188; bersihkan sel; catatan metode interval
- [x] Tabel 4: ganti seluruh angka (§2)
- [x] Tabel 5: desimal koma
- [x] Tabel 6: tambahkan judul
- [x] Gambar 2: ganti keterangan menjadi diagram batang (kurva PR ditawarkan lewat komentar)
- [x] Gambar 3, 4, 5: keterangan tanpa kurung siku; Gambar 4 diberi keterangan (paragraf gambarnya tidak lagi
      bergaya Heading 3)
- [x] Gambar 6: tidak diburamkan (keputusan tim, §7); pernyataan etika di 3.2 dan Pernyataan disesuaikan
- [x] Semua angka di §3 diperbaiki (cari: 0,894; 0,889; 0,723; 0,703; 0,868; 0,778; 142; 187; 193; 198; 17,5)
- [x] Metode 3.2, 3.3, 3.5, 3.6, Tabel 2 sesuai §4 dan §9 (Tabel 2 mendapat baris baru "Run kurva PR dan AP")
- [x] Klaim pose di Abstrak, 4, 4.4, 4.5, 5.1, 6 diubah jadi indikatif; RQ3 → antarsubjek
- [x] Uji McNemar + bootstrap berpasangan menggantikan klaim "IK tidak tumpang tindih"; IoU 0,75 ditambahkan di 4.2
- [x] Ejaan, rujukan [15], ucapan terima kasih, heading 5.3, butir 5.4 dipisah + tiga butir baru
- [ ] Tersisa untuk tim (ditandai komentar): nama penulis dalam kurung siku, email korespondensi, jumlah pasti
      foto yang diperiksa visual (kini "30–50"), verifikasi bibliografi, istilah asing miring di bagian yang
      tidak disentuh

---

## 11. Tambahan 27 Okt 2026 — klasifikasi LBPH (permintaan dosen)

Draf tim belum memuat LBPH sama sekali, padahal program sudah menjalankannya (E9 bagian 3) dan dosen meminta
label per mahasiswa "untuk uji coba klasifikasi". Angka di bawah dihitung ulang pada **188 foto yang sama**
dengan bagian deteksi (tanpa S01/020) memakai `e9_folder.split_photos` + `e9_folder.recognize`: pembagian acak
70% latih / 30% uji per subjek, *seed* 42, sama untuk ketiga sumber *crop*; LBPH `cv2.face` 200×200 piksel,
radius 1, 8 tetangga, grid 8×8; *crop* detektor = deteksi ber-IoU tertinggi ≥ 0,5 terhadap kotak manual; foto
uji tanpa *crop* = salah. `results/e9/e9_pengenalan.md` sedikit berbeda karena masih memuat 189 foto.

| Sumber crop | Galeri (foto latih) | Foto uji | Tak terdeteksi | Benar | Akurasi rank-1 (Wilson 95%) |
|---|---|---|---|---|---|
| Manual | 132 | 56 | 0 | 50 | 0,893 [0,785; 0,950] |
| Haar Cascade | 99 | 56 | 12 | 39 | 0,696 [0,567; 0,801] |
| YOLOv8-face | 132 | 56 | 0 | 48 | 0,857 [0,743; 0,926] |

- Foto uji per subjek: S01 16, S02 11, S03 15, S04 14 (latih 37/25/36/34).
- Selisih akurasi (bootstrap berpasangan per subjek): manual − Haar 0,196 [0,065; 0,458] → berbeda;
  manual − YOLO 0,036 [0,000; 0,125] → tidak dapat disimpulkan.
- Haar pada 44 foto uji yang terdeteksi: 39 benar (0,886) — penurunannya terutama karena wajah tidak terdeteksi.
- Per subjek (benar/uji): manual 15/16, 10/11, 12/15, 13/14; Haar 14/16, 3/11 (5 tak terdeteksi), 11/15, 11/14;
  YOLO 15/16, 8/11, 12/15, 13/14.

Rasio luas *s* di Tabel 4 memang boleh > 1: *s* = luas kotak detektor ÷ luas kotak manual, bukan proporsi.
Haar: median 1,053, 64% pasangan TP punya *s* > 1 (rentang 0,63–1,64). YOLO: median 0,956, 32% *s* > 1
(rentang 0,74–1,27).

Diterapkan ke `... Wajah-2 - revisi Claude v2.docx` (track changes, 13 komentar): RQ dan kontribusi keempat,
alur 3.1, Subbab 3.6 baru (Lingkungan menjadi 3.7), Subbab 4.6 + Tabel 7, paragraf pembahasan 5.1,
keterbatasan butir 9, kesimpulan butir keempat, abstrak ID/EN, kata kunci, ketersediaan data, rujukan [18]
(Ahonen dkk., 2006). Gambar 1 dan judul belum memuat LBPH — usulan ada di komentar.

---

## 12. Tindak lanjut review kedua (27 Okt 2026) — naskah v3

Semua angka di bawah dihitung ulang oleh `docs/paper/analisis_tambahan_188.py` (188 foto; CSV ke
`results/paper_188/`). Diterapkan sebagai *track changes* di `... Wajah-2 - revisi Claude v3.docx`
(dasar = v2 dengan semua perubahan diterima, jadi v3 hanya menampilkan perubahan baru; 12 komentar).

| Butir review | Penilaian | Hasil analisis | Perubahan di naskah |
|---|---|---|---|
| 1. Klaim pose tanpa data | Valid | Kategori arah hadap dari 5 landmark YOLOv8-face (asimetri hidung *a*, posisi vertikal hidung *b*; ambang dicek visual pada lembar kontak). Recall Haar: frontal 0,880 (83), serong 0,854 (48), **samping 0,366** (41), mendongak 0,875 (16); YOLO 1,000 semua. Frontal vs samping Fisher p = 7,6×10⁻⁹; samping 0,37–0,42 pada ambang alternatif; wajah samping ada di keempat subjek. **Mendongak tidak menurunkan recall Haar**, jadi klaim "dari bawah" di draf lama keliru. S02 frontal pun hanya 0,600, jadi kegagalan S02 bukan karena pose. | Metode 3.5 (paragraf landmark), Tabel 7 baru, 4.4, 4.5, 5.1, abstrak, kesimpulan, RQ3, keterbatasan |
| 2. Bootstrap 4 subjek | Valid (35 multiset unik) | — | IK F1 dihapus dari Tabel 3; bootstrap diganti konsistensi per subjek (FN YOLO = 0 di semua subjek, FN Haar 6–20) dan McNemar; LBPH memakai McNemar |
| 3. AP Haar | Valid | `levelWeights` (rencana PRD §12.2 butir 3) → AP 0,593, titik operasi di atas kurva. Skor jumlah tetangga (`detectMultiScale2`, minNeighbors 1) → **AP 0,790**, kurva melewati titik operasi (P 0,799 pada R 0,761). Sapuan minNeighbors 0–10: F1 maks 0,807 (mn 8). | AP 0,593 tetap dilaporkan sebagai AP utama (aturan PRD), 0,790 ditulis sebagai analisis tambahan; AP dihapus dari abstrak dan kesimpulan |
| 4. Kecepatan tidak setara | Valid | Akurasi per sisi terpanjang: Haar F1 640 = **0,853** (FP 7), 1280 = 0,811, 1920 = 0,790, asli = 0,779; YOLO 0,995 di semua ukuran. Interpolasi `INTER_AREA` (kecil) / `INTER_LINEAR` (besar); 1920 px = pembesaran dari 1440. | 3.4, 4.3, 5.3, abstrak, kesimpulan |
| 5. Klaim real-time luas | Valid | Mode berurutan (`cv2.setNumThreads(0)`, backend GCD): Haar asli 67,7 ms, 640 px 17,5 ms (57 citra/s); YOLO 61,4 ms (**16 citra/s**). | "CPU Apple M4 (10 thread)" di abstrak/hasil; "perangkat terbatas" diganti; keterbatasan |
| 6–7. LBPH oracle + galeri | Valid | Galeri manual + kotak terbesar: Haar 0,679 (McNemar vs manual p = 0,004), YOLO 0,857 (p = 0,63). Oracle: Haar 0,696 (p = 0,007), YOLO 0,857 (p = 0,50). Kesimpulan tidak berubah. | 3.6, 4.6, Tabel 8 (dua baris baru), 5.1 |
| 8. Konvensi kotak | Sebagian valid | IoU 0,3/0,4 = sama dengan 0,5; kriteria titik pusat F1 Haar 0,801. Tiga dari empat kotak Haar IoU < 0,5 berukuran 65–87 px di dalam wajah (bukan wajah utuh) — dugaan reviewer "sebenarnya menemukan wajah" tidak terbukti. Batas IoU kotak persegi √r/(2−√r): median 0,804, < 0,75 pada 19% wajah → IoU 0,75 memang tidak adil bagi Haar. | 4.2, kontribusi kedua |
| 9. Kontradiksi 5.1 | Valid | Kotak Haar lebar 1,17× tetapi tinggi 0,91× manual; tepi bawah di atas dagu pada 90% pasangan TP | 5.1 |
| 10. Jarak / scope | Valid | Proksi jarak = tinggi kotak manual ÷ tinggi citra (median 0,54; 0,21–0,85). Recall Haar: < 0,45 → 0,455; 0,45–0,60 → 0,79–0,89; ≥ 0,60 → 0,690. Rentang sempit, jarak optimal belum bisa ditentukan. | Tabel 7, 4.4, keterbatasan; komentar: konfirmasi LBPH dan jarak ke dosen |
| 11. Inkonsistensi data | Valid | EXIF: 7 foto iPhone 15, 4 foto iPad (A16); 177 foto 1440×960 tanpa metadata | 3.2, Pernyataan kontribusi; komentar minta perangkat 177 foto; keterbatasan satu anotator |
| 12. Novelty / ceiling | Valid | — | Kontribusi kedua (batas IoU kotak persegi), keterbatasan ceiling effect |

Butir *minor* (font, nomor persamaan, nama, typo, desimal, judul 4.4, italic/bold) dikerjakan tim sendiri.
