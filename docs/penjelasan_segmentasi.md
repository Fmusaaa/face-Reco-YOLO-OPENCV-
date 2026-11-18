# Penjelasan E10 — Segmentasi warna kulit sebagai praproses deteksi wajah

Dokumen belajar dan bahan presentasi. Isinya: konsep, desain eksperimen, penjelasan kode baris demi baris,
cara membaca setiap tabel dan grafik, hasil, dan pertanyaan yang mungkin muncul saat presentasi.

**Ringkasan satu paragraf.** Pada 188 foto, saringan kulit yang dipasang *sesudah* Haar (varian B) menurunkan
false positive Haar dari 36 menjadi 19 tanpa kehilangan satu wajah pun (precision 0,799 → 0,883; uji McNemar per
foto p = 0,001). Pencarian *hanya di area kulit* (varian A) tidak mempercepat Haar, malah memperlambat
(19,5 → 25,8 ms per foto), karena tembok krem dan latar berwarna kayu ikut dianggap kulit sehingga area pencarian
tetap hampir seluruh foto. Untuk YOLOv8n-face, saringan kulit hampir tidak berpengaruh (FP 2 → 1). Dugaan bahwa
segmentasi menurunkan recall di cahaya redup **belum teruji**, karena dataset hampir tidak berisi wajah gelap.

---

## 1. Konsep dasar

### 1.1 Apa itu segmentasi warna kulit?

Segmentasi = memisahkan citra menjadi bagian-bagian. Segmentasi warna kulit memisahkan piksel yang warnanya
"seperti kulit" dari piksel lainnya. Hasilnya **mask**: citra hitam-putih seukuran foto, putih (255) = kulit,
hitam (0) = bukan kulit.

> **Analogi:** mencari teman berbaju oranye di konser. Kamu tidak memeriksa wajah semua orang; kamu cari warna
> oranye dulu, lalu memeriksa lebih teliti hanya di situ.

### 1.2 Kenapa YCbCr (atau HSV), bukan RGB?

Di **RGB**, kecerahan bercampur di ketiga kanal. Wajah yang sama di lampu terang dan redup punya nilai R, G, B
yang sangat berbeda, sehingga ambang "kulit" di RGB mudah meleset kalau cahayanya berubah.

**YCbCr** memisahkan informasi:

| Kanal | Artinya |
|---|---|
| Y | kecerahan (*luma*), 0 = gelap, 255 = terang |
| Cb | seberapa "biru" warna dibanding kecerahannya |
| Cr | seberapa "merah" warna dibanding kecerahannya |

Kulit manusia dari berbagai warna kulit ternyata berkumpul di daerah Cb–Cr yang sempit, karena warna kulit
terutama ditentukan oleh darah (merah) dan melanin (yang lebih memengaruhi kecerahan). Jadi kita cukup memberi
ambang di Cb dan Cr dan **mengabaikan Y**. **HSV** idenya sama: H (jenis warna) dipisah dari V (kecerahan).

> **Analogi:** mengenali lagu dari **nadanya**, bukan dari **volumenya**. Volume (Y) boleh naik-turun, nadanya
> (Cb/Cr) tetap.

Ambang yang dipakai: **133 ≤ Cr ≤ 173 dan 77 ≤ Cb ≤ 127** (Chai & Ngan, 1999). Ambang ini diambil dari
literatur dan ditetapkan **sebelum** melihat hasil, supaya kita tidak "mengakali" ambang agar hasilnya bagus.

> Catatan OpenCV: `cv2.COLOR_BGR2YCrCb` menghasilkan urutan kanal **Y, Cr, Cb** (bukan Y, Cb, Cr).

### 1.3 Operasi morfologi

Mask mentah biasanya kotor: ada bintik putih kecil di latar dan lubang hitam di wajah (mata, alis, mulut bukan
warna kulit). Morfologi membersihkannya dengan sebuah *structuring element*, di sini elips 5×5 piksel.

| Operasi | Cara kerja | Efek |
|---|---|---|
| Erosi | piksel tetap putih hanya bila seluruh elips di sekitarnya putih | bentuk putih menyusut |
| Dilasi | piksel jadi putih bila ada satu saja piksel putih di dalam elips | bentuk putih membesar |
| **Opening** = erosi lalu dilasi | bintik yang lebih kecil dari elips hilang saat erosi dan tidak kembali | buang bintik |
| **Closing** = dilasi lalu erosi | lubang kecil tertutup saat dilasi dan tidak terbuka lagi | tutup lubang |

Setelah itu, **blob** (gumpalan putih yang saling terhubung) yang luasnya < 0,2% luas foto dibuang.

> **Analogi:** mengecat tembok. Opening = mengamplas noda kecil, closing = menambal lubang paku, buang blob kecil =
> membersihkan sisa cat yang menetes.

### 1.4 Bagaimana segmentasi bisa membantu atau merugikan

| Membantu | Merugikan |
|---|---|
| FP Haar di latar (pola tirai, bayangan, tekstur) biasanya tidak berwarna kulit, jadi kotaknya bisa dibuang | Cahaya redup atau berwarna (lampu kuning/biru) menggeser Cb/Cr keluar rentang, sehingga wajah ikut terbuang |
| Bila kulit hanya sebagian kecil foto, Haar cukup mencari di area itu, jadi lebih cepat | Latar krem, kayu, atau kardus berwarna mirip kulit ikut lolos, sehingga saringan tidak berguna di situ |
| | FP Haar yang jatuh **di dalam wajah** (kotak kecil di mata atau mulut) tidak terbuang karena sekelilingnya memang kulit |

---

## 2. Desain eksperimen

### 2.1 Varian

| Varian | Cara kerja | Yang diuji |
|---|---|---|
| `haar` | Haar seperti di paper (resolusi asli, scaleFactor 1,1, minNeighbors 5, minSize 30, ekualisasi histogram) | pembanding |
| `haar_segA` | **Pra-pencarian:** mask → kotak tiap blob (+15% tiap sisi, yang bertumpuk digabung) → Haar hanya di dalam kotak itu | kecepatan |
| `haar_segB` | **Pasca-filter:** Haar di seluruh foto → kotak dengan piksel kulit < 40% dibuang | penurunan FP |
| `yolo_n` | YOLOv8n-face seperti di paper | pembanding modern |
| `yolo_n_segB` | YOLO + pasca-filter yang sama | apakah segmentasi berguna untuk detektor modern |

### 2.2 Parameter yang dikunci sebelum melihat hasil

Semua ada di `configs/experiment.yaml` bagian `skin_segmentation` dan dicatat di PRD §12.2 butir 21–26:

| Parameter | Nilai | Alasan |
|---|---|---|
| `cb_range`, `cr_range` | 77–127, 133–173 | Chai & Ngan (1999) |
| `kernel` | 5 | elips 5×5, opening lalu closing, masing-masing 1 iterasi |
| `min_blob_ratio` | 0,002 | blob < 0,2% luas foto dibuang (sama dengan detektor `ycbcr`) |
| `roi_margin` | 0,15 | blob kulit sering memotong dahi yang tertutup rambut; Haar perlu melihat wajah utuh |
| `skin_fraction` | 0,4 | ambang utama varian B |
| `skin_fraction_sensitivity` | 0,2 / 0,3 / 0,4 / 0,5 | hanya eksplorasi |
| `exclude` | S01/020 | sama dengan naskah 188 foto |

**Kenapa dikunci?** Kalau ambang dipilih sesudah melihat hasil, kita bisa tanpa sadar memilih angka yang membuat
hipotesis "terbukti". Karena itu analisis sensitivitas ambang diberi label **eksplorasi**: ambang lain dipilih
pada data yang sama, jadi tidak boleh dipakai untuk mengklaim "ambang terbaik".

### 2.3 Protokol evaluasi (sama dengan E9 dan paper)

- Pencocokan satu-ke-satu greedy, IoU ≥ 0,5 → TP, FP, FN.
- Precision dan recall dengan interval Wilson 95%; F1 dan AP tanpa interval.
- AP: run ambang rendah yang sama dengan paper, lalu disaring atau dicari dengan aturan varian yang sama.
- Waktu: median per foto dari 1 pemanasan + 5 ulangan, resolusi asli, CPU, **termasuk** waktu segmentasi.
- Uji McNemar eksak berpasangan (lihat §5.2).

---

## 3. Cara menjalankan

```bash
source .venv/bin/activate
python -m pcdface eval-seg --input data/DATASET-MUSANG-PCD            # ±5 menit, hasil ke results/segmentation/
python -m pcdface eval-seg --input data/DATASET-MUSANG-PCD --no-timing  # tanpa uji waktu
python -m pcdface eval-seg --synthetic                                # uji jalur tanpa foto asli
pytest tests/test_skin_segmentation.py                                # tes unit E10
```

Deteksi disimpan di `results/segmentation/deteksi/`, jadi run kedua tidak mendeteksi ulang (kecuali uji waktu).
Hasil eksperimen lama (`results/e9*`, `results/paper_188`) tidak disentuh. Folder `results/` tidak di-commit,
karena contoh visualnya tetap berisi foto peserta walaupun wajahnya diburamkan.

---

## 4. Penjelasan kode

Berkas: `src/pcdface/detection/skin_seg.py` (segmentasi dan dua varian) dan
`src/pcdface/experiments/e10_skin_segmentation.py` (eksperimen). Perintah CLI ada di
`src/pcdface/tools/eval_segmentation.py`.

### 4.1 `segment_skin` — membuat mask

```python
def segment_skin(image_bgr, params):
    raw = skin_mask(image_bgr, params)          # hanya memakai cb_range dan cr_range
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (params.kernel, params.kernel))
    opened = cv2.morphologyEx(raw, cv2.MORPH_OPEN, kernel)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
    return SkinMask(raw, opened, closed, remove_small_blobs(closed, params.min_blob_ratio))
```

| Baris | Penjelasan |
|---|---|
| `skin_mask(...)` | Dipakai ulang dari `detection/ycbcr.py`. Isinya `cv2.cvtColor(..., BGR2YCrCb)` lalu `cv2.inRange` dengan batas `[0, 133, 77]`–`[255, 173, 127]`. Kanal Y diberi rentang 0–255 (diabaikan). Hasil: 255 bila kulit, 0 bila bukan. |
| `getStructuringElement(MORPH_ELLIPSE, (5, 5))` | Membuat "kuas" berbentuk elips 5×5 untuk morfologi. Elips lebih cocok untuk bentuk wajah yang membulat daripada persegi. |
| `MORPH_OPEN` | Opening: buang bintik putih kecil. |
| `MORPH_CLOSE` | Closing: tutup lubang hitam kecil (mata, alis). |
| `remove_small_blobs(...)` | Buang gumpalan putih < 0,2% luas foto. |
| `SkinMask(...)` | Menyimpan keempat tahap supaya bisa divisualisasikan; varian A dan B memakai `final`. |

### 4.2 `remove_small_blobs` — membuang gumpalan kecil

```python
count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
min_area = min_ratio * mask.shape[0] * mask.shape[1]
keep = np.zeros(count, dtype=bool)
keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area      # label 0 = latar
return np.where(keep[labels], 255, 0).astype(np.uint8)
```

| Baris | Penjelasan |
|---|---|
| `connectedComponentsWithStats` | Memberi nomor (label) pada setiap gumpalan putih yang terhubung. 8-tetangga = piksel diagonal juga dihitung tersambung. `stats` berisi kotak dan luas tiap label. |
| `min_area` | 0,2% × luas foto, dalam piksel. |
| `keep[1:] = ...` | Label 0 selalu latar (hitam), jadi dilewati. Label lain dipertahankan bila luasnya cukup. |
| `np.where(keep[labels], 255, 0)` | Setiap piksel melihat labelnya; jadi putih kalau labelnya dipertahankan. |

### 4.3 `skin_fraction` — berapa persen kotak berisi kulit

```python
x0, y0 = max(0, x), max(0, y)
x1, y1 = min(mask.shape[1], x + w), min(mask.shape[0], y + h)
if x1 <= x0 or y1 <= y0:
    return 0.0
return float(np.count_nonzero(mask[y0:y1, x0:x1])) / ((x1 - x0) * (y1 - y0))
```

Kotak dipotong di tepi foto dulu (kotak YOLO bisa sedikit keluar foto), lalu dihitung jumlah piksel putih dibagi
luas kotak. Hasilnya 0–1: misalnya 0,85 artinya 85% isi kotak berwarna kulit.

### 4.4 `skin_regions` dan `merge_overlapping` — kotak pencarian varian A

```python
for label in range(1, count):
    x, y, w, h = stats[label, :4]
    dx, dy = round(margin * w), round(margin * h)
    x0, y0 = max(0, x - dx), max(0, y - dy)
    x1, y1 = min(width, x + w + dx), min(height, y + h + dy)
    regions.append((x0, y0, x1 - x0, y1 - y0))
return merge_overlapping(regions)
```

| Langkah | Penjelasan |
|---|---|
| Kotak tiap blob | `stats` dari connected components sudah berisi kotak pembatas tiap blob. |
| `dx`, `dy` | Perlebaran 15% dari lebar dan tinggi blob ke setiap sisi, supaya dahi atau dagu yang terpotong mask tetap ikut dicari. |
| `max(0, ...)`, `min(width, ...)` | Jangan sampai kotak keluar foto. |
| `merge_overlapping` | Kotak yang saling tumpang tindih digabung menjadi kotak pembatas keduanya, diulang sampai tidak ada yang bertumpuk. Tujuannya supaya satu wajah tidak dicari (dan terdeteksi) dua kali. |

### 4.5 `SkinPreSearchDetector.detect` — varian A

```python
mask = segment_skin(image_bgr, self.params).final
regions = skin_regions(mask, self.params.roi_margin)
for rx, ry, rw, rh in regions:
    result = self.base.detect(image_bgr[ry:ry + rh, rx:rx + rw])
    boxes += [(x + rx, y + ry, w, h) for x, y, w, h in result.boxes]   # koordinat potongan → foto
```

| Baris | Penjelasan |
|---|---|
| `image_bgr[ry:ry+rh, rx:rx+rw]` | Memotong foto (*crop*). Indeks NumPy: baris (y) dulu, lalu kolom (x). |
| `self.base.detect(...)` | Haar biasa dijalankan **hanya** pada potongan itu. Ekualisasi histogram Haar juga dihitung pada potongan, bukan pada seluruh foto, dan ini bisa sedikit mengubah hasil. |
| `x + rx, y + ry` | Kotak dari Haar berkoordinat potongan, jadi digeser kembali ke koordinat foto. |
| Waktu | Diukur dari awal segmentasi sampai semua potongan selesai, jadi biaya segmentasi ikut dihitung. |

### 4.6 `keep_skin_boxes` dan `SkinPostFilterDetector.detect` — varian B

```python
fractions = [skin_fraction(mask, box) for box in boxes]
keep = [i for i, f in enumerate(fractions) if f >= threshold]
return [boxes[i] for i in keep], ([scores[i] for i in keep] if scores is not None else None), fractions
```

Detektor dasar dijalankan di seluruh foto. Untuk setiap kotak dihitung proporsi kulitnya; kotak dengan proporsi
≥ 0,4 dipertahankan beserta skornya (skor dipakai untuk AP). Karena varian B **hanya membuang kotak**, ia tidak
mungkin menemukan wajah baru. Akibatnya recall tidak bisa naik, paling banter tetap.

### 4.7 Eksperimen (`e10_skin_segmentation.py`)

| Fungsi | Isi |
|---|---|
| `select_photos` | Ambil 188 foto E9 tanpa S01/020 (dari `exclude` di config). |
| `cached_records` | Jalankan detektor pada semua foto (titik operasi dan run AP) dan simpan ke `results/segmentation/deteksi/`; run berikutnya memakai cache. |
| `measure_skin` | Untuk setiap foto: buat mask, hitung proporsi kulit setiap kotak (deteksi dan manual), kotak pencarian A, kecerahan wajah, dan seberapa luas foto yang dianggap kulit. Mask penuh tidak disimpan supaya hemat memori. |
| `post_filter` | Varian B dari deteksi detektor dasar yang tersimpan. Hasilnya identik dengan menjalankan `SkinPostFilterDetector`, karena Haar dan YOLO deterministik (hasilnya selalu sama untuk foto yang sama). |
| `outcomes` | Pencocokan IoU ≥ 0,5 per foto: TP, FP, FN, wajah mana yang terdeteksi, IoU pasangan, dan kotak FP. |
| `counts_row` | Menjumlahkan TP/FP/FN semua foto, lalu menghitung precision dan recall (dengan Wilson), F1, dan rata-rata IoU. |
| `mcnemar_rows` | Menghitung pasangan diskordan dan p McNemar (§5.2). |
| `lost_faces` | Daftar wajah yang terdeteksi pembanding tetapi hilang di varian, beserta dugaan penyebabnya. |
| `fp_location_rows` | Diagnostik mekanisme: FP pembanding jatuh di dalam wajah atau di latar, dan berapa yang dibuang varian B. |
| `measure_times` | Waktu kelima varian dengan detektor pembungkus yang sebenarnya: 1 pemanasan + 5 ulangan per foto, median. |

Contoh baris inti `counts_row`:

```python
tp, fp, fn = (sum(getattr(o, k) for o in outs) for k in ("tp", "fp", "fn"))
p, r = wilson(tp, tp + fp, level), wilson(tp, tp + fn, level)
"f1": 2 * tp / (2 * tp + fp + fn)
```

- precision = TP ÷ (TP + FP): dari semua kotak yang ditebak, berapa yang benar wajah.
- recall = TP ÷ (TP + FN): dari semua wajah sebenarnya, berapa yang ketemu.
- F1 = 2TP ÷ (2TP + FP + FN): rata-rata harmonik precision dan recall.

---

## 5. Cara membaca hasil (`results/segmentation/`)

### 5.1 `e10_ringkasan` dan `grafik_e10_metrik.png`

Satu baris per varian: TP, FP, FN, precision dan recall (dengan `_low`/`_high` = batas Wilson 95%), F1, rata-rata
IoU, jumlah foto yang punya FP, AP, serta median dan persentil ke-90 waktu.

Cara membaca:

1. Bandingkan varian dengan pembandingnya (Haar dengan Haar + seg, YOLO dengan YOLO + seg).
2. **FP turun dan TP tetap** = saringan bekerja tanpa merugikan.
3. **TP turun** = saringan membuang wajah asli; cek `e10_wajah_hilang`.
4. Di grafik, garis galat adalah interval Wilson. Kalau interval dua batang **tumpang tindih**, itu bukan bukti
   keduanya sama. Untuk menguji beda dua varian pada foto yang sama, pakai uji berpasangan (§5.2).

### 5.2 `e10_mcnemar`

Uji McNemar membandingkan dua metode **pada data yang sama**. Kasus yang hasilnya sama (sama-sama benar atau
sama-sama salah) tidak memberi informasi tentang perbedaan, jadi yang dihitung hanya kasus yang **berbeda**:

| Kolom | Arti pada uji per wajah | Arti pada uji per foto |
|---|---|---|
| `hanya_pembanding` | wajah terdeteksi pembanding, hilang di varian | foto yang FP-nya hilang di varian |
| `hanya_varian` | wajah yang baru terdeteksi di varian | foto yang FP-nya muncul di varian |
| `p_mcnemar` | peluang mendapat ketimpangan sebesar ini bila sebenarnya kedua metode sama | sama |

Kalau p < 0,05, perbedaannya dianggap bukan kebetulan.

> **Analogi:** dua juri menilai 188 penyanyi. Penyanyi yang diloloskan atau digugurkan kedua juri tidak memberi
> tahu siapa yang lebih ketat. Yang penting adalah penyanyi yang **hanya** diloloskan satu juri.

Kenapa ada uji **per foto**? Varian B hanya membuang kotak, sehingga kolom `hanya_varian` pada uji per wajah
selalu 0. Uji per wajah hanya bisa mendeteksi kerugian (wajah hilang). Untuk menguji manfaatnya (FP berkurang),
dipakai uji per foto: "apakah foto ini masih punya FP?".

### 5.3 `e10_per_subjek`

Tabel ringkasan yang dipecah per subjek S01–S04. Gunanya melihat apakah efek segmentasi merata, atau hanya
terjadi pada satu orang atau satu latar foto tertentu.

### 5.4 `e10_wajah_hilang` dan `contoh_wajah_hilang/`

Satu baris per wajah yang hilang. Kolom `alasan`:

- `kotak deteksi berkulit x < 0,4`: varian B membuang kotak yang sebenarnya wajah.
- `pusat wajah di luar blob kulit`: varian A tidak pernah mencari di tempat wajah berada.
- `Haar gagal di dalam potongan`: wajah ada di area pencarian, tetapi Haar gagal pada potongan itu.

Kolom `kulit_kotak_manual` dan `kecerahan_wajah_Y` membantu menilai apakah wajah yang hilang memang gelap atau
kurang berwarna kulit. Gambar di `contoh_wajah_hilang/`:
- kiri: foto dengan wajah diburamkan; hijau = kotak manual, biru = pembanding, warna lain = varian;
- kanan: mask kulit (putih), oranye = kotak pencarian varian A.

### 5.5 `e10_lokasi_fp`

Menguji **mekanisme** hipotesis. Sebuah FP dihitung "di dalam wajah" kalau titik pusatnya jatuh di dalam kotak
manual (misalnya kotak kecil di mata), dan "di latar" kalau tidak. Kolom `dibuang_B_*` menunjukkan berapa yang
berhasil dibuang varian B. `median_kulit_fp_latar` adalah median proporsi kulit FP latar; kalau mendekati atau
melebihi 0,4, berarti latarnya sendiri berwarna mirip kulit.

### 5.6 `e10_kulit_wajah` dan `e10_mask_kulit`

- `e10_kulit_wajah`: seberapa baik mask menutupi wajah asli per subjek. Kolom `wajah_kulit_di_bawah_ambang` = 0
  berarti varian B tidak akan membuang kotak yang pas di wajah.
- `e10_mask_kulit`: seberapa luas foto yang dianggap kulit, dan seberapa luas area pencarian varian A. Nilai
  `luas_pencarian_A` = 1 berarti varian A tetap mencari di seluruh foto, sehingga tidak ada keuntungan kecepatan.

### 5.7 `e10_sensitivitas_ambang` dan `grafik_e10_sensitivitas.png` (EKSPLORASI)

Precision, recall, dan F1 varian B pada ambang 0,2–0,5. Garis putus-putus vertikal = ambang utama 0,4. Hanya
ambang 0,4 yang sah dilaporkan sebagai hasil utama. Ambang lain hanya menunjukkan apakah kesimpulannya berubah
kalau ambangnya digeser. Kalau garisnya datar, kesimpulannya tidak bergantung pada pilihan ambang.

### 5.8 `grafik_e10_waktu.png`

Batang = median ms per foto. Garis galat ke atas sampai persentil ke-90, artinya 90% foto selesai di bawah angka
itu. Semua waktu varian **sudah termasuk** waktu membuat mask.

---

## 6. Hasil dan jawaban hipotesis

| Varian | TP | FP | FN | Precision | Recall | F1 | AP | Median ms |
|---|---|---|---|---|---|---|---|---|
| Haar | 143 | 36 | 45 | 0,799 [0,734; 0,851] | 0,761 [0,695; 0,816] | 0,779 | 0,593 | 19,5 |
| Haar + seg A | 142 | 34 | 46 | 0,807 [0,742; 0,858] | 0,755 [0,689; 0,811] | 0,780 | 0,673 | 25,8 |
| Haar + seg B | 143 | 19 | 45 | 0,883 [0,824; 0,924] | 0,761 [0,695; 0,816] | 0,817 | 0,689 | 25,3 |
| YOLOv8n-face | 188 | 2 | 0 | 0,989 [0,962; 0,997] | 1,000 [0,980; 1,000] | 0,995 | 1,000 | 26,0 |
| YOLOv8n-face + seg B | 188 | 1 | 0 | 0,995 [0,971; 0,999] | 1,000 [0,980; 1,000] | 0,997 | 1,000 | 29,9 |

Uji McNemar eksak:

| Perbandingan | Per wajah (hilang / baru) | p | Per foto ber-FP (hilang / muncul) | p |
|---|---|---|---|---|
| Haar vs seg A | 2 / 1 | 1,000 | 3 / 2 | 1,000 |
| Haar vs seg B | 0 / 0 | 1,000 | **11 / 0** | **0,001** |
| YOLO vs seg B | 0 / 0 | 1,000 | 1 / 0 | 1,000 |

**Bagian 1 hipotesis — "segmentasi menekan FP Haar akibat latar": TERBUKTI untuk varian B.**
- FP turun dari 36 menjadi 19 (precision 0,799 → 0,883), dan 11 foto kehilangan semua FP-nya tanpa ada foto yang
  justru mendapat FP baru (p = 0,001).
- Dari 31 FP Haar yang jatuh di latar, 16 terbuang. Dari 5 FP di dalam wajah, hanya 1 yang terbuang, sesuai
  dugaan bahwa saringan kulit tidak bisa membuang FP di dalam wajah.
- 14 FP latar tersisa karena latarnya berwarna mirip kulit (median proporsi kulit FP latar 0,365, dekat ambang).

**Varian A tidak memberi keuntungan.** Median 52% piksel tiap foto dianggap kulit (tembok krem, kasur, kayu),
sehingga area pencarian varian A bermedian 100% foto (139 dari 188 foto ≥ 90%). Haar tetap memindai hampir seluruh
foto, ditambah biaya segmentasi, sehingga waktunya naik 19,5 → 25,8 ms. Hasil deteksi hampir sama: 2 wajah hilang
dan 1 wajah baru. Kedua wajah yang hilang berada di dalam area pencarian (alasan "Haar gagal di dalam potongan"),
sehingga penyebab yang paling mungkin adalah ekualisasi histogram yang kini dihitung pada potongan, bukan pada
seluruh foto. Wajah yang baru terdeteksi kemungkinan karena sebab yang sama, tetapi belum diperiksa satu per satu.

**Untuk YOLOv8n-face, segmentasi tidak berguna.** FP 2 → 1, tidak signifikan, dan waktu naik 26,0 → 29,9 ms.
YOLO sudah hampir tidak membuat FP, jadi tidak ada yang bisa diperbaiki saringan.

**Bagian 2 hipotesis — "recall turun di cahaya redup atau wajah berbayang": BELUM TERUJI.** Varian B tidak
kehilangan satu wajah pun, karena proporsi kulit kotak manual minimal 0,556 (> 0,4). Tetapi dataset hampir tidak
memuat wajah gelap: kecerahan wajah Y minimal 67 dan persentil ke-5 sebesar 86 dari 255. Jadi kita **tidak bisa
menyimpulkan** bahwa segmentasi aman di cahaya redup. Yang bisa disimpulkan: pada pencahayaan dataset ini, tidak
ada wajah yang hilang.

**Sensitivitas ambang (eksplorasi):** pada 0,2–0,5, FP Haar 20–18 dan recall tetap 0,761. Kesimpulannya tidak
bergantung pada pilihan ambang.

---

## 7. Keterbatasan dan saran

1. **Latar berwarna kulit.** Ambang Chai & Ngan bersifat global, sehingga tembok krem dan kayu ikut lolos. Saran:
   model kulit adaptif (misalnya ambang dari histogram Cb/Cr di sekitar wajah yang ditemukan), atau gabungkan
   dengan informasi tepi atau tekstur.
2. **Cahaya redup belum diuji.** Perlu foto dengan pencahayaan rendah atau berwarna (lampu kuning) yang dilabeli,
   supaya bagian kedua hipotesis benar-benar bisa diuji.
3. **Ambang dan margin ditetapkan sekali.** Ambang 0,4 dan margin 15% dipilih sebelum melihat hasil. Hasil
   sensitivitas hanya eksplorasi.
4. **Satu dataset kecil** (4 subjek, satu wajah berukuran besar per foto). Pada foto dengan banyak wajah kecil,
   pra-pencarian mungkin lebih berguna, karena area kulitnya relatif lebih kecil.
5. **Waktu pada satu laptop** (Apple M4, 10 thread). Selisih antar-run sekitar 1 ms.

---

## 8. Pertanyaan yang mungkin muncul saat presentasi

**Kenapa tidak pakai RGB?** Di RGB, kecerahan tercampur di ketiga kanal, sehingga ambang kulit berubah setiap
cahaya berubah. YCbCr memisahkan kecerahan (Y) dari warna (Cb, Cr), dan kulit berkumpul di daerah Cb–Cr yang
sempit.

**Kenapa varian A malah lebih lambat?** Karena latar berwarna mirip kulit membuat area pencarian tetap hampir
seluruh foto (median 100%), sementara biaya membuat mask tetap dibayar.

**Kenapa recall varian B tidak bisa naik?** Varian B hanya membuang kotak, tidak pernah menambah kotak. Paling
banter recall-nya sama dengan Haar.

**Apakah segmentasi membuat Haar menyamai YOLO?** Tidak. Precision Haar naik ke 0,883, tetapi recall tetap 0,761
karena wajah yang tidak ditemukan Haar (terutama wajah menyamping) tetap tidak ditemukan. YOLO: precision 0,989,
recall 1,000.

**Kenapa uji McNemar, bukan bandingkan interval Wilson?** Kedua varian dijalankan pada foto yang sama, jadi
datanya berpasangan. McNemar memanfaatkan pasangan itu dan hanya melihat kasus yang hasilnya berbeda. Interval
Wilson yang tumpang tindih tidak berarti tidak ada beda.

**Apakah ambang 0,4 dipilih supaya hasilnya bagus?** Tidak. Ambang ditulis di config dan PRD sebelum eksperimen
dijalankan, dan analisis ambang lain diberi label eksplorasi. Hasilnya pun hampir sama di 0,2–0,5.

---

## Rujukan

- D. Chai and K. N. Ngan, "Face segmentation using skin-color map in videophone applications," *IEEE Trans.
  Circuits Syst. Video Technol.*, vol. 9, no. 4, pp. 551–564, 1999, doi: 10.1109/76.767122.
- Q. McNemar, "Note on the sampling error of the difference between correlated proportions or percentages,"
  *Psychometrika*, vol. 12, no. 2, pp. 153–157, 1947, doi: 10.1007/BF02295996.
- E. B. Wilson, "Probable inference, the law of succession, and statistical inference," *J. Amer. Statist.
  Assoc.*, vol. 22, no. 158, pp. 209–212, 1927, doi: 10.1080/01621459.1927.10502953.
