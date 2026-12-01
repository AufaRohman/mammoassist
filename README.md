# MammoAssist: Breast Mass Malignancy Estimation from Mammograms

> **EN:** A local web app that estimates the probability that a breast mass is **malignant vs benign** from mammography images, as a **decision-support tool** (refer for biopsy or follow-up), not a diagnostic device. It runs a full medical image processing pipeline (median filter → CLAHE → Canny → Otsu segmentation → 1,871 radiomic/texture features → classical ML), trained on the public **CBIS-DDSM** dataset with **patient-grouped validation** and a one-time evaluation on the official test split to avoid data leakage.
>
> **Stack:** Python · Flask · scikit-learn · OpenCV · scikit-image · ReportLab
> Course project (Biomedical Signal Processing), Medical Technology, ITS, 2026.
> **My role:** Team lead. Led the group and built the core of the system: the image processing pipeline, radiomic feature extraction, model training with leakage-free validation, and the Flask web app.
> **Result (official CBIS-DDSM test split, 378 mass images never seen in training):** AUC **0.70** (95% CI 0.64–0.76), sensitivity **0.89**, specificity **0.32**, NPV 0.82 · Gradient Boosting, picked by 5-fold patient-grouped CV (CV AUC 0.77) · the threshold favours sensitivity, so few malignant masses are missed at the cost of many false alarms · literature benchmark for this setup is AUC ≈ 0.80–0.86, so there is still a gap to close

**Why it matters:** di banyak daerah di Indonesia, akses ke radiolog terbatas, sehingga kanker payudara sering ditemukan di stadium lanjut. Alat bantu seperti ini bisa membantu tenaga kesehatan memprioritaskan rujukan.

**Highlights**
- Interactive **"How it works"** pages: setiap tahap pengolahan citra bisa dicoba dengan slider (noise + median filter, CLAHE + histogram, ambang Canny dan Otsu, ambang rujukan vs sensitivitas/spesifisitas)
- Explainability: occlusion map + tabel "bagaimana jinak dan ganas dibedakan" (nilai ciri pasien vs median kelas, AUC tiap ciri)
- Honest validation: deteksi gambar kembar (dHash), group k-fold per pasien, ambang rujukan ditetapkan agar ≥90% kasus ganas tertangkap
- PDF report, riwayat pasien dengan kode anonim (sesuai UU PDP No. 27/2022)

> Dataset citra dan model terlatih tidak disertakan di repo. Lihat bagian "Memakai dataset CBIS-DDSM" untuk menyiapkannya.

---

## Dokumentasi (ID)

Aplikasi web lokal untuk memperkirakan peluang keganasan tumor payudara dari citra mamografi, sebagai **alat bantu keputusan** (rujuk biopsi atau pemantauan ulang). Bukan alat diagnosis.

## Memakai dataset CBIS-DDSM (disarankan)

CBIS-DDSM berisi citra mamografi asli (tanpa augmentasi) dengan label patologi hasil biopsi. Aplikasi memakai **potongan area massa beserta jaringan di sekitarnya** dari dataset ini dan membandingkan **jinak vs ganas**.

> **Pembaruan v1.2:** jalankan ulang `Siapkan CBIS-DDSM.bat` sekali. Konverter kini memotong langsung dari mamografi utuh, berupa kotak persegi 2× ukuran massa (lokasi massa dari file mask), karena tepi dan jaringan di sekitar massa adalah petunjuk utama keganasan. Bila mamografi utuh/mask tidak lengkap (<80% berhasil), konverter otomatis kembali memakai potongan bawaan.

1. Unduh dari Kaggle: https://www.kaggle.com/datasets/awsaf49/cbis-ddsm-breast-cancer-image-dataset (sekitar 5 GB), lalu ekstrak. Folder hasil ekstrak berisi subfolder `csv` dan `jpeg`.
2. Tutup aplikasi jika sedang berjalan, lalu klik dua kali **`Siapkan CBIS-DDSM.bat`**. Seret folder hasil ekstrak ke jendela itu dan tekan Enter.
   - Data dan model lama **tidak dihapus**, hanya dipindahkan ke `data_lama_TANGGAL` dan `models_lama_TANGGAL`.
   - Hasilnya: `data\benign`, `data\malignant`, `data\cbis_ddsm_metadata.csv` (BI-RADS, bentuk dan tepi massa, densitas, untuk analisis skripsi), dan `data\dataset_info.json`.
3. Jalankan aplikasi, buka **Latih Model**, lalu **Mulai pelatihan**.
4. Di menu **Analisis**, unggah mamografi lalu **tarik kotak di sekitar massa** (lokasi dari hasil USG atau radiolog). Jika gambar sudah berupa potongan area tumor, centang pilihan yang tersedia.

Validasi dikelompokkan **per pasien**: tampilan CC dan MLO dari pasien yang sama selalu berada di kelompok yang sama, sehingga akurasi tidak tampak tinggi secara semu. Pembagian **train/test resmi** CBIS-DDSM dipakai: model dan ambang dipilih hanya dari data latih, lalu dinilai **sekali** pada data uji resmi, lengkap dengan rentang kepercayaan 95% AUC.

**Target yang realistis:** penelitian dengan pembagian resmi dan tanpa kebocoran data melaporkan AUC sekitar 0,80–0,86 untuk klasifikasi massa jinak vs ganas pada CBIS-DDSM. Angka di atas 0,95 pada dataset ini hampir selalu tanda kebocoran data.

## Cara Kerja interaktif (v1.4)

Menu **Cara Kerja** di sidebar berisi submenu tiap tahap pipeline: 1 Akuisisi citra, 2 Preprocessing, 3 Processing,
4 Analisis (4a Segmentasi, 4b Ekstraksi fitur, 4c Klasifikasi), dan 5 Visualisasi & interpretasi. Tiap halaman berisi:

- **Pemilih gambar**: pemeriksaan terakhir, contoh sintetis jinak/ganas (bukan pasien asli), atau unggah gambar sendiri.
- **Bagian "Coba"**: slider sebelum/sesudah dan pengatur parameter yang langsung mengubah gambar, misalnya inspeksi angka
  piksel, noise + median/rata-rata, CLAHE + histogram, ambang Canny, ambang segmentasi Otsu/manual + ciri yang ikut berubah,
  ambang rujukan vs sensitivitas/spesifisitas (100 pasien ganas & 100 jinak), dan simulator kategori hasil.
  Tombol **"Setelan aplikasi"** mengembalikan parameter ke nilai yang dipakai aplikasi.
- **Intinya** (3 poin) dan **Baca detail** (penjelasan lengkap, contoh hitungan, istilah, pertanyaan umum).
- **Slot motion**: unggah video/GIF/gambar atau tempel tautan lewat tombol "Isi motion", atau taruh file di folder
  `motion/` (daftar nama file ada di `motion/BACA_SAYA.txt`). Folder ini tidak tertimpa saat aplikasi diperbarui.

> Simulasi ambang (4c) dan tabel nilai khas jinak/ganas membutuhkan **latih ulang ML klasik** dengan versi ini.

## Alur pemrosesan citra (v1.3)

Setiap analisis menampilkan 5 tahap pengolahan citra medis, lengkap dengan gambar dan angka tiap tahap
(juga ada di menu **Cara Kerja** dan di laporan PDF):

1. **Akuisisi**: mamografi diunggah, lokasi massa ditandai dengan kotak.
2. **Preprocessing**: area massa dipotong (persegi 2× kotak), skala abu-abu, **median filter 3×3**, ukuran diseragamkan 512×512.
3. **Processing**: **CLAHE** (perjelas kontras, histogram sebelum/sesudah) dan **deteksi tepi Canny**.
4. **Analisis**:
   - **Segmentasi** massa: ambang **Otsu** + morfologi (opening/closing) + isi lubang → mask dan kontur massa.
   - **Ekstraksi fitur**: 11 ciri radiologis dari hasil segmentasi (kebulatan, solidity, ketidakrataan & kekasaran tepi,
     jumlah lekukan/duri, ketajaman tepi, kontras, densitas, keragaman tekstur, entropi, rasio panjang/lebar), ditambah
     tekstur GLCM/LBP, intensitas, dan HOG.
   - **Klasifikasi**: model ML klasik (scikit-learn) → peluang ganas.
5. **Visualisasi & interpretasi**: peluang vs ambang rujukan, rekomendasi, peta perhatian, dan tabel
   **"Bagaimana jinak dan ganas dibedakan"**: nilai tiap ciri pasien dibandingkan dengan nilai khas (median) massa jinak dan
   ganas di data latih, beserta daya pembeda (AUC) tiap ciri.

> **Setelah memperbarui ke v1.3 atau lebih baru, latih ulang ML klasik** (menu Latih Model). Fitur baru membuat model lama tidak cocok lagi.

## Hanya machine learning klasik (v1.5)

Sesuai arahan pembimbing, aplikasi kini **hanya memakai machine learning klasik** (scikit-learn). Semua bagian deep learning
(EfficientNet, Grad-CAM, PyTorch, `Pasang Deep Learning.bat`, pilihan mesin, epoch, dan arsitektur) sudah dihapus.
PyTorch tidak dibutuhkan lagi. Bila sebelumnya pernah melatih deep learning, file `models\dl_model.pt` dan `models\dl_model.json`
boleh dihapus; aplikasi tidak membacanya lagi.

## Cara memakai (Windows)

1. Pasang **Python 3.11** dari https://www.python.org/downloads/ dan centang **"Add python.exe to PATH"**.
2. Salin citra Anda ke folder data:
   ```
   data\normal\      citra normal (opsional, boleh dikosongkan)
   data\benign\      citra tumor jinak
   data\malignant\   citra tumor ganas
   ```
   Format: PNG, JPG, BMP, TIFF, PGM, atau DICOM (.dcm). Subfolder di dalamnya juga dibaca. File mask (nama berisi `_mask`) dilewati otomatis. Nama folder `Normal`, `Benign`, `Malignant` (huruf besar) juga diterima.
3. Klik dua kali **`Jalankan Aplikasi.bat`**.
   - Pertama kali: membuat lingkungan Python, memasang paket (butuh internet, beberapa menit), tidak ada unduhan besar.
   - Browser akan terbuka di `http://127.0.0.1:5000`. Biarkan jendela hitam tetap terbuka selama aplikasi dipakai.
4. Di aplikasi, buka **Latih Model**, lalu klik **Mulai pelatihan** (ML klasik, beberapa menit, tanpa internet).
5. Setelah selesai, buka **Analisis** dan unggah citra mamografi.

File `.bat` lainnya:
- **`Latih Model.bat`**: melatih model lewat jendela perintah (sama dengan menu Latih Model).
- **`Siapkan CBIS-DDSM.bat`**: menyusun dataset CBIS-DDSM ke folder data.
- **`Buat Aset Motion.bat`**: mengekspor aset untuk motion Remotion (gambar tiap tahap, lapisan transparan, data.json berisi histogram, grid piksel, kontur, ciri, dan peluang) ke folder `aset_motion/`, dari pemeriksaan di aplikasi dan contoh sintetis jinak/ganas.
- **`Ambil Contoh Uji.bat`**: mengambil 5 kasus jinak + 5 kasus ganas dari data uji resmi CBIS-DDSM ke folder `contoh_uji` (mamografi utuh, gambar panduan lokasi massa, dan kunci jawaban) untuk dicoba di menu Analisis.

## Fitur

| Menu | Isi |
| --- | --- |
| Analisis | Unggah citra, peluang per kelas, peluang ganas dengan ambang rujukan, rekomendasi tindak lanjut, peta perhatian model dengan pengatur transparansi, peringatan kualitas citra, laporan PDF |
| Riwayat Pasien | Daftar pasien (kode anonim) dengan tren mini, grafik tren peluang keganasan, perbandingan dua pemeriksaan, hapus pemeriksaan |
| Cara Kerja | Diagram alur 5 tahap, kriteria BI-RADS jinak vs ganas, tabel nilai khas tiap ciri dari data latih, alur pelatihan |
| Tentang Model | Hasil uji resmi + rentang kepercayaan 95% AUC, pembanding validasi, AUC, sensitivitas, spesifisitas, NPV, kinerja per kelas, confusion matrix, perbandingan dengan baseline, ringkasan dataset, keterbatasan |
| Latih Model | Cek kesiapan dataset, pelatihan ML klasik dengan progres dan log langsung, tombol berhenti |

## Cara kerja model

**Preprocessing:** citra dibaca sebagai abu-abu 8-bit. Untuk mamografi utuh: area payudara dipotong, arah diseragamkan (payudara di kiri). Untuk potongan area tumor (CBIS-DDSM): area yang ditandai pengguna dipotong. Untuk potongan area tumor (CBIS-DDSM): kotak yang ditandai pengguna diperluas menjadi persegi 2× ukuran massa, sama seperti data latih. Lalu kontras diperjelas dengan CLAHE dan citra dijadikan persegi (512 px untuk potongan area tumor, 256 px untuk mamografi utuh).

**Model machine learning klasik:** 1.871 fitur per massa: intensitas, tekstur (GLCM, LBP), arah tepi (HOG), bentuk, dan 11 ciri radiomik dari hasil segmentasi. Membandingkan Logistic Regression, Random Forest, dan Gradient Boosting terhadap baseline, memilih yang terbaik. Penjelasan dengan **peta oklusi**.

**Validasi yang jujur:**
- Gambar kembar dideteksi dengan sidik jari gambar (dHash), dan citra dari pasien yang sama (nama file berisi ID seperti `P_00038`) dikenali. Keduanya selalu ditempatkan di kelompok yang sama saat validasi, agar akurasi tidak tampak tinggi secara semu.
- Hindari dataset yang sudah diaugmentasi sebelum diunggah (mis. versi putar/balik dari gambar yang sama), karena salinan yang diputar tidak selalu terdeteksi.
- 5-fold stratified group cross-validation pada data latih.
- Bila ada split resmi (CBIS-DDSM): data uji resmi hanya dipakai sekali di akhir. Hasil inilah yang ditampilkan dan layak dilaporkan di skripsi.
- **Ambang rujukan** dipilih agar minimal 90% kasus ganas pada data validasi tertangkap (dan tidak pernah di atas 50%). Peluang ganas di atas ambang = *risiko tinggi*; sedikit di bawahnya atau model ragu = *perlu ditinjau*; selebihnya = *risiko rendah*.

## Struktur folder

```
MammoAssist\
  Jalankan Aplikasi.bat     peluncur utama
  Latih Model.bat           pelatihan lewat jendela perintah
  app.py                    server web (Flask)
  core\                     preprocessing, fitur, model, pelatihan, riwayat, laporan PDF
  templates\, static\       tampilan
  data\                     citra latih (Anda isi)
  models\                   model terlatih dan metrik (dibuat otomatis)
  storage\                  riwayat pemeriksaan dan gambar hasil (dibuat otomatis)
```

## Pemecahan masalah

- **"Python tidak ditemukan"**: pasang ulang Python dan centang "Add python.exe to PATH".
- **Port 5000 dipakai aplikasi lain**: jalankan `set MAMMOASSIST_PORT=5050` di jendela perintah sebelum `Jalankan Aplikasi.bat`.
- **Mulai dari awal**: hapus folder `models\` (model) atau `storage\` (riwayat).

## Keterbatasan

- Bukan alat diagnosis; kepastian keganasan hanya dari histopatologi.
- Kinerja bergantung pada dataset; dataset publik luar negeri belum tentu mewakili pasien Indonesia.
- Fitur pemantauan membandingkan keluaran model antarwaktu dan belum divalidasi dengan data pemeriksaan berulang.
- Peta perhatian menunjukkan alasan model, bukan batas tumor.
- Gunakan kode anonim; jangan memasukkan identitas pasien (UU No. 27 Tahun 2022 tentang Pelindungan Data Pribadi).
