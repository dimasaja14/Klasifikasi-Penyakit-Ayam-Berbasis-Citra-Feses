# Dashboard Penyakit Ayam: MobileNetV2 vs EfficientNetB0

Klasifikasi penyakit ayam dari foto feses (4 kelas: Coccidiosis, Sehat, Newcastle/NCD, Salmonella) pada **data tidak seimbang**, dengan **Grad-CAM**, dan dashboard Streamlit yang bisa menelusuri dan memprediksi **banyak foto sekaligus**.

**Analogi:** Colab = dapur (masak sekali, butuh GPU). VS Code = meja saji (dashboard dan notebook hanya menyajikan hasil masakan, cukup CPU laptop).

## Isi proyek

```
dashboard_ayam/
├─ app.py                      ← titik masuk dashboard
├─ ayam/                       ← kode (data, model, Grad-CAM, halaman dashboard)
├─ notebooks/
│  ├─ Latih_Colab_Ayam.ipynb   ← DIJALANKAN DI GOOGLE COLAB (latih + evaluasi + Grad-CAM → hasil_ayam.zip)
│  └─ Hasil_VSCode_Ayam.ipynb  ← dijalankan di VS Code (tanpa latih, membaca models/)
├─ scripts/cek_dataset.py      ← cek isi folder dataset
├─ data/                       ← TARUH FOTO DATASET DI SINI (satu folder per kelas)
├─ models/                     ← TARUH HASIL COLAB DI SINI (hasil_ayam.zip diekstrak)
├─ docs/PENJELASAN_Asisten.*   ← naskah tanya-jawab untuk menghadap asisten
└─ requirements.txt
```

## Langkah 1: latih di Google Colab (sekali saja)

1. Buka <https://colab.research.google.com>, *File → Upload notebook*, pilih `notebooks/Latih_Colab_Ayam.ipynb`.
2. *Runtime → Change runtime type → T4 GPU*.
3. Siapkan dataset (pilih satu):
   - **A (paling mudah):** biarkan sel data memakai `kagglehub`. Kalau Kaggle meminta login, isi sendiri di jendela resmi. Jangan pernah menempel token ke chat.
   - **B:** unduh ZIP dari <https://www.kaggle.com/datasets/allandclive/chicken-disease-1>, unggah ke panel file Colab (ikon folder di kiri), lalu jalankan sel "unzip".
   - **C:** taruh folder dataset di Google Drive, isi `DATA_ROOT` di sel konfigurasi.
4. *Runtime → Run all*. Di akhir, `hasil_ayam.zip` terunduh otomatis.
5. Kalau terasa lama: kecilkan `EPOCHS` (mis. 6) atau set `RUN_ABLASI = False` (melewatkan dua pelatihan pembanding tanpa class weight).

## Langkah 2: siapkan VS Code (Windows)

Buka folder `dashboard_ayam` di VS Code (*File → Open Folder*), lalu di terminal VS Code (PowerShell):

```powershell
py -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

(Pemasangan `torch` besar, beberapa ratus MB. Kalau gagal di Python 3.13, pasang Python 3.12 dan buat ulang `.venv` dengan `py -3.12 -m venv .venv`.)

- Tutup semua kernel notebook dan Streamlit sebelum memasang pustaka (kalau tidak, Windows bisa menolak menimpa berkas `.pyd`).
- Tidak perlu `activate`; memanggil `.venv\Scripts\python.exe` langsung sudah memakai lingkungan yang benar.
- Alternatif klik: *Terminal → Run Task…* lalu pilih tugas 1 sampai 4.

## Langkah 3: taruh hasil dan foto

1. Ekstrak `hasil_ayam.zip` **ke folder proyek** (bukan ke dalam `models/`). Hasilnya: `models/mobilenetv2.pth`, `models/efficientnetb0.pth`, `models/meta.json`, `models/metrics.json`, `models/split.json`, dst.
2. Ekstrak foto dataset ke `data/` (satu folder per kelas, atau dengan `train/` dan `test/` di atasnya; keduanya terbaca otomatis).
3. Cek: `.venv\Scripts\python.exe scripts\cek_dataset.py data` (menampilkan kelas, jumlah, foto rusak).

> Penting: foto di `data/` harus **dataset yang sama** dengan yang dipakai di Colab. Label "foto latih / uji" di dashboard dicocokkan lewat `kelas/nama_file`.

## Langkah 4: jalankan

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

Buka <http://localhost:8501>. Tautan langsung: `?page=galeri`, `?page=prediksi`, `?page=gradcam`, `?page=evaluasi`.

Notebook hasil: buka `notebooks/Hasil_VSCode_Ayam.ipynb`, *Select Kernel → .venv*, lalu *Run All*.

## Isi dashboard

| Menu | Fungsi |
|---|---|
| 🏠 Beranda | ringkasan dataset, sebaran kelas, rasio ketidakseimbangan, perbandingan model |
| 🖼️ Galeri dataset | telusuri semua foto: saring kelas / bagian (latih, validasi, uji) / hanya yang salah diprediksi, halaman 12–48 foto, **Detail** satu foto (probabilitas + Grad-CAM kedua model) |
| 🔮 Prediksi banyak foto | **unggah banyak foto** atau ambil sampel acak dari dataset; tabel dengan pratinjau, status "model berbeda / keyakinan rendah", unduh CSV, kartu per foto dengan Grad-CAM |
| 🔥 Grad-CAM | satu foto (unggah atau dari dataset) atau galeri banyak foto per kelas, bisa memilih kelas yang dijelaskan |
| 📈 Evaluasi | metrik, per kelas, matriks konfusi, kurva latih, efek class weight, ukuran dan kecepatan, cara membaca |

## Hasil evaluasi

Evaluasi pada data uji terstratifikasi berisi **1.168 foto** (seed 42). Data dibersihkan dari duplikat persis sebelum dibagi. Nilai berikut berasal dari `models/metrics.json`:

| Model | Akurasi | Macro-F1 | Balanced accuracy | Waktu CPU/foto | Ukuran bobot |
|---|---:|---:|---:|---:|---:|
| MobileNetV2 | 96,92% | 97,06% | 96,85% | 33,1 ms | 8,92 MB |
| EfficientNetB0 | 96,92% | 97,06% | 97,07% | 47,5 ms | 16,05 MB |

Kedua model memberi akurasi dan Macro-F1 yang hampir sama. EfficientNetB0 memperoleh balanced accuracy sedikit lebih tinggi pada split ini, sedangkan MobileNetV2 lebih kecil dan lebih cepat pada pengukuran CPU tersebut. Perbedaan dari satu split tidak cukup untuk menyimpulkan satu model selalu lebih baik.

| Kelas pada data uji | Jumlah foto |
|---|---:|
| Coccidiosis | 352 |
| Sehat | 360 |
| Newcastle (NCD) | 84 |
| Salmonella | 372 |

Hasil ini menggambarkan dataset dan split yang digunakan, bukan jaminan akurasi pada foto atau kondisi peternakan lain. Dashboard adalah alat belajar/penelitian, bukan alat diagnosis dokter hewan.

## Deploy ke Streamlit Community Cloud

Repository ini sudah menyertakan bobot model `models/mobilenetv2.pth` dan `models/efficientnetb0.pth` melalui Git LFS. Untuk membuat aplikasi:

1. Hubungkan repository GitHub ini ke Streamlit Community Cloud.
2. Pilih branch `main`.
3. Isi **Main file path** dengan `dashboard_ayam/app.py`, lalu deploy.

Dataset tidak disertakan di repository. Prediksi tetap dapat dilakukan dengan mengunggah foto; fitur galeri dataset memerlukan dataset yang disediakan terpisah.

## Yang dilakukan notebook Colab

- Membaca dataset (struktur folder apa pun yang berbentuk `.../NAMA_KELAS/foto.jpg`), membuang **duplikat persis** (MD5), melaporkan jumlah per kelas dan rasio ketidakseimbangan.
- Membagi 70/15/15 terstratifikasi (seed 42), melatih MobileNetV2 dan EfficientNetB0 (bobot ImageNet, PyTorch) dengan **class weight**, berhenti lebih awal berdasarkan **macro-F1 validasi**.
- Opsional: melatih lagi **tanpa** class weight sebagai pembanding.
- Menghitung akurasi, macro-F1, akurasi seimbang, recall per kelas, matriks konfusi, ukuran model, kecepatan CPU, lalu Grad-CAM.

## Pemecahan masalah

| Gejala | Penyebab / solusi |
|---|---|
| "Hasil latih belum tersedia" | Pastikan `models/mobilenetv2.pth` dan `models/efficientnetb0.pth` tersedia. Untuk lokal, ekstrak `hasil_ayam.zip` ke folder proyek. |
| "Foto dataset tidak ditemukan" | Foto belum di `data/`. Isi kolom *Folder dataset* di sidebar, klik *Pindai ulang folder*. |
| Banner merah "hanya hasil uji alur (FAST_TEST)" | Colab dijalankan dengan `FAST_TEST = True`. Ubah ke `False`, latih ulang. |
| `ModuleNotFoundError: ayam` | Jalankan dari folder proyek (`dashboard_ayam`), bukan dari folder lain. |
| `ModuleNotFoundError` untuk pustaka lain | Pustaka belum terpasang di `.venv`; ulangi `pip install -r requirements.txt` dengan `.venv\Scripts\python.exe -m pip ...`. |
| Colab mencetak lebih dari 4 kelas | Ada folder yang bukan kelas (mis. `labels`). Isi `EXCLUDE_CLASSES = ["nama_folder"]` di sel konfigurasi, jalankan ulang dari atas. |
| Kernel notebook "dead" | *Select Kernel* → pilih `.venv`; tutup kernel lama sebelum `pip install`. |
| Banyak foto "belum diprediksi" di galeri | Hanya foto uji yang punya prediksi tersimpan. Centang *Prediksi langsung* untuk yang lain (foto latih/validasi bersifat optimis). |

## Catatan jujur

- Pembagian acak dapat menaruh foto yang sangat mirip (kotoran yang sama) di latih dan uji, sehingga angka bisa optimis. Hanya duplikat persis yang dibuang. Tulis sebagai keterbatasan.
- Satu seed dan satu pembagian data: selisih kecil antar model bukan bukti satu model lebih baik.
- Ini alat belajar/penelitian, bukan alat diagnosis dokter hewan.
