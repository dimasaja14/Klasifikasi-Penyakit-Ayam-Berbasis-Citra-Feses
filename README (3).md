# Klasifikasi Penyakit Ayam Berbasis Citra Feses

Perbandingan **MobileNetV2** dan **EfficientNetB0** untuk klasifikasi penyakit ayam berbasis citra feses pada data tidak seimbang, dengan visualisasi **Grad-CAM**.

## Kelas

| Label | Kelas |
|---|---|
| `cocci` | Coccidiosis |
| `healthy` | Sehat |
| `ncd` | Newcastle Disease |
| `salmo` | Salmonella |

## Dataset

[Chicken Disease Image Classification](https://www.kaggle.com/datasets/allandclive/chicken-disease-1) di Kaggle: sekitar 8.067 gambar 224x224, ±294 MB. Kelas Newcastle adalah minoritas (sekitar 7%).

Sumber asli (Machuve dkk.):
- [Data lapangan, label dari ahli](https://zenodo.org/record/4628934)
- [Data laboratorium, label dari PCR](https://zenodo.org/record/5801834)

## Metode

1. Membaca label dari nama file, membuang duplikat identik (MD5) dan duplikat dengan label bentrok
2. Split stratified 70% train, 15% validasi, 15% test (seed 42)
3. Augmentasi hanya pada data train: flip, rotasi, zoom
4. Transfer learning dua tahap:
   - Backbone beku, latih classifier (maks. 8 epoch, learning rate 1e-3)
   - Fine-tune 30 layer terakhir, BatchNorm tetap beku (maks. 12 epoch, learning rate 1e-5)
5. Early stopping berdasarkan validation loss (patience 4)
6. Model terbaik dipilih dari macro F1 data validasi
7. Grad-CAM pada model terbaik

## Eksperimen

| Kode | Model | Penanganan ketidakseimbangan |
|---|---|---|
| E1 | MobileNetV2 | Tidak ada (baseline) |
| E2 | MobileNetV2 | Class weighting |
| E3 | EfficientNetB0 | Tidak ada (baseline) |
| E4 | EfficientNetB0 | Class weighting |

## Cara Menjalankan (Kaggle)

1. **Create > New Notebook > File > Import Notebook**, upload `Klasifikasi_Penyakit_Ayam.ipynb`
2. **Add Input**, cari `allandclive/chicken-disease-1`
3. Di Settings, pilih **Accelerator: GPU T4** dan aktifkan **Internet** (untuk bobot ImageNet)
4. Klik **Run All**

Library yang dipakai: TensorFlow/Keras 3, scikit-learn, NumPy, pandas, Matplotlib, seaborn, Pillow.

## Output

| File | Isi |
|---|---|
| `hasil_eksperimen.csv` | Val macro F1, serta akurasi, balanced accuracy, macro F1, dan recall Newcastle pada data test |
| `confusion_matrix.png` | Confusion matrix E1-E4 |
| `gradcam_benar.png` | Grad-CAM pada prediksi benar |
| `gradcam_salah.png` | Grad-CAM pada prediksi salah |
| `E1_*.keras` s.d. `E4_*.keras` | Model hasil training |

## Hasil

> Isi setelah notebook dijalankan, angkanya ada di `hasil_eksperimen.csv`.

| Eksperimen | Akurasi | Balanced Accuracy | Macro F1 | Recall Newcastle |
|---|---:|---:|---:|---:|
| E1 MobileNetV2 baseline | - | - | - | - |
| E2 MobileNetV2 + class weighting | - | - | - | - |
| E3 EfficientNetB0 baseline | - | - | - | - |
| E4 EfficientNetB0 + class weighting | - | - | - | - |

## Keterbatasan

- Hanya satu kali split dan satu seed
- Hanya duplikat yang identik byte-nya yang dibuang; foto yang hampir sama masih bisa masuk ke train dan test
- Data hanya berasal dari Tanzania
- Sebagian besar label berasal dari anotasi ahli, bukan tes laboratorium
- Model ini alat skrining awal dan **bukan pengganti diagnosis dokter hewan**

## Referensi

Machuve, D., dkk. (2022). Poultry diseases diagnostics models using deep learning. *Frontiers in Artificial Intelligence*. https://doi.org/10.3389/frai.2022.733345
