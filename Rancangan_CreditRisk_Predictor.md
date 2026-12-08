# Rancangan Aplikasi Web CreditRisk Predictor

## 1. Identitas Proyek

-   **Nama aplikasi:** CreditRisk Predictor
-   **Judul proyek:** Aplikasi Web Prediksi Risiko Kredit Menggunakan
    Algoritma Logistic Regression
-   **Dataset:** German Credit Risk - With Target
-   **Sumber dataset:** [Kaggle -- German Credit Risk - With
    Target](https://www.kaggle.com/datasets/kabure/german-credit-data-with-risk)
-   **Framework web:** Flask
-   **Bahasa pemrograman:** Python
-   **Algoritma utama:** Logistic Regression
-   **Jenis masalah:** Binary Classification

## 2. Latar Belakang

Penilaian risiko kredit membantu lembaga keuangan memperkirakan apakah
calon peminjam termasuk kategori risiko kredit baik (*Good*) atau buruk
(*Bad*). Proyek ini membangun prototipe aplikasi web yang menggunakan
Logistic Regression untuk mempelajari pola dari data historis dan
menghasilkan prediksi kategori risiko beserta probabilitasnya.

Aplikasi ini merupakan proyek pembelajaran dan bukan sistem persetujuan
kredit yang dapat digunakan sebagai satu-satunya dasar keputusan nyata.

## 3. Tujuan

1.  Menerapkan Logistic Regression pada masalah klasifikasi biner.
2.  Melakukan eksplorasi dan preprocessing data numerik serta
    kategorikal.
3.  Mengevaluasi model dengan Accuracy, Precision, Recall, F1-Score,
    Confusion Matrix, dan ROC-AUC.
4.  Menyimpan pipeline model agar dapat digunakan kembali oleh aplikasi
    Flask.
5.  Menyediakan antarmuka sederhana untuk memasukkan data pemohon dan
    melihat hasil prediksi.

## 4. Informasi Dataset

Dataset Kaggle **German Credit Risk - With Target** memiliki satu file
CSV bernama `german_credit_data.csv`, berukuran sekitar 53,39 KB dan
berisi 1.000 baris serta 11 kolom menurut halaman dataset Kaggle. Kolom
yang dijelaskan pada dokumentasi dataset adalah:

  -----------------------------------------------------------------------
  Kolom                   Tipe umum               Keterangan
  ----------------------- ----------------------- -----------------------
  `Age`                   Numerik                 Usia pemohon

  `Sex`                   Kategorikal             Jenis kelamin

  `Job`                   Numerik/kode kategori   Kategori pekerjaan
                                                  berkode

  `Housing`               Kategorikal             Status tempat tinggal

  `Saving accounts`       Kategorikal             Kategori rekening
                                                  tabungan

  `Checking account`      Kategorikal             Kategori rekening giro

  `Credit amount`         Numerik                 Jumlah kredit

  `Duration`              Numerik                 Durasi kredit dalam
                                                  bulan

  `Purpose`               Kategorikal             Tujuan pinjaman

  `Risk`                  Target kategorikal      `good` atau `bad`

  `Unnamed: 0` (jika ada) Indeks                  Kolom indeks yang perlu
                                                  diperiksa dan dapat
                                                  dibuang jika hanya
                                                  nomor baris
  -----------------------------------------------------------------------

> Catatan: dokumentasi Kaggle menyebutkan file memiliki 11 kolom,
> sedangkan daftar atribut utamanya berjumlah 10. Periksa `df.columns`
> setelah mengunduh CSV. Jika kolom ke-11 merupakan indeks tanpa makna
> prediktif (misalnya `Unnamed: 0`), hapus kolom tersebut. Jangan
> menganggap kolom indeks sebagai fitur model.

**Target prediksi:** `Risk`.

Untuk evaluasi, tetapkan kelas positif secara konsisten: - `bad` = 1
(risiko kredit buruk) - `good` = 0 (risiko kredit baik)

Mapping ini harus digunakan secara konsisten pada training, evaluasi,
dan tampilan hasil.

## 5. Pengguna dan Alur Aplikasi

### Pengguna

Pengguna prototipe adalah mahasiswa, dosen, atau analis yang ingin
mencoba prediksi risiko kredit dari data pemohon.

### Alur utama

1.  Pengguna membuka halaman Dashboard.
2.  Aplikasi menampilkan ringkasan dataset dan metrik model yang sudah
    dihitung.
3.  Pengguna membuka halaman Prediksi Kredit.
4.  Pengguna mengisi fitur pemohon.
5.  Flask memvalidasi input dan mengirimkannya ke pipeline preprocessing
    dan model.
6.  Model menghasilkan kelas prediksi serta probabilitas kelas `bad`.
7.  Halaman hasil menampilkan kategori risiko, probabilitas, dan catatan
    bahwa hasil merupakan estimasi model.
8.  Pengguna dapat membuka halaman Evaluasi Model untuk melihat hasil
    pengujian.

## 6. Rancangan Halaman Web

### 6.1 Dashboard

Komponen: - Nama aplikasi dan navigasi. - Kartu jumlah data (1.000
baris, setelah diverifikasi dari CSV). - Kartu jumlah fitur prediktor. -
Ringkasan distribusi `good` dan `bad` dari dataset aktual. - Ringkasan
metrik model dari hasil pengujian aktual. - Grafik distribusi target dan
ringkasan fitur.

Jangan mengisi angka metrik atau distribusi kelas secara perkiraan.
Ambil nilainya dari hasil eksekusi program.

### 6.2 Prediksi Kredit

Form input mengikuti fitur dataset: - Age - Sex - Job - Housing - Saving
accounts - Checking account - Credit amount - Duration - Purpose

Gunakan pilihan dropdown untuk fitur kategorikal dengan opsi yang
berasal dari nilai unik dataset training. Untuk `Saving accounts` dan
`Checking account`, sediakan opsi `unknown` hanya jika nilai tersebut
memang ditangani dalam preprocessing/model.

Validasi: - Age, Credit amount, dan Duration harus berupa angka dalam
rentang masuk akal. - Job harus sesuai kategori/kode yang ditemukan pada
dataset. - Semua pilihan kategorikal harus termasuk kategori yang
dikenal model. - Tampilkan pesan validasi jika input tidak lengkap atau
tidak valid.

### 6.3 Hasil Prediksi

Tampilkan: - Label prediksi: **Risiko Buruk (Bad)** atau **Risiko Baik
(Good)**. - Probabilitas kelas `bad` dalam persen. - Keterangan bahwa
probabilitas merupakan keluaran model, bukan kepastian. - Ringkasan
input yang digunakan.

Contoh redaksi: "Model memperkirakan probabilitas kategori risiko buruk
sebesar XX%. Hasil ini merupakan estimasi untuk keperluan pembelajaran
dan perlu ditinjau bersama informasi lain."

### 6.4 Evaluasi Model

Tampilkan hasil dari test set: - Accuracy - Precision untuk kelas
`bad` - Recall untuk kelas `bad` - F1-Score untuk kelas `bad` -
ROC-AUC - Confusion Matrix - Kurva ROC

Gunakan `classification_report`, `confusion_matrix`, `roc_curve`, dan
`roc_auc_score` dari scikit-learn. Metrik wajib dihitung dari data test
yang tidak digunakan untuk melatih model.

### 6.5 Dataset

Tampilkan: - Preview beberapa baris dataset. - Jumlah baris dan kolom. -
Daftar kolom dan tipe data. - Jumlah missing value per kolom. -
Distribusi target `Risk`.

## 7. Rancangan Machine Learning

### 7.1 Exploratory Data Analysis (EDA)

-   Baca CSV menggunakan Pandas.
-   Periksa ukuran data, nama kolom, tipe data, duplikasi, dan missing
    value.
-   Lihat distribusi target `Risk`.
-   Visualisasikan distribusi fitur numerik.
-   Bandingkan fitur penting terhadap target.

### 7.2 Preprocessing

1.  Buang kolom indeks yang tidak relevan jika ditemukan.
2.  Pisahkan fitur `X` dan target `y`.
3.  Periksa nilai kosong, termasuk kategori yang mungkin tersimpan
    sebagai string `NaN`.
4.  Numerik: imputasi median dan StandardScaler.
5.  Kategorikal: imputasi modus atau kategori eksplisit yang konsisten,
    lalu OneHotEncoder dengan penanganan kategori yang belum pernah
    terlihat.
6.  Gunakan `ColumnTransformer` dan `Pipeline` agar preprocessing yang
    sama diterapkan saat training dan prediksi.
7.  Lakukan train-test split secara stratified, misalnya 80:20, dengan
    `random_state` tetap agar hasil dapat direproduksi.

### 7.3 Pelatihan Model

-   Gunakan `LogisticRegression` dari scikit-learn.
-   Latih model melalui pipeline preprocessing.
-   Jika model belum konvergen, periksa scaling dan tingkatkan
    `max_iter`.
-   Jangan melakukan preprocessing dengan mempelajari statistik seluruh
    dataset sebelum train-test split. Fit preprocessing hanya pada data
    training.

### 7.4 Evaluasi

Hitung dan simpan: - Accuracy - Precision - Recall - F1-Score -
ROC-AUC - Confusion Matrix - Classification Report

Fokus analisis kelas positif `bad`. Recall kelas `bad` menunjukkan
proporsi pemohon berisiko buruk yang berhasil terdeteksi. Precision
kelas `bad` menunjukkan proporsi prediksi `bad` yang benar. Jelaskan
trade-off keduanya dan jangan hanya mengandalkan accuracy.

### 7.5 Penyimpanan Model

Simpan seluruh pipeline (preprocessing dan Logistic Regression)
menggunakan Joblib, misalnya: - `models/credit_risk_pipeline.joblib` -
`models/metrics.json`

Menyimpan satu pipeline lengkap membantu memastikan urutan preprocessing
saat prediksi sama dengan saat training.

## 8. Teknologi

  Teknologi              Kegunaan
  ---------------------- ----------------------------------------------
  Python                 Bahasa pemrograman
  Flask                  Backend web
  Pandas                 Membaca dan mengolah data
  NumPy                  Operasi numerik
  Scikit-learn           Preprocessing, Logistic Regression, evaluasi
  Matplotlib / Seaborn   Visualisasi
  Joblib                 Menyimpan pipeline model
  HTML                   Struktur halaman
  CSS / Bootstrap        Tampilan responsif

## 9. Struktur Folder Proyek

``` text
credit-risk-predictor/
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
│
├── data/
│   └── german_credit_data.csv
│
├── models/
│   ├── credit_risk_pipeline.joblib
│   └── metrics.json
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── model_training.py
│   └── evaluation.py
│
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── predict.html
│   ├── result.html
│   ├── evaluation.html
│   └── dataset.html
│
└── static/
    ├── css/
    │   └── style.css
    └── images/
```

## 10. Rancangan Endpoint Flask

  Endpoint        Method   Fungsi
  --------------- -------- ----------------------------------------
  `/`             GET      Dashboard
  `/predict`      GET      Form prediksi
  `/predict`      POST     Memproses input dan prediksi
  `/evaluation`   GET      Menampilkan metrik dan grafik evaluasi
  `/dataset`      GET      Preview dataset dan informasi data

## 11. Kebutuhan Fungsional

1.  Sistem dapat membaca dataset CSV.
2.  Sistem dapat melakukan preprocessing fitur numerik dan kategorikal.
3.  Sistem dapat melatih Logistic Regression.
4.  Sistem dapat menghitung metrik evaluasi.
5.  Sistem dapat menyimpan dan memuat pipeline model.
6.  Pengguna dapat mengisi form prediksi.
7.  Sistem menampilkan kelas prediksi dan probabilitas risiko buruk.
8.  Sistem menampilkan evaluasi dan informasi dataset.

## 12. Kebutuhan Nonfungsional

-   Tampilan sederhana, ringan, dan responsif.
-   Navigasi mudah dipahami.
-   Input divalidasi sebelum diproses.
-   Kode dipisahkan berdasarkan fungsi.
-   Model dimuat dari file Joblib, bukan dilatih ulang setiap kali
    halaman dibuka.
-   Tidak menampilkan metrik buatan atau hasil yang belum dihitung.
-   Menyertakan keterangan bahwa aplikasi adalah prototipe edukasi.

## 13. Tahapan Pengerjaan

1.  Unduh dataset CSV dari Kaggle dan simpan di folder `data/`.
2.  Periksa struktur dan kualitas dataset.
3.  Lakukan EDA dan preprocessing.
4.  Latih Logistic Regression menggunakan pipeline.
5.  Evaluasi model dengan data test.
6.  Simpan pipeline dan metrik menggunakan Joblib/JSON.
7.  Bangun halaman Flask dan form prediksi.
8.  Integrasikan pipeline ke endpoint prediksi.
9.  Uji input valid, input tidak valid, dan hasil prediksi.
10. Deploy aplikasi setelah pengujian lokal berhasil.

## 14. Pengujian

-   CSV dapat dibaca dan kolom target ditemukan.
-   Missing value ditangani dengan benar.
-   Train-test split mempertahankan proporsi kelas.
-   Pipeline dapat dilatih dan disimpan.
-   Pipeline dapat dimuat kembali tanpa error.
-   Form menolak input yang tidak valid.
-   Prediksi menampilkan label dan probabilitas kelas `bad`.
-   Metrik evaluasi berasal dari test set.
-   Seluruh halaman dapat dibuka melalui browser.

## 15. Catatan Batasan dan Etika

Dataset ini relatif kecil (1.000 baris), sehingga hasil model dapat
berubah akibat pembagian data dan pemilihan fitur. Model tidak boleh
dianggap sebagai penilai kelayakan kredit yang siap digunakan di dunia
nyata. Data historis dapat mengandung bias, dan fitur seperti jenis
kelamin perlu dipertimbangkan secara kritis dari sisi keadilan. Untuk
proyek pembelajaran, jelaskan keterbatasan ini dalam laporan dan jangan
gunakan hasil prediksi untuk keputusan kredit nyata.

## 16. Sumber

1.  Kaggle -- [German Credit Risk - With
    Target](https://www.kaggle.com/datasets/kabure/german-credit-data-with-risk)
2.  Scikit-learn --
    [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
3.  Scikit-learn --
    [ColumnTransformer](https://scikit-learn.org/stable/modules/generated/sklearn.compose.ColumnTransformer.html)
4.  Scikit-learn --
    [Pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html)
5.  Scikit-learn -- [Model
    Evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html)

------------------------------------------------------------------------

**Akhir dokumen rancangan CreditRisk Predictor.**
