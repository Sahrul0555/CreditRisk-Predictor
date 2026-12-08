# CreditRisk Predictor

Aplikasi pembelajaran untuk memprediksi kategori risiko `good` atau `bad` dari dataset German Credit Risk menggunakan Logistic Regression. Aplikasi ini bukan sistem persetujuan kredit dan tidak boleh menjadi satu-satunya dasar keputusan nyata.

## Struktur

- `data/german_credit_data.csv`: dataset sumber yang disediakan.
- `train_model.py`: melatih pipeline preprocessing dan model, mengukur hasil pada test set stratified, lalu menyimpan artefak.
- `app.py`: aplikasi Flask dengan dashboard, form prediksi, evaluasi, dan informasi dataset.
- `models/credit_risk_pipeline.joblib`: pipeline lengkap yang telah dilatih.
- `models/metrics.json`: metrik test set dan opsi form yang bersumber dari data.

## Menjalankan aplikasi

Python 3.10+ direkomendasikan.

```powershell
python -m pip install -r requirements.txt
python train_model.py
python app.py
```

Buka `http://127.0.0.1:5000`. Jalankan ulang `python train_model.py` setelah mengganti CSV. Kolom indeks tak bernama (misalnya `Unnamed: 0`) akan dihapus sebelum training dan tidak dipakai sebagai prediktor.

## Metodologi

Target `good` dipetakan ke 0 dan `bad` ke 1. Data dibagi 80:20 dengan stratifikasi dan random state 42. Imputasi, scaling numerik, one-hot encoding kategorikal, dan Logistic Regression berada dalam satu pipeline; semua preprocessing dipelajari hanya dari data training. Evaluasi pada test set mencakup accuracy, precision/recall/F1 untuk kelas `bad`, ROC-AUC, confusion matrix, classification report, dan kurva ROC.

Nilai kosong di rekening tabungan/giro ditangani sebagai kategori `unknown`, dan kategori baru diabaikan aman oleh encoder. Kolom pekerjaan diperlakukan sebagai kategori berkode, bukan ukuran kontinu.

## Batasan dan etika

Dataset ini hanya memiliki sekitar 1.000 baris dan mungkin merefleksikan bias historis. Jenis kelamin adalah fitur sensitif dan perlu dipertimbangkan secara kritis. Probabilitas merupakan keluaran model, bukan kepastian atau rekomendasi.
