# 🤖 AI Dependence Predictor

**Prediksi Tingkat Ketergantungan Mahasiswa terhadap AI**

Aplikasi web sederhana, modern, dan interaktif berbasis **Streamlit** untuk memprediksi tingkat ketergantungan mahasiswa terhadap *Artificial Intelligence* (**Rendah**, **Sedang**, atau **Tinggi**) menggunakan model **Random Forest** yang telah dilatih sebelumnya (`model.joblib`).

---

## Alur Aplikasi (2 Halaman Utama)

1. **Beranda:** Menampilkan pengenalan aplikasi, informasi singkat algoritma Random Forest beserta hasil evaluasi testing, dan tombol **Mulai Prediksi**.
2. **Prediksi:** Menampilkan formulir **5 Informasi Mahasiswa** dan **19 Indikator Penilaian Akademik** (terkelompok dalam 4 bagian yang dapat dibuka/ditutup pada skala Likert 1–5), tombol **Prediksi Sekarang** dan **Kembali ke Beranda**, serta tampilan hasil kategori (**🟢 Rendah / 🟡 Sedang / 🔴 Tinggi**), rincian & grafik batang probabilitas, rekomendasi edukatif, dan disclaimer non-diagnosis psikologis.

---

## Ringkasan Model & Evaluasi

- **Metode:** *Supervised Learning* — *Multiclass Classification* (3 kelas).
- **Algoritma:** *Tuned Random Forest Classifier* (`200` pohon, `max_depth=12`, `min_samples_leaf=5`, `min_samples_split=10`, `max_features=0.5`, `class_weight="balanced_subsample"`, `random_state=42`) beserta `ColumnTransformer` tersimpan utuh di `model.joblib`.
- **Sumber Dataset:** Survei **Viet et al. (2026)** (*Data in Brief*, Vol. 67, 112952; $n = 1.579$ responden mahasiswa valid; 80% training $n = 1.263$, 20% testing $n = 316$).
- **Fitur Prediktor (24 fitur):** `ASE1–ASE6`, `AST1–AST4`, `CT1–CT4`, `PE1–PE5`, serta `gender`, `year`, `university_type`, `major`, dan `ai_usage_duration` *(tanpa `AID1–AID5` untuk mencegah data leakage)*.
- **Hasil Evaluasi Testing ($n = 316$):** Akurasi **67,72%** | Macro F1-Score **0,6150** | Weighted F1-Score **0,6803**.
- **Uji Sensitivitas Non-Overlap ($n = 270$):** Akurasi **62,59%** | Macro F1-Score **0,5805**.
- **Pembanding `DummyClassifier(most_frequent)` ($n = 316$):** Akurasi **57,59%** | Macro F1-Score **0,2436**.

> **Keterbatasan & Disclaimer:** Hasil prediksi merupakan estimasi model *machine learning* berbasis data survei dan **bukan diagnosis psikologis atau penilaian klinis resmi**. Kategori Rendah, Sedang, dan Tinggi merupakan keputusan metodologis proyek berbasis interval skala Likert 1–5.

---

## Struktur Proyek

```text
AI-DEPENDENCE-PREDICTOR/
├── app.py                  # Aplikasi utama Streamlit (Beranda & Prediksi)
├── model.joblib            # Pipeline final Random Forest + preprocessing tersimpan
├── requirements.txt        # Dependensi Python kompatibel model & Streamlit Cloud
├── README.md               # Dokumentasi ringkas aplikasi
└── .gitignore              # Pengabaian cache, virtual environment & file rahasia
```

*(Seluruh arsip penelitian — dataset mentah, data olahan, skrip preprocessing/EDA/training/evaluasi, hasil grafik, jurnal referensi, dan `dokumentasi_proyek.md` — disimpan terpisah secara utuh di folder `AI-DEPENDENCY-RANDOM-FOREST/`.)*

---

## Cara Menjalankan Aplikasi

Dari terminal (Windows PowerShell) di dalam folder `AI-DEPENDENCE-PREDICTOR/`:

```powershell
# 1. Buat & aktifkan virtual environment (jika belum ada)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Instal dependensi
pip install -r requirements.txt

# 3. Jalankan aplikasi Streamlit
streamlit run app.py
```

Aplikasi akan terbuka pada `http://localhost:8501` dengan halaman **Beranda** sebagai tampilan awal.

### Deployment ke Streamlit Community Cloud
1. Buat repositori baru di GitHub dan unggah **hanya isi folder `AI-DEPENDENCE-PREDICTOR/`** (5 file: `app.py`, `model.joblib`, `requirements.txt`, `README.md`, `.gitignore`).
2. Buka [share.streamlit.io](https://share.streamlit.io) dan hubungkan akun GitHub Anda.
3. Pilih repositori, branch (`main`), dan atur **Main file path** ke `app.py`.
4. Klik **Advanced settings** dan pilih **Python version: 3.13** agar selaras dengan `scikit-learn==1.10.0` dan `model.joblib`.
5. Klik **Deploy!** dan tunggu hingga instalasi selesai.
