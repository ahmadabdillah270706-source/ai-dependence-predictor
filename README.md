# AI Dependence Predictor

**Prediksi Tingkat Ketergantungan Mahasiswa terhadap AI**

Aplikasi web bertema **Dark Aesthetic** (latar gelap elegan dengan aksen ungu dan biru neon lembut) berbasis **Streamlit** untuk membantu mahasiswa memprediksi tingkat ketergantungan terhadap *Artificial Intelligence* (**Rendah**, **Sedang**, atau **Tinggi**) menggunakan dua algoritma *Supervised Learning* terlatih tanpa training ulang:

1. **Random Forest *(Default)*** — `model.joblib` (model utama).
2. **Naive Bayes (`CategoricalNB` + Kalibrasi Sigmoid)** — `naive_bayes_model.joblib`, mengacu pada referensi jurnal **Febrianti et al. (2026)** dan ditingkatkan dari `GaussianNB` melalui kalibrasi probabilitas agar sesuai dengan 24 fitur diskrit serta bebas saturasi probabilitas ekstrem.

---

## Alur Aplikasi

1. **Beranda (Tampilan Awal):** Bersih dan minimalis tanpa navigasi atas, menampilkan judul, subjudul, penjelasan singkat fungsi website, panduan singkat cara menggunakan, dan tombol **Mulai Prediksi**.
2. **Prediksi:** Tema gelap konsisten dengan tombol **Kembali ke Beranda**, panduan skala **1–5**, pilihan algoritma (**Random Forest** sebagai *default* sistem atau **Naive Bayes** varian *Categorical Naive Bayes*), formulir **24 pertanyaan** berbahasa sederhana (5 Profil Mahasiswa + 19 pernyataan pengalaman belajar), tombol **Prediksi**, serta hasil kategori, probabilitas, grafik gelap yang selaras, dan rekomendasi edukatif.

---

## Ringkasan Model & Hasil Evaluasi Aktual (Arsip Penelitian)

Seluruh hasil evaluasi dan perbandingan lengkap disimpan terpisah pada repositori penelitian (`AI-DEPENDENCY-RANDOM-FOREST/outputs/`) untuk kebutuhan laporan dan presentasi akademik:

- **Sumber Dataset:** Survei **Viet et al. (2026)** (*Data in Brief*, Vol. 67, 112952; $n = 1.579$ responden valid; pembagian identik 80% training $n = 1.263$ dan 20% testing $n = 316$, `random_state=42`, `stratify=y`).
- **Fitur Prediktor (24 fitur):** `ASE1–ASE6`, `AST1–AST4`, `CT1–CT4`, `PE1–PE5`, `gender`, `year`, `university_type`, `major`, `ai_usage_duration` *(tanpa `AID1–AID5`)*.
- **Konfigurasi Naive Bayes Terintegrasi:** `CategoricalNB(alpha=0.5, fit_prior=True)` dengan `OrdinalEncoder` kategori eksplisit pada 24 fitur diskrit + `CalibratedClassifierCV(method="sigmoid", cv=5)` yang dipilih murni melalui Stratified 5-Fold CV pada data training (`Log Loss CV = 0,6752` vs `2,0222` tanpa kalibrasi dan `0,6953` Isotonic).

### Evaluasi Seluruh Data Testing ($n = 316$)

| Algoritma | Accuracy | Macro F1 | Weighted F1 | Log Loss ↓ | Multiclass Brier ↓ | $\% \ge 98\%$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Tuned — Default)** | 0,6772 | **0,6150** | **0,6803** | **0,7146** | **0,4159** | 8,23% |
| **CategoricalNB + Sigmoid** *(aktif)* | **0,6835** | 0,5537 | 0,6659 | 0,7171 | 0,4239 | **0,00%** |
| *GaussianNB (arsip lama)* | 0,6424 | 0,5536 | 0,6456 | 2,5011 | 0,6515 | 72,15% |
| *DummyClassifier (`most_frequent`)* | 0,5759 | 0,2436 | 0,4210 | — | — | — |

### Evaluasi Sensitivitas Non-Overlap ($n = 270$)

| Algoritma | Accuracy | Macro F1 | Weighted F1 | Log Loss ↓ | Multiclass Brier ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Tuned — Default)** | 0,6259 | **0,5805** | **0,6290** | 0,8089 | **0,4786** |
| **CategoricalNB + Sigmoid** *(aktif)* | **0,6333** | 0,5207 | 0,6147 | **0,8026** | 0,4819 |
| *GaussianNB (arsip lama)* | 0,5852 | 0,5175 | 0,5877 | 2,8690 | 0,7551 |
| *DummyClassifier (`most_frequent`)* | 0,5556 | 0,2381 | 0,3968 | — | — |

> **Penentuan Algoritma Utama:** **Random Forest** dipertahankan sebagai model utama dan *default* karena memperoleh **Macro F1-Score** tertinggi secara konsisten pada pengujian penuh (`0,6150`) maupun non-overlap (`0,5805`) serta lebih seimbang mengenali kelas minoritas `Rendah` (`F1 = 0,4444`). **CategoricalNB + Kalibrasi Sigmoid** menggantikan `GaussianNB` sebagai model Naive Bayes karena memperbaiki kalibrasi probabilitas secara drastis (*Log Loss* turun `2,5011` → `0,7171`, saturasi $\ge 98\%$ turun `72,15%` → `0,00%`) dan meningkatkan *Accuracy* (`+4,11%`).

---

## Referensi

1. **Viet, N. H., et al. (2026).** *Survey on Academic Self-Efficacy, Academic Stress, Critical Thinking, Performance Expectations, and Students' AI Dependency.* Data in Brief, Vol. 67, 112952.
2. **Febrianti, R., Fitriana, S., Asrafah, & Amukune, S. (2026).** *Predicting Student Dependency on ChatGPT for Academic Tasks Using Naive Bayes Classification.* AIEDS, 1(2), 10–21.

---

## Struktur Proyek

```text
AI-DEPENDENCE-PREDICTOR/
├── .streamlit/
│   └── config.toml            # Tema Dark Aesthetic (hitam/dark navy, aksen ungu & teks putih)
├── app.py                     # Aplikasi utama Streamlit (Beranda -> Prediksi)
├── model.joblib               # Pipeline final Random Forest (utama/default)
├── naive_bayes_model.joblib   # Pipeline CategoricalNB + Kalibrasi Sigmoid (Naive Bayes)
├── requirements.txt           # Dependensi Python kompatibel model & Streamlit Cloud
├── README.md                  # Dokumentasi aplikasi
└── .gitignore                 # Pengabaian cache, virtual environment & file rahasia
```

---

## Cara Menjalankan Secara Lokal

Dari **Command Prompt (CMD)**:

```cmd
cd /d "d:\UNIVERSITAS_ISLAM_INDONESIA_(UII)\MATAKULIAH_INFORMATIKA\SEMESTER_3\FUNDAMEN SAIND DATA\2ORANGBAIK\AI-DEPENDENCE-PREDICTOR" && ..\AI-DEPENDENCY-RANDOM-FOREST\.venv\Scripts\streamlit.exe run app.py
```

Aplikasi akan terbuka pada `http://localhost:8501`.
