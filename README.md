# AI Dependence Predictor

**Prediksi Tingkat Ketergantungan Mahasiswa terhadap AI**

Aplikasi web bertema **Dark Aesthetic** (latar gelap elegan dengan aksen ungu dan biru neon lembut) berbasis **Streamlit** untuk membantu mahasiswa memprediksi tingkat ketergantungan terhadap *Artificial Intelligence* (**Rendah**, **Sedang**, atau **Tinggi**) menggunakan dua algoritma *Supervised Learning* terlatih tanpa training ulang:

1. **Random Forest *(Default)*** — `model.joblib`.
2. **Naive Bayes (`GaussianNB`)** — `naive_bayes_model.joblib`, mengacu pada referensi jurnal **Febrianti et al. (2026)**.

---

## Alur Aplikasi

1. **Beranda (Tampilan Awal):** Bersih dan minimalis tanpa navigasi atas, menampilkan judul, subjudul, penjelasan singkat fungsi website, panduan singkat cara menggunakan, dan tombol **Mulai Prediksi**.
2. **Prediksi:** Tema gelap konsisten dengan tombol **Kembali ke Beranda**, panduan skala **1–5**, pilihan algoritma (**Random Forest** sebagai *default* atau **Naive Bayes**), formulir **24 pertanyaan** berbahasa sederhana (5 Profil Mahasiswa + 19 pernyataan pengalaman belajar), tombol **Prediksi**, serta hasil kategori, probabilitas, grafik gelap yang selaras, rekomendasi edukatif, dan disclaimer non-diagnosis.

---

## Ringkasan Model & Hasil Evaluasi Aktual (Arsip Penelitian)

Seluruh hasil evaluasi dan perbandingan lengkap disimpan terpisah pada repositori penelitian (`AI-DEPENDENCY-RANDOM-FOREST/outputs/`) untuk kebutuhan laporan dan presentasi akademik:

- **Sumber Dataset:** Survei **Viet et al. (2026)** (*Data in Brief*, Vol. 67, 112952; $n = 1.579$ responden valid; pembagian identik 80% training $n = 1.263$ dan 20% testing $n = 316$, `random_state=42`, `stratify=y`).
- **Fitur Prediktor (24 fitur):** `ASE1–ASE6`, `AST1–AST4`, `CT1–CT4`, `PE1–PE5`, `gender`, `year`, `university_type`, `major`, `ai_usage_duration` *(tanpa `AID1–AID5`)*.

| Algoritma | Accuracy ($n=316$) | Macro F1 ($n=316$) | Accuracy Non-Overlap ($n=270$) | Macro F1 Non-Overlap ($n=270$) |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest (Tuned — Default)** | **0,6772** | **0,6150** | **0,6259** | **0,5805** |
| **Naive Bayes (GaussianNB)** | 0,6424 | 0,5536 | 0,5852 | 0,5175 |
| *DummyClassifier (`most_frequent`)* | 0,5759 | 0,2436 | 0,5556 | 0,2381 |

> **Penentuan Algoritma Default:** **Random Forest** dipertahankan sebagai algoritma *default* karena memperoleh **Macro F1-Score** terbaik pada pengujian penuh maupun non-overlap.

> **Disclaimer:** Hasil prediksi merupakan perkiraan model *machine learning* berbasis data survei dan **bukan diagnosis psikologis atau penilaian klinis resmi**.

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
├── model.joblib               # Pipeline final Random Forest (default)
├── naive_bayes_model.joblib   # Pipeline Naive Bayes / GaussianNB (pembanding)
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
