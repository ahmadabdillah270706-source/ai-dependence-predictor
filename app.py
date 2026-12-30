"""
AI Dependence Predictor
Prediksi Tingkat Ketergantungan Mahasiswa terhadap AI

Aplikasi Streamlit bertema Dark Aesthetic yang bersih, elegan, dan minimalis
dengan alur dua halaman (Beranda -> Prediksi) tanpa navigasi atas.
Menggunakan dua pipeline model tersimpan tanpa training ulang:
- Random Forest (default — `model.joblib`)
- Naive Bayes / Categorical Naive Bayes + Kalibrasi Sigmoid (`naive_bayes_model.joblib`)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

# Path relatif terhadap direktori aplikasi (portabel untuk lokal & Streamlit Cloud)
APP_DIR = Path(__file__).resolve().parent
RF_MODEL_PATH = APP_DIR / "model.joblib"
NB_MODEL_PATH = APP_DIR / "naive_bayes_model.joblib"

# Konfigurasi halaman terpusat, minimalis, dan responsif
st.set_page_config(
    page_title="AI Dependence Predictor",
    page_icon="✦",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# =============================================================================
# DEFINISI 24 FITUR PREDIKTOR (PERSIS SESUAI PIPELINE MODEL FINAL)
# =============================================================================
ASE_FEATURES: List[str] = ["ase1", "ase2", "ase3", "ase4", "ase5", "ase6"]
AST_FEATURES: List[str] = ["ast1", "ast2", "ast3", "ast4"]
CT_FEATURES: List[str] = ["ct1", "ct2", "ct3", "ct4"]
PE_FEATURES: List[str] = ["pe1", "pe2", "pe3", "pe4", "pe5"]
NUMERIC_FEATURES: List[str] = ASE_FEATURES + AST_FEATURES + CT_FEATURES + PE_FEATURES
CATEGORICAL_FEATURES: List[str] = [
    "gender",
    "year",
    "university_type",
    "major",
    "ai_usage_duration",
]
ALL_FEATURES: List[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_CLASSES: List[str] = ["Rendah", "Sedang", "Tinggi"]

# Kode kategori demografi & durasi penggunaan AI sesuai dataset Viet et al. (2026)
CATEGORY_LABELS: Dict[str, Dict[int, str]] = {
    "gender": {0: "Perempuan", 1: "Laki-laki"},
    "year": {
        1: "Tahun ke-1 (Semester 1–2)",
        2: "Tahun ke-2 (Semester 3–4)",
        3: "Tahun ke-3 (Semester 5–6)",
        4: "Tahun ke-4 (Semester 7–8)",
        5: "Tahun ke-5 atau lebih",
    },
    "university_type": {
        0: "Universitas Swasta",
        1: "Universitas Negeri",
    },
    "major": {
        1: "Pendidikan",
        2: "Teknik / Rekayasa",
        3: "Ekonomi & Bisnis",
        4: "Bahasa & Sastra",
        5: "Bidang Lainnya",
    },
    "ai_usage_duration": {
        1: "Kurang dari 1 tahun",
        2: "1 sampai kurang dari 2 tahun",
        3: "2 tahun atau lebih",
    },
}

# 19 pernyataan akademik dalam bahasa mahasiswa yang sederhana & sesuai makna asli Viet et al. (2026)
INDICATOR_DESCRIPTIONS: Dict[str, str] = {
    "ase1": "Saya yakin dapat memahami materi kuliah yang paling sulit di kelas.",
    "ase2": "Saya yakin mampu mengerjakan tugas dan ujian dengan hasil yang sangat baik.",
    "ase3": "Saya mampu menguasai keterampilan yang diajarkan pada mata kuliah yang saya ambil.",
    "ase4": "Saya percaya diri belajar mandiri dan memahami materi perkuliahan sendiri.",
    "ase5": "Saya mampu meraih nilai dan prestasi akademik yang baik dengan kemampuan sendiri.",
    "ase6": "Saya yakin dapat mencapai target belajar meskipun menghadapi berbagai tantangan.",
    "ast1": "Saya merasa khawatir tentang peluang mendapatkan pekerjaan yang baik setelah lulus.",
    "ast2": "Saya merasa kewalahan dengan banyaknya beban tugas perkuliahan.",
    "ast3": "Saya merasa cemas saat menghadapi tenggat waktu (deadline) dan tuntutan kuliah.",
    "ast4": "Saya khawatir tidak mampu memenuhi harapan atau standar akademik.",
    "ct1": "Saya memeriksa dan menganalisis informasi dengan teliti sebelum memercayainya.",
    "ct2": "Saya mempertimbangkan berbagai sudut pandang sebelum menarik kesimpulan.",
    "ct3": "Saya mampu menilai apakah suatu argumen atau sumber informasi benar dan relevan.",
    "ct4": "Saya terbiasa mencari cara dan solusi kreatif untuk menyelesaikan masalah yang rumit.",
    "pe1": "Menggunakan AI membantu meningkatkan hasil belajar saya.",
    "pe2": "AI membantu saya menyelesaikan tugas kuliah dengan lebih cepat.",
    "pe3": "AI membuat aktivitas belajar saya menjadi lebih produktif.",
    "pe4": "Menggunakan AI membuat pengerjaan tugas kuliah menjadi lebih mudah dan efisien.",
    "pe5": "AI membantu saya memperoleh nilai akademik yang lebih baik.",
}

LIKERT_OPTIONS: List[int] = [1, 2, 3, 4, 5]

RESULT_CONFIG: Dict[str, Dict[str, Any]] = {
    "Rendah": {
        "label": "Rendah",
        "title": "Tingkat Ketergantungan Rendah",
        "accent": "#34D399",
        "description": (
            "Penggunaan AI masih terkendali dan kamu tetap mengandalkan kemampuan berpikir "
            "serta kemandirian belajarmu sendiri."
        ),
        "recommendations": [
            "Pertahankan kebiasaan belajar mandiri dan selalu periksa ulang informasi yang diberikan AI.",
            "Gunakan AI sebagai alat bantu eksplorasi ide, bukan pengganti proses berpikir.",
            "Terus latih kemampuan berpikir kritis dan manajemen waktu belajar secara konsisten.",
        ],
    },
    "Sedang": {
        "label": "Sedang",
        "title": "Tingkat Ketergantungan Sedang",
        "accent": "#FBBF24",
        "description": (
            "Kamu cukup terbantu oleh AI dalam aktivitas kuliah, sehingga penting menjaga batas "
            "agar kemandirian belajarmu tetap terjaga."
        ),
        "recommendations": [
            "Biasakan menyusun kerangka pemikiran atau draf awal sendiri sebelum meminta bantuan AI.",
            "Selalu cek ulang ketepatan fakta, logika, dan sumber referensi dari jawaban AI.",
            "Tetapkan batas kapan AI dipakai memahami konsep dan kapan tugas dikerjakan mandiri.",
        ],
    },
    "Tinggi": {
        "label": "Tinggi",
        "title": "Tingkat Ketergantungan Tinggi",
        "accent": "#F87171",
        "description": (
            "Pola jawaban menunjukkan kecenderungan cukup tinggi dalam mengandalkan AI saat "
            "mengerjakan tugas atau menghadapi tekanan kuliah."
        ),
        "recommendations": [
            "Kurangi pemakaian AI secara bertahap dengan mencoba merangkum materi atau menjawab soal sendiri terlebih dahulu.",
            "Atur jadwal pengerjaan tugas lebih awal agar tidak terdorong mencari jawaban instan saat tenggat waktu mendekat.",
            "Perbanyak diskusi bersama dosen atau rekan kuliah untuk memperkuat pemahaman materi dan rasa percaya diri.",
        ],
    },
}

BAR_COLORS: Dict[str, str] = {
    "Rendah": "#34D399",  # Emerald neon lembut
    "Sedang": "#FBBF24",  # Amber lembut
    "Tinggi": "#F87171",  # Coral lembut
}


# =============================================================================
# DARK AESTHETIC CSS (DIINJEKSI VIA st.html AGAR TIDAK PERNAH TAMPIL SEBAGAI TEKS)
# =============================================================================
DARK_AESTHETIC_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 15% 10%, rgba(124, 58, 237, 0.16), transparent 42%),
        radial-gradient(circle at 85% 20%, rgba(56, 189, 248, 0.13), transparent 40%),
        linear-gradient(180deg, #070A12 0%, #0B1020 55%, #090D16 100%);
    color: #F8FAFC;
}

.block-container {
    max-width: 820px;
    padding-top: 2.2rem;
    padding-bottom: 3.2rem;
}

#MainMenu, footer {
    visibility: hidden;
}

/* Tipografi halus & nyaman dibaca */
h1, h2, h3, h4 {
    color: #F8FAFC !important;
    letter-spacing: -0.02em;
}

p, li, label, .stMarkdown {
    color: #E2E8F0;
}

[data-testid="stCaptionContainer"] p {
    color: #94A3B8 !important;
}

/* Card minimalis bawaan Streamlit (st.container(border=True)) */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(17, 24, 39, 0.72) !important;
    border: 1px solid rgba(139, 92, 246, 0.24) !important;
    border-radius: 16px !important;
    padding: 0.45rem 0.55rem !important;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35) !important;
    backdrop-filter: blur(8px);
}

/* Formulir Prediksi */
[data-testid="stForm"] {
    background: rgba(15, 23, 42, 0.78) !important;
    border: 1px solid rgba(99, 102, 241, 0.25) !important;
    border-radius: 18px !important;
    padding: 1.4rem 1.4rem 1.2rem 1.4rem !important;
    box-shadow: 0 12px 34px rgba(0, 0, 0, 0.38) !important;
}

/* Expander gelap yang rapi */
[data-testid="stExpander"] {
    background: rgba(17, 24, 39, 0.65) !important;
    border: 1px solid rgba(56, 189, 248, 0.18) !important;
    border-radius: 14px !important;
}

/* Tombol Primer (Ungu -> Biru Neon Lembut) */
.stButton > button[kind="primary"],
[data-testid="stFormSubmitButton"] > button {
    background: linear-gradient(135deg, #7C3AED 0%, #2563EB 100%) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(167, 139, 250, 0.45) !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    padding: 0.65rem 1.35rem !important;
    box-shadow: 0 8px 22px rgba(124, 58, 237, 0.28) !important;
    transition: transform 0.18s ease, box-shadow 0.18s ease, filter 0.18s ease !important;
}

.stButton > button[kind="primary"]:hover,
[data-testid="stFormSubmitButton"] > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 12px 28px rgba(56, 189, 248, 0.30) !important;
    filter: brightness(1.08);
}

/* Tombol Sekunder (Kembali ke Beranda) */
.stButton > button[kind="secondary"] {
    background: rgba(17, 24, 39, 0.85) !important;
    color: #CBD5E1 !important;
    border: 1px solid rgba(148, 163, 184, 0.28) !important;
    border-radius: 12px !important;
    font-weight: 500 !important;
    transition: border-color 0.18s ease, color 0.18s ease, background 0.18s ease !important;
}

.stButton > button[kind="secondary"]:hover {
    border-color: rgba(56, 189, 248, 0.6) !important;
    color: #FFFFFF !important;
    background: rgba(30, 41, 59, 0.9) !important;
}

/* Metric cards bersih */
[data-testid="stMetric"] {
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid rgba(139, 92, 246, 0.22);
    border-radius: 14px;
    padding: 0.85rem 1rem;
}

[data-testid="stMetricLabel"] p {
    color: #94A3B8 !important;
    font-weight: 600 !important;
}

[data-testid="stMetricValue"] {
    color: #F8FAFC !important;
}

hr {
    border-color: rgba(148, 163, 184, 0.16) !important;
}

/* Responsif untuk smartphone */
@media (max-width: 768px) {
    .block-container {
        padding-top: 1.2rem;
        padding-left: 0.95rem;
        padding-right: 0.95rem;
    }
    [data-testid="stForm"] {
        padding: 1rem 0.9rem !important;
    }
}
</style>
"""


# =============================================================================
# FUNGSI PEMUATAN MODEL, VALIDASI, PREDIKSI & VISUALISASI
# =============================================================================
@st.cache_resource
def load_models() -> Dict[str, Any]:
    """Memuat pipeline Random Forest dan Naive Bayes sekali saja tanpa training ulang."""
    missing = [str(p.name) for p in (RF_MODEL_PATH, NB_MODEL_PATH) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"File model tidak ditemukan: {', '.join(missing)}. "
            "Pastikan `model.joblib` dan `naive_bayes_model.joblib` berada di root aplikasi."
        )
    return {
        "Random Forest": joblib.load(RF_MODEL_PATH),
        "Naive Bayes": joblib.load(NB_MODEL_PATH),
    }


def fmt_pct(val: float, digits: int = 2) -> str:
    """Memformat proporsi (0-1) menjadi persentase berbahasa Indonesia."""
    return f"{val * 100:.{digits}f}%".replace(".", ",")


def validate_and_build_input_df(input_data: Dict[str, Any]) -> pd.DataFrame:
    """Memvalidasi seluruh 24 input wajib lalu menyusun DataFrame sesuai urutan pipeline."""
    missing = [feat for feat in ALL_FEATURES if feat not in input_data or input_data[feat] is None]
    if missing:
        raise ValueError(f"Fitur berikut belum diisi: {missing}")

    record: Dict[str, List[int]] = {}
    for feat in ALL_FEATURES:
        try:
            val = int(input_data[feat])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Nilai '{feat}' harus berupa bilangan bulat valid.") from exc

        if feat in NUMERIC_FEATURES and val not in LIKERT_OPTIONS:
            raise ValueError(f"Nilai indikator skala '{feat}' harus berada pada rentang 1–5 (diterima: {val}).")
        if feat in CATEGORY_LABELS and val not in CATEGORY_LABELS[feat]:
            raise ValueError(f"Kode kategori '{feat}' tidak valid: {val}.")

        record[feat] = [val]

    return pd.DataFrame(record)


def run_prediction(input_data: Dict[str, Any], pipeline) -> Dict[str, Any]:
    """Menjalankan inferensi menggunakan pipeline tersimpan tanpa mengubah preprocessing."""
    df_in = validate_and_build_input_df(input_data)
    pred_label = str(pipeline.predict(df_in)[0])
    raw_proba_arr = pipeline.predict_proba(df_in)[0]

    # Petakan probabilitas sesuai urutan classes_ milik classifier
    raw_map = {str(cls): float(p) for cls, p in zip(pipeline.classes_, raw_proba_arr)}
    ordered_proba = {cls: round(raw_map.get(cls, 0.0), 4) for cls in TARGET_CLASSES}

    return {
        "predicted_class": pred_label,
        "probabilities": ordered_proba,
        "raw_sum": float(sum(raw_proba_arr)),
    }


def plot_probability_chart(probabilities: Dict[str, float], algorithm_name: str):
    """Membuat grafik batang horizontal probabilitas dengan tema gelap yang selaras."""
    classes = TARGET_CLASSES
    probs_pct = [probabilities[c] * 100 for c in classes]
    colors = [BAR_COLORS[c] for c in classes]

    fig, ax = plt.subplots(figsize=(6.8, 3.0))
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#0F172A")

    bars = ax.barh(classes, probs_pct, color=colors, height=0.48, edgecolor="none")
    ax.set_xlim(0, 118)
    ax.set_xlabel("Probabilitas (%)", fontsize=9.5, fontweight="bold", color="#CBD5E1")
    ax.set_title(
        f"Distribusi Probabilitas — {algorithm_name}",
        fontsize=11,
        fontweight="bold",
        color="#F8FAFC",
        pad=12,
    )
    ax.invert_yaxis()
    ax.grid(axis="x", linestyle="--", alpha=0.25, color="#94A3B8")
    ax.set_axisbelow(True)
    ax.tick_params(colors="#E2E8F0", labelsize=9.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")

    for bar, pct in zip(bars, probs_pct):
        ax.text(
            bar.get_width() + 2.2,
            bar.get_y() + bar.get_height() / 2,
            f"{pct:.2f}%".replace(".", ","),
            va="center",
            fontsize=10,
            fontweight="bold",
            color="#F8FAFC",
        )

    plt.tight_layout()
    return fig


# =============================================================================
# HALAMAN 1: BERANDA (DARK AESTHETIC, BERSIH & MINIMALIS)
# =============================================================================
def render_beranda() -> None:
    """Menampilkan halaman Beranda sebagai tampilan awal tanpa navigasi atas."""
    st.html(
        "<div style='margin-bottom:0.35rem;font-size:0.8rem;font-weight:600;"
        "letter-spacing:0.12em;text-transform:uppercase;color:#38BDF8;'>"
        "AI ACADEMIC INSIGHT</div>"
    )
    st.title("AI Dependence Predictor")
    st.subheader("Prediksi Tingkat Ketergantungan Mahasiswa terhadap AI")

    st.write("")

    with st.container(border=True):
        st.markdown("#### Tentang Website")
        st.write(
            "Website ini membantu mahasiswa mengetahui tingkat ketergantungan terhadap AI "
            "dalam aktivitas kuliah. Berdasarkan profil singkat dan pengalaman belajarmu, "
            "sistem akan memperkirakan apakah tingkat ketergantungan berada pada kategori "
            "**Rendah**, **Sedang**, atau **Tinggi**, lengkap dengan peluang tiap kategori "
            "dan saran belajar yang seimbang."
        )

    st.write("")

    with st.container(border=True):
        st.markdown("#### Cara Menggunakan")
        st.markdown(
            "1. Tekan tombol **Mulai Prediksi** di bawah untuk membuka formulir.\n"
            "2. Pilih metode prediksi (**Random Forest** atau **Naive Bayes**), lalu isi "
            "5 data profil mahasiswa dan 19 pernyataan pengalaman belajar dengan skala **1–5**.\n"
            "3. Tekan **Prediksi** untuk melihat kategori hasil, probabilitas, dan rekomendasi belajar."
        )

    st.write("")

    if st.button("Mulai Prediksi", type="primary", width="stretch", key="btn_mulai_prediksi"):
        st.session_state["page"] = "prediksi"
        st.rerun()


# =============================================================================
# HALAMAN 2: PREDIKSI
# =============================================================================
def render_prediksi() -> None:
    """Menampilkan halaman Prediksi bertema gelap dengan tombol Kembali ke Beranda."""
    if st.button("← Kembali ke Beranda", type="secondary", key="btn_kembali_atas"):
        st.session_state["page"] = "beranda"
        st.rerun()

    st.title("Prediksi Ketergantungan AI")
    st.caption(
        "Isi seluruh pertanyaan berikut sesuai kondisi belajarmu saat ini. "
        "Tidak ada jawaban benar atau salah."
    )

    try:
        models = load_models()
    except FileNotFoundError as exc:
        st.error(str(exc))
        return

    with st.container(border=True):
        st.markdown("**Panduan Skala 1–5** *(untuk pernyataan pengalaman belajar)*")
        st.caption(
            "1 = Sangat Tidak Setuju  ·  2 = Tidak Setuju  ·  3 = Netral  ·  "
            "4 = Setuju  ·  5 = Sangat Setuju"
        )

    st.write("")

    with st.form("prediction_form", clear_on_submit=False):
        # Pilihan Algoritma Prediksi (Random Forest tetap default secara sistem)
        st.markdown("#### Metode Prediksi")
        selected_algo = st.radio(
            "Pilih algoritma:",
            options=["Random Forest", "Naive Bayes"],
            index=0,
            horizontal=True,
            key="input_algorithm",
        )
        algo_col1, algo_col2 = st.columns(2)
        with algo_col1:
            with st.container(border=True):
                st.markdown("**Random Forest**")
                st.caption(
                    "Random Forest adalah algoritma yang menggunakan beberapa pohon keputusan "
                    "untuk menentukan hasil prediksi berdasarkan pola dari data mahasiswa."
                )
        with algo_col2:
            with st.container(border=True):
                st.markdown("**Naive Bayes**")
                st.caption(
                    "Naive Bayes (Categorical Naive Bayes) adalah algoritma yang menggunakan "
                    "perhitungan probabilitas pada data kategorikal dan skala penilaian untuk "
                    "memperkirakan tingkat ketergantungan mahasiswa terhadap AI."
                )

        st.divider()

        # Bagian 1: Profil Mahasiswa (5 input wajib)
        st.markdown("#### 1. Profil Mahasiswa")
        col1, col2 = st.columns(2)
        with col1:
            gender_val = st.selectbox(
                "Jenis kelamin",
                options=list(CATEGORY_LABELS["gender"].keys()),
                index=None,
                placeholder="Pilih jenis kelamin...",
                format_func=lambda x: CATEGORY_LABELS["gender"][x],
                key="input_gender",
            )
            year_val = st.selectbox(
                "Tahun perkuliahan",
                options=list(CATEGORY_LABELS["year"].keys()),
                index=None,
                placeholder="Pilih tahun kuliah...",
                format_func=lambda x: CATEGORY_LABELS["year"][x],
                key="input_year",
            )
            uni_val = st.selectbox(
                "Jenis perguruan tinggi",
                options=list(CATEGORY_LABELS["university_type"].keys()),
                index=None,
                placeholder="Pilih jenis universitas...",
                format_func=lambda x: CATEGORY_LABELS["university_type"][x],
                key="input_university_type",
            )
        with col2:
            major_val = st.selectbox(
                "Bidang atau rumpun jurusan",
                options=list(CATEGORY_LABELS["major"].keys()),
                index=None,
                placeholder="Pilih bidang jurusan...",
                format_func=lambda x: CATEGORY_LABELS["major"][x],
                key="input_major",
            )
            usage_val = st.selectbox(
                "Lama menggunakan AI untuk belajar",
                options=list(CATEGORY_LABELS["ai_usage_duration"].keys()),
                index=None,
                placeholder="Pilih lama penggunaan AI...",
                format_func=lambda x: CATEGORY_LABELS["ai_usage_duration"][x],
                key="input_ai_usage_duration",
            )

        st.divider()

        # Bagian 2: Penilaian Pengalaman Belajar (19 input wajib skala 1-5)
        st.markdown("#### 2. Penilaian Pengalaman Belajar (Skala 1–5)")
        st.caption("Pilih angka 1 (Sangat Tidak Setuju) sampai 5 (Sangat Setuju) pada setiap pernyataan.")

        construct_groups = [
            (
                "Kepercayaan Diri Akademik (6 pernyataan)",
                "Seberapa yakin kamu memahami materi dan menyelesaikan tugas secara mandiri.",
                ASE_FEATURES,
            ),
            (
                "Tekanan & Stres Kuliah (4 pernyataan)",
                "Seberapa besar beban tugas dan kecemasan menghadapi tenggat waktu kuliah.",
                AST_FEATURES,
            ),
            (
                "Kebiasaan Berpikir Kritis (4 pernyataan)",
                "Kebiasaan memeriksa kebenaran informasi dan menimbang berbagai sudut pandang.",
                CT_FEATURES,
            ),
            (
                "Harapan Manfaat AI (5 pernyataan)",
                "Seberapa besar kamu merasa AI membantu mempercepat tugas dan meningkatkan hasil belajar.",
                PE_FEATURES,
            ),
        ]

        likert_inputs: Dict[str, Any] = {}
        for group_title, group_helper, feat_list in construct_groups:
            with st.expander(group_title, expanded=True):
                st.caption(group_helper)
                for idx, feat in enumerate(feat_list, start=1):
                    likert_inputs[feat] = st.radio(
                        f"{idx}. {INDICATOR_DESCRIPTIONS[feat]}",
                        options=LIKERT_OPTIONS,
                        index=None,
                        format_func=str,
                        horizontal=True,
                        key=f"input_{feat}",
                    )

        st.write("")
        submitted = st.form_submit_button(
            "Prediksi",
            type="primary",
            width="stretch",
        )

    # Hasil Prediksi ditampilkan di bawah formulir
    if submitted:
        raw_inputs: Dict[str, Any] = {
            **likert_inputs,
            "gender": gender_val,
            "year": year_val,
            "university_type": uni_val,
            "major": major_val,
            "ai_usage_duration": usage_val,
        }

        missing_fields = [feat for feat in ALL_FEATURES if raw_inputs.get(feat) is None]
        if missing_fields:
            st.error(
                f"Masih ada **{len(missing_fields)} pertanyaan** yang belum diisi. "
                "Lengkapi seluruh 5 profil mahasiswa dan 19 pernyataan skala 1–5 terlebih dahulu."
            )
            return

        selected_pipeline = models[selected_algo]

        try:
            result = run_prediction(raw_inputs, selected_pipeline)
        except Exception as exc:
            st.error(f"Terjadi kendala saat memproses prediksi: {exc}")
            return

        pred_cls = result["predicted_class"]
        probs = result["probabilities"]
        cfg = RESULT_CONFIG[pred_cls]

        st.divider()
        st.markdown("### Hasil Prediksi")

        with st.container(border=True):
            st.caption(f"Algoritma: {selected_algo}")
            st.html(
                f"<div style='border-left:4px solid {cfg['accent']};padding-left:0.9rem;margin:0.25rem 0 0.6rem 0;'>"
                f"<div style='font-size:1.35rem;font-weight:700;color:{cfg['accent']};'>{cfg['title']}</div>"
                f"</div>"
            )
            st.write(cfg["description"])

        st.write("")
        p1, p2, p3 = st.columns(3)
        p1.metric("Rendah", fmt_pct(probs["Rendah"]))
        p2.metric("Sedang", fmt_pct(probs["Sedang"]))
        p3.metric("Tinggi", fmt_pct(probs["Tinggi"]))

        st.write("")
        fig = plot_probability_chart(probs, selected_algo)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

        with st.container(border=True):
            st.markdown("#### Rekomendasi Edukatif")
            for rec in cfg["recommendations"]:
                st.markdown(f"- {rec}")

    st.write("")
    if st.button("Kembali ke Beranda", type="secondary", width="stretch", key="btn_kembali_bawah"):
        st.session_state["page"] = "beranda"
        st.rerun()


# =============================================================================
# ROUTING DUA HALAMAN (BERANDA -> PREDIKSI)
# =============================================================================
def main() -> None:
    """Menginjeksikan tema Dark Aesthetic dan mengatur perpindahan Beranda <-> Prediksi."""
    st.html(DARK_AESTHETIC_CSS)

    if "page" not in st.session_state:
        st.session_state["page"] = "beranda"

    if st.session_state["page"] == "prediksi":
        render_prediksi()
    else:
        render_beranda()


if __name__ == "__main__":
    main()
