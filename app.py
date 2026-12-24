"""
AI Dependence Predictor
Prediksi Tingkat Ketergantungan Mahasiswa terhadap AI

Aplikasi Streamlit dua halaman (Beranda & Prediksi) yang mandiri (self-contained)
dan menggunakan pipeline final Tuned Random Forest tersimpan (`model.joblib`)
tanpa melakukan training ulang.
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
MODEL_PATH = APP_DIR / "model.joblib"

# Konfigurasi halaman terpusat, bersih, tanpa sidebar navigasi kompleks
st.set_page_config(
    page_title="AI Dependence Predictor",
    page_icon="🤖",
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
    "gender": {0: "Perempuan (Female)", 1: "Laki-laki (Male)"},
    "year": {
        1: "Tahun ke-1",
        2: "Tahun ke-2",
        3: "Tahun ke-3",
        4: "Tahun ke-4",
        5: "Tahun ke-5",
    },
    "university_type": {
        0: "Universitas Swasta (Private)",
        1: "Universitas Negeri (Public)",
    },
    "major": {
        1: "Pendidikan (Education)",
        2: "Teknik (Engineering)",
        3: "Ekonomi (Economic)",
        4: "Bahasa (Language)",
        5: "Lainnya (Others)",
    },
    "ai_usage_duration": {
        1: "Kurang dari 1 tahun",
        2: "1 sampai < 2 tahun",
        3: "2 tahun atau lebih",
    },
}

# Terjemahan 19 butir pernyataan akademik asli dari Tabel 2 Viet et al. (2026)
INDICATOR_DESCRIPTIONS: Dict[str, str] = {
    "ase1": "Percaya diri memahami konsep paling kompleks yang disampaikan di kelas.",
    "ase2": "Percaya diri mampu mengerjakan tugas dan ujian dengan sangat baik.",
    "ase3": "Mampu menguasai keterampilan yang diajarkan pada mata kuliah.",
    "ase4": "Percaya diri belajar mandiri dan memahami materi perkuliahan sendiri.",
    "ase5": "Mampu meraih hasil akademik yang baik melalui kemampuan sendiri.",
    "ase6": "Mampu mencapai tujuan akademik meskipun menghadapi tantangan.",
    "ast1": "Khawatir mengenai peluang mendapatkan pekerjaan yang baik setelah lulus.",
    "ast2": "Merasa kewalahan dengan banyaknya beban tugas akademik.",
    "ast3": "Merasa cemas menghadapi tenggat waktu (deadline) dan tuntutan akademik.",
    "ast4": "Khawatir tidak mampu memenuhi ekspektasi akademik.",
    "ct1": "Menganalisis informasi secara cermat sebelum menerimanya sebagai kebenaran.",
    "ct2": "Mengevaluasi berbagai sudut pandang sebelum menarik kesimpulan.",
    "ct3": "Mampu menentukan relevansi dan validitas suatu argumen.",
    "ct4": "Mengembangkan solusi kreatif untuk permasalahan yang kompleks.",
    "pe1": "Penggunaan AI meningkatkan performa akademik saya.",
    "pe2": "AI membantu menyelesaikan tugas belajar lebih cepat.",
    "pe3": "Alat AI meningkatkan produktivitas belajar saya.",
    "pe4": "Penggunaan AI membuat tugas belajar menjadi lebih efisien.",
    "pe5": "Alat AI membantu saya meraih nilai yang lebih baik.",
}

LIKERT_OPTIONS: List[int] = [1, 2, 3, 4, 5]

NON_DIAGNOSIS_DISCLAIMER = (
    "Hasil ini merupakan prediksi berbasis model machine learning (Random Forest) "
    "dari pola data survei, bukan diagnosis psikologis atau penilaian klinis resmi. "
    "Kategori Rendah, Sedang, dan Tinggi merupakan keputusan metodologis proyek "
    "berdasarkan interval skala Likert 1–5."
)

# Warna konsisten: Hijau = Rendah, Kuning = Sedang, Merah = Tinggi
RESULT_CONFIG: Dict[str, Dict[str, Any]] = {
    "Rendah": {
        "icon": "🟢",
        "title": "Tingkat Ketergantungan Rendah",
        "color": "#1E8449",
        "bg": "#EAFAF1",
        "border": "#2ECC71",
        "description": (
            "Berdasarkan data yang dimasukkan, model memperkirakan tingkat ketergantungan "
            "terhadap AI berada pada kategori rendah."
        ),
        "recommendations": [
            "Pertahankan kemandirian belajar dan kebiasaan memverifikasi ulang setiap informasi dari AI.",
            "Gunakan AI secara selektif sebagai alat bantu eksplorasi konsep atau umpan balik, bukan pengganti proses berpikir.",
            "Terus kembangkan kemampuan berpikir kritis dan manajemen waktu belajar secara konsisten.",
        ],
    },
    "Sedang": {
        "icon": "🟡",
        "title": "Tingkat Ketergantungan Sedang",
        "color": "#9A6700",
        "bg": "#FEF9E7",
        "border": "#F1C40F",
        "description": (
            "Berdasarkan data yang dimasukkan, model memperkirakan tingkat ketergantungan "
            "terhadap AI berada pada kategori sedang."
        ),
        "recommendations": [
            "Biasakan menyusun kerangka pemikiran atau draf awal secara mandiri sebelum meminta bantuan AI.",
            "Selalu periksa kembali ketepatan logika, sumber referensi, dan konteks jawaban yang dihasilkan AI.",
            "Atur batasan kapan AI dipakai untuk memahami konsep dan kapan tugas dikerjakan sepenuhnya secara mandiri.",
        ],
    },
    "Tinggi": {
        "icon": "🔴",
        "title": "Tingkat Ketergantungan Tinggi",
        "color": "#B03A2E",
        "bg": "#FDEDEC",
        "border": "#E74C3C",
        "description": (
            "Berdasarkan data yang dimasukkan, model memperkirakan tingkat ketergantungan "
            "terhadap AI berada pada kategori tinggi."
        ),
        "recommendations": [
            "Kurangi ketergantungan pada AI secara bertahap dengan melatih penyelesaian soal atau ringkasan materi secara mandiri.",
            "Kelola beban tugas dan tenggat waktu lebih awal agar tidak terdorong mencari jawaban instan saat stres akademik meningkat.",
            "Manfaatkan diskusi bersama dosen atau rekan kuliah untuk memperkuat pemahaman materi dan kepercayaan diri akademik.",
        ],
    },
}

BAR_COLORS: Dict[str, str] = {
    "Rendah": "#2ECC71",  # Hijau
    "Sedang": "#F1C40F",  # Kuning
    "Tinggi": "#E74C3C",  # Merah
}


# =============================================================================
# FUNGSI PEMUATAN MODEL, VALIDASI, PREDIKSI & VISUALISASI
# =============================================================================
@st.cache_resource
def load_model():
    """Memuat pipeline final Random Forest sekali saja dari model.joblib."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"File model tidak ditemukan: {MODEL_PATH}. Pastikan `model.joblib` berada di direktori root proyek."
        )
    return joblib.load(MODEL_PATH)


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
            raise ValueError(f"Nilai indikator Likert '{feat}' harus berada pada rentang 1–5 (diterima: {val}).")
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


def plot_probability_chart(probabilities: Dict[str, float]):
    """Membuat grafik batang horizontal probabilitas untuk ketiga kelas."""
    classes = TARGET_CLASSES
    probs_pct = [probabilities[c] * 100 for c in classes]
    colors = [BAR_COLORS[c] for c in classes]

    fig, ax = plt.subplots(figsize=(6.8, 3.0))
    bars = ax.barh(classes, probs_pct, color=colors, height=0.52, edgecolor="#333333", linewidth=0.6)
    ax.set_xlim(0, 114)
    ax.set_xlabel("Probabilitas (%)", fontsize=10, fontweight="bold")
    ax.set_title("Grafik Probabilitas Prediksi", fontsize=11, fontweight="bold", pad=10)
    ax.invert_yaxis()
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, pct in zip(bars, probs_pct):
        ax.text(
            bar.get_width() + 2.0,
            bar.get_y() + bar.get_height() / 2,
            f"{pct:.2f}%",
            va="center",
            fontsize=10,
            fontweight="bold",
            color="#222222",
        )

    plt.tight_layout()
    return fig


# =============================================================================
# HALAMAN 1: BERANDA
# =============================================================================
def render_beranda() -> None:
    """Menampilkan halaman Beranda sebagai halaman pertama aplikasi."""
    st.title("🤖 AI Dependence Predictor")
    st.subheader("Prediksi Tingkat Ketergantungan Mahasiswa terhadap AI")
    st.write(
        "Sistem berbasis *Machine Learning* untuk memprediksi tingkat ketergantungan "
        "mahasiswa terhadap *Artificial Intelligence* (**Rendah**, **Sedang**, atau **Tinggi**) "
        "berdasarkan profil mahasiswa dan penilaian indikator akademik."
    )
    st.divider()

    st.markdown("### Tentang Algoritma Random Forest")
    st.write(
        "Aplikasi ini menggunakan algoritma **Random Forest Classifier** (*Supervised Learning* — "
        "*Multiclass Classification*) yang menggabungkan prediksi dari **200 pohon keputusan** "
        "untuk menghasilkan kategori prediksi beserta probabilitas masing-masing kelas secara objektif. "
        "Model dilatih pada data survei mahasiswa **Viet et al. (2026)** dengan **24 fitur prediktor** "
        "dan seluruh pra-pemrosesan tersimpan utuh di dalam `model.joblib`."
    )

    row1_c1, row1_c2 = st.columns(2)
    row1_c1.metric("Algoritma", "Random Forest")
    row1_c2.metric("Jumlah Fitur", "24 Fitur Prediktor")

    row2_c1, row2_c2 = st.columns(2)
    row2_c1.metric("Akurasi Testing (n = 316)", "67,72%")
    row2_c2.metric("Macro F1-Score Testing", "0,6150")
    st.caption(
        "Metrik evaluasi aktual pada 316 data testing penelitian (pada uji sensitivitas 270 data testing "
        "tanpa overlap profil fitur: Akurasi 62,59% dan Macro F1-Score 0,5805)."
    )

    st.markdown("### Alur Penggunaan")
    st.markdown(
        """
        1. Tekan tombol **Mulai Prediksi** di bawah ini.
        2. Lengkapi **5 Informasi Mahasiswa** dan **19 Indikator Penilaian Akademik** (skala Likert 1–5).
        3. Tekan **Prediksi Sekarang** untuk melihat kategori, probabilitas, grafik, dan rekomendasi singkat.
        """
    )

    st.markdown("")
    if st.button("Mulai Prediksi", type="primary", width="stretch", key="btn_mulai_prediksi"):
        st.session_state["page"] = "prediksi"
        st.rerun()

    st.divider()
    st.caption(NON_DIAGNOSIS_DISCLAIMER)


# =============================================================================
# HALAMAN 2: FORMULIR PREDIKSI & HASIL PREDIKSI
# =============================================================================
def render_prediksi() -> None:
    """Menampilkan halaman Formulir Prediksi beserta hasil prediksi di bawah formulir."""
    st.title("🤖 AI Dependence Predictor")
    st.caption("Formulir Prediksi Tingkat Ketergantungan Mahasiswa terhadap AI")

    if st.button("← Kembali ke Beranda", key="btn_kembali_atas"):
        st.session_state["page"] = "beranda"
        st.rerun()

    st.divider()

    try:
        pipeline = load_model()
    except FileNotFoundError as exc:
        st.error(str(exc))
        return

    st.markdown("### 📋 Formulir Prediksi")
    st.write("Lengkapi seluruh **5 informasi mahasiswa** dan **19 indikator penilaian akademik** berikut.")

    with st.form("prediction_form", clear_on_submit=False):
        # Bagian 1: Informasi Mahasiswa (5 input)
        st.markdown("#### 1. Informasi Mahasiswa")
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
                placeholder="Pilih tahun perkuliahan...",
                format_func=lambda x: CATEGORY_LABELS["year"][x],
                key="input_year",
            )
            uni_val = st.selectbox(
                "Jenis universitas",
                options=list(CATEGORY_LABELS["university_type"].keys()),
                index=None,
                placeholder="Pilih jenis universitas...",
                format_func=lambda x: CATEGORY_LABELS["university_type"][x],
                key="input_university_type",
            )
        with col2:
            major_val = st.selectbox(
                "Bidang atau program studi",
                options=list(CATEGORY_LABELS["major"].keys()),
                index=None,
                placeholder="Pilih bidang studi...",
                format_func=lambda x: CATEGORY_LABELS["major"][x],
                key="input_major",
            )
            usage_val = st.selectbox(
                "Durasi penggunaan AI",
                options=list(CATEGORY_LABELS["ai_usage_duration"].keys()),
                index=None,
                placeholder="Pilih durasi penggunaan AI...",
                format_func=lambda x: CATEGORY_LABELS["ai_usage_duration"][x],
                key="input_ai_usage_duration",
            )

        # Bagian 2: Penilaian Akademik (19 indikator dalam 4 bagian yang dapat dibuka/ditutup)
        st.markdown("#### 2. Penilaian Akademik (Skala Likert 1–5)")
        st.caption(
            "**1** = Sangat Tidak Setuju · **2** = Tidak Setuju · **3** = Netral · "
            "**4** = Setuju · **5** = Sangat Setuju"
        )

        construct_groups = [
            ("Academic Self-Efficacy — Efikasi Diri Akademik (ASE1–ASE6)", ASE_FEATURES),
            ("Academic Stress — Stres Akademik (AST1–AST4)", AST_FEATURES),
            ("Critical Thinking — Berpikir Kritis (CT1–CT4)", CT_FEATURES),
            ("Performance Expectancy — Ekspektasi Kinerja AI (PE1–PE5)", PE_FEATURES),
        ]

        likert_inputs: Dict[str, Any] = {}
        for title, feat_list in construct_groups:
            with st.expander(title, expanded=True):
                st.caption("Skala: 1 = Sangat Tidak Setuju · 2 = Tidak Setuju · 3 = Netral · 4 = Setuju · 5 = Sangat Setuju")
                for feat in feat_list:
                    likert_inputs[feat] = st.radio(
                        f"**{feat.upper()}** — {INDICATOR_DESCRIPTIONS[feat]}",
                        options=LIKERT_OPTIONS,
                        index=None,
                        format_func=str,
                        horizontal=True,
                        key=f"input_{feat}",
                    )

        submitted = st.form_submit_button(
            "Prediksi Sekarang",
            type="primary",
            width="stretch",
        )

    if st.button("Kembali ke Beranda", width="stretch", key="btn_kembali_bawah"):
        st.session_state["page"] = "beranda"
        st.rerun()

    # Hasil Prediksi ditampilkan di bawah formulir pada halaman Prediksi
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
            missing_text = ", ".join(f"`{f.upper()}`" for f in missing_fields)
            st.error(
                f"Formulir belum lengkap! Harap isi seluruh **24 input wajib** terlebih dahulu. "
                f"Masih terdapat **{len(missing_fields)} kolom** yang kosong: {missing_text}."
            )
            return

        try:
            result = run_prediction(raw_inputs, pipeline)
        except Exception as exc:
            st.error(f"Terjadi kesalahan saat melakukan prediksi: {exc}")
            return

        pred_cls = result["predicted_class"]
        probs = result["probabilities"]
        cfg = RESULT_CONFIG[pred_cls]

        st.divider()
        st.markdown("### 📊 Hasil Prediksi")

        st.markdown(
            f"""
            <div style="
                background-color: {cfg['bg']};
                border-left: 6px solid {cfg['border']};
                border-radius: 10px;
                padding: 1.15rem 1.25rem;
                margin-bottom: 1rem;
                word-wrap: break-word;
            ">
                <h2 style="margin: 0 0 0.4rem 0; color: {cfg['color']}; font-size: clamp(1.15rem, 3.2vw, 1.55rem); line-height: 1.3;">
                    {cfg['icon']} {cfg['title']}
                </h2>
                <p style="margin: 0; color: #222222; font-size: 0.96rem; line-height: 1.5;">
                    {cfg['description']}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### Rincian Probabilitas")
        p1, p2, p3 = st.columns(3)
        p1.metric("🟢 Rendah", f"{probs['Rendah'] * 100:.2f}%".replace(".", ","))
        p2.metric("🟡 Sedang", f"{probs['Sedang'] * 100:.2f}%".replace(".", ","))
        p3.metric("🔴 Tinggi", f"{probs['Tinggi'] * 100:.2f}%".replace(".", ","))

        fig = plot_probability_chart(probs)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

        st.markdown("#### 💡 Rekomendasi Edukatif Singkat")
        for rec in cfg["recommendations"]:
            st.markdown(f"- {rec}")

        st.info(f"**Disclaimer:** {NON_DIAGNOSIS_DISCLAIMER}")


# =============================================================================
# ROUTING DUA HALAMAN UTAMA (BERANDA <-> PREDIKSI)
# =============================================================================
def main() -> None:
    """Mengatur perpindahan antara halaman Beranda dan halaman Prediksi."""
    if "page" not in st.session_state:
        st.session_state["page"] = "beranda"

    if st.session_state["page"] == "prediksi":
        render_prediksi()
    else:
        render_beranda()


if __name__ == "__main__":
    main()
