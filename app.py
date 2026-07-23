# ==========================================================
# File        : app.py
# Fungsi      : Halaman utama aplikasi Streamlit
# Tahap RUP   : Construction → Transition
#
# WBS:
# T16 Mendesain Interface                 (2 hari)
# T18 Implementasi Program               (12 hari)
# T20 Implementasi Pengujian              (3 hari)
# T21 Perbaikan Program                   (4 hari)
#
# Durasi implementasi file : ±5 hari
# ==========================================================

import streamlit as st
import pandas as pd

from sklearn.metrics import classification_report

from config import (
    DEVICE,
    LABEL_MAP,
    LABEL_TO_NUM,
    SKENARIO_OPTIONS,
    MODEL_INFO,
)

from utils import (
    load_model,
    load_tokenizer,
    predict,
    plot_distribution,
    plot_confusion_matrix,
    plot_confidence_bar,
)

# ----------------------------------------------------------
# Halaman prediksi menggunakan input manual
# ----------------------------------------------------------

def page_manual(model, tokenizer):
    st.subheader("Input Teks Manual")
    teks = st.text_area("Masukkan komentar:", height=120,
                         placeholder="Contoh: Program makan bergizi gratis sangat membantu anak sekolah")
    if st.button("Prediksi Sentimen", type="primary") and teks.strip():
        with st.spinner("Memproses..."):
            pred, conf, probs = predict(teks, model, tokenizer)
        label = LABEL_MAP[pred]
        warna = {"Positif": "🟢", "Netral": "🟡", "Negatif": "🔴"}
        st.markdown(f"### Hasil: {warna[label]} **{label}**")
        st.metric("Confidence", f"{conf * 100:.2f}%")
        plot_confidence_bar(probs)

# ----------------------------------------------------------
# Halaman prediksi menggunakan file CSV/TSV
# ----------------------------------------------------------

def page_file(model, tokenizer):
    st.subheader("Upload File Komentar")
    st.caption("Format: CSV/TSV dengan kolom `comment` dan opsional `label` (negatif/netral/positif)")

    uploaded = st.file_uploader("Pilih file:", type=["csv", "tsv", "txt"])
    if not uploaded:
        return

    sep = "\t" if uploaded.name.endswith(".tsv") else ","
    try:
        df = pd.read_csv(uploaded, sep=sep)
    except Exception as e:
        st.error(f"Gagal membaca file: {e}")
        return

    if "comment" not in df.columns:
        st.error("Kolom `comment` tidak ditemukan di file.")
        return

    st.write("**Preview data:**", df.head())

    if st.button("Jalankan Prediksi", type="primary"):
        with st.spinner("Memproses semua komentar..."):
            preds, confs = [], []
            bar = st.progress(0)
            for i, row in enumerate(df["comment"].astype(str)):
                pred, conf, _ = predict(row, model, tokenizer)
                preds.append(LABEL_MAP[pred])
                confs.append(round(conf * 100, 2))
                bar.progress((i + 1) / len(df))

        df["prediksi"]       = preds
        df["confidence (%)"] = confs

        st.success(f"Selesai! {len(df)} komentar diproses.")
        st.write("**Hasil Prediksi:**", df[["comment", "prediksi", "confidence (%)"]].head(20))

        col1, col2 = st.columns(2)
        with col1:
            plot_distribution(df)

        if "label" in df.columns:
            df["label_clean"] = df["label"].str.lower().str.strip()
            valid = df[df["label_clean"].isin(LABEL_TO_NUM.keys())].copy()
            if not valid.empty:
                with col2:
                    y_true = valid["label_clean"].map(LABEL_TO_NUM).tolist()
                    y_pred = valid["prediksi"].map(
                        {"Negatif": 0, "Netral": 1, "Positif": 2}
                    ).tolist()
                    plot_confusion_matrix(y_true, y_pred)

                st.subheader("Classification Report")
                report = classification_report(
                    y_true, y_pred,
                    target_names=["Negatif", "Netral", "Positif"],
                    zero_division=0
                )
                st.code(report)

        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇ Download Hasil CSV",
            data=csv,
            file_name="hasil_prediksi_mbg.csv",
            mime="text/csv"
        )

# ----------------------------------------------------------
# Fungsi utama aplikasi
#
# Aktivitas:
# - Menampilkan konfigurasi model
# - Memuat model dan tokenizer
# - Menentukan mode input
# - Menampilkan hasil prediksi
# ----------------------------------------------------------

def main():
    st.set_page_config(
        page_title="Analisis Sentimen MBG",
        page_icon="🍱",
        layout="wide"
    )

    with st.sidebar:
        st.markdown("### Analisis Sentimen Opini Masyarakat Terhadap Program Makan Bergizi Gratis Menggunakan Fine-Tuning IndoBERT")
        st.divider()

        st.subheader("⚙️ Konfigurasi Model")
        skenario_label = st.selectbox(
            "Pilih Skenario:",
            list(SKENARIO_OPTIONS.keys())
        )

        skenario_key = SKENARIO_OPTIONS[skenario_label]
        info = MODEL_INFO[skenario_key]

        st.markdown(f"""
        | Parameter | Nilai |
        |---|---|
        | Learning Rate | `{info['lr']}` |
        | Epoch | `{info['epoch']}` |
        | Batch Size | `{info['batch']}` |
        | Base Model | `indobert-base-p1` |
        """)

        st.divider()
        mode = st.radio(
            "Mode Input:",
            ["Manual Input", "Upload File"]
        )

    # Load model & tokenizer
    try:
        model = load_model(skenario_key)
        tokenizer = load_tokenizer(skenario_key)
        st.sidebar.success("Model berhasil dimuat ✓")

    except Exception as e:
        st.sidebar.error("Gagal memuat model.")
        st.exception(e)
        return

    st.title("Analisis Sentimen Opini Masyarakat Terhadap Program Makan Bergizi Gratis Menggunakan Fine-Tuning IndoBERT")
    st.divider()

    if mode == "Manual Input":
        page_manual(model, tokenizer)
    else:
        page_file(model, tokenizer)


if __name__ == "__main__":
    main()