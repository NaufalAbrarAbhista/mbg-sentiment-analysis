# ==========================================================
# File        : utils.py
# Fungsi      : Menyediakan fungsi utilitas aplikasi
# Tahap RUP   : Construction
#
# WBS:
# T18 Implementasi Program                (12 hari)
# T20 Implementasi Pengujian              (3 hari)
# T21 Perbaikan Program                   (4 hari)
#
# Durasi implementasi file : ±5 hari
# ==========================================================

import os
import streamlit as st
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import classification_report, confusion_matrix
from transformers import BertTokenizer, BertForSequenceClassification

from config import (
    DEVICE,
    LABEL_MAP,
    LABEL_TO_NUM,
    MODEL_PATHS,
)

# ----------------------------------------------------------
# Memuat tokenizer IndoBERT
# ----------------------------------------------------------

@st.cache_resource
def load_tokenizer(skenario_key: str):
    return BertTokenizer.from_pretrained(
        MODEL_PATHS[skenario_key]
    )

# ----------------------------------------------------------
# Memuat model Fine-Tuning IndoBERT
# ----------------------------------------------------------

@st.cache_resource
def load_model(skenario_key):

    model = BertForSequenceClassification.from_pretrained(
        MODEL_PATHS[skenario_key]
    )

    model.to(DEVICE)
    model.eval()

    return model

    model.to(DEVICE)
    model.eval()

    return model

# ----------------------------------------------------------
# Melakukan prediksi sentimen terhadap input teks
# ----------------------------------------------------------

def predict(text: str, model, tokenizer):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=128
    )

    inputs = {
        k: v.to(DEVICE)
        for k, v in inputs.items()
    }

    with torch.no_grad():

        logits = model(**inputs).logits

        probs = torch.softmax(
            logits,
            dim=-1
        )

        conf, pred = torch.max(
            probs,
            dim=-1
        )

    return (
        pred.item(),
        conf.item(),
        probs.squeeze().tolist()
    )

# ----------------------------------------------------------
# Menampilkan confusion matrix hasil evaluasi
# ----------------------------------------------------------

def plot_confusion_matrix(y_true, y_pred):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1, 2]
    )

    fig, ax = plt.subplots(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax,
        xticklabels=["Negatif", "Netral", "Positif"],
        yticklabels=["Negatif", "Netral", "Positif"],
    )

    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    ax.set_title("Confusion Matrix")

    plt.tight_layout()

    st.pyplot(fig)

    plt.close()

# ----------------------------------------------------------
# Menampilkan distribusi hasil prediksi
# ----------------------------------------------------------

def plot_distribution(df):

    counts = (
        df["prediksi"]
        .value_counts()
        .reindex(
            ["Negatif", "Netral", "Positif"],
            fill_value=0
        )
    )

    fig, ax = plt.subplots(figsize=(6, 4))

    colors = [
        "#e74c3c",
        "#95a5a6",
        "#2ecc71"
    ]

    bars = ax.bar(
        counts.index,
        counts.values,
        color=colors,
        edgecolor="white"
    )

    for bar, val in zip(
        bars,
        counts.values
    ):

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.5,
            str(val),
            ha="center",
            fontweight="bold"
        )

    ax.set_title(
        "Distribusi Sentimen Prediksi"
    )

    ax.set_ylabel(
        "Jumlah Komentar"
    )

    ax.set_xlabel(
        "Sentimen"
    )

    plt.tight_layout()

    st.pyplot(fig)

    plt.close()

# ----------------------------------------------------------
# Menampilkan confidence score tiap kelas
# ----------------------------------------------------------

def plot_confidence_bar(probs: list):

    fig, ax = plt.subplots(figsize=(5, 3))

    labels = [
        "Negatif",
        "Netral",
        "Positif"
    ]

    colors = [
        "#e74c3c",
        "#95a5a6",
        "#2ecc71"
    ]

    ax.barh(
        labels,
        [p * 100 for p in probs],
        color=colors
    )

    for i, v in enumerate(probs):

        ax.text(
            v * 100 + 0.5,
            i,
            f"{v*100:.1f}%",
            va="center",
            fontsize=10
        )

    ax.set_xlim(0, 110)

    ax.set_xlabel(
        "Confidence (%)"
    )

    ax.set_title(
        "Distribusi Confidence"
    )

    plt.tight_layout()

    st.pyplot(fig)

    plt.close()