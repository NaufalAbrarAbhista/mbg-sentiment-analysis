# ==========================================================
# File        : config.py
# Fungsi      : Menyimpan seluruh konfigurasi aplikasi
# Tahap RUP   : Elaboration → Construction
#
# WBS:
# T14 Analisis Requirement                 (2 hari)
# T18 Implementasi Program                 (12 hari)
#
# Durasi implementasi file : ±2 hari
# ==========================================================

import os
import torch

# ----------------------------------------------------------
# Konfigurasi device untuk proses inferensi
# (CPU/GPU otomatis)
# ----------------------------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------------------------------------------------
# Mapping label numerik menjadi label sentimen
# ----------------------------------------------------------

LABEL_MAP = {
    0: "Negatif",
    1: "Netral",
    2: "Positif"
}

# ----------------------------------------------------------
# Mapping label sentimen menjadi nilai numerik
# ----------------------------------------------------------

LABEL_TO_NUM = {
    "negatif": 0,
    "netral": 1,
    "positif": 2
}

# ----------------------------------------------------------
# Daftar skenario model Fine-Tuning IndoBERT
# ----------------------------------------------------------

SKENARIO_OPTIONS = {
    "Skenario 1 — LR=2e-5, Epoch=2": "skenario_1",
    "Skenario 2 — LR=2e-5, Epoch=3": "skenario_2",
    "Skenario 3 — LR=2e-5, Epoch=4": "skenario_3",
    "Skenario 4 — LR=2e-5, Epoch=5": "skenario_4",
    "Skenario 5 — LR=3e-5, Epoch=2": "skenario_5",
    "Skenario 6 — LR=3e-5, Epoch=3": "skenario_6",
    "Skenario 7 — LR=3e-5, Epoch=4": "skenario_7",
    "Skenario 8 — LR=3e-5, Epoch=5": "skenario_8",
}

# ----------------------------------------------------------
# Parameter masing-masing skenario model
# ----------------------------------------------------------

MODEL_INFO = {
    "skenario_1": {"lr": "2e-5", "epoch": 2, "batch": 32},
    "skenario_2": {"lr": "2e-5", "epoch": 3, "batch": 32},
    "skenario_3": {"lr": "2e-5", "epoch": 4, "batch": 32},
    "skenario_4": {"lr": "2e-5", "epoch": 5, "batch": 32},
    "skenario_5": {"lr": "3e-5", "epoch": 2, "batch": 32},
    "skenario_6": {"lr": "3e-5", "epoch": 3, "batch": 32},
    "skenario_7": {"lr": "3e-5", "epoch": 4, "batch": 32},
    "skenario_8": {"lr": "3e-5", "epoch": 5, "batch": 32},
}

# ----------------------------------------------------------
# Direktori utama aplikasi
# ----------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------
# Lokasi model hasil Fine-Tuning
# ----------------------------------------------------------

MODEL_PATHS = {
    "skenario_1": "/Users/naufalabrarabhista/Downloads/FILE SKRIPSI/Skenario 1/model",
    "skenario_2": "/Users/naufalabrarabhista/Downloads/FILE SKRIPSI/Skenario 2/model",
    "skenario_3": "/Users/naufalabrarabhista/Downloads/FILE SKRIPSI/Skenario 3/model",
    "skenario_4": "/Users/naufalabrarabhista/Downloads/FILE SKRIPSI/Skenario 4/model",
    "skenario_5": "/Users/naufalabrarabhista/Downloads/FILE SKRIPSI/Skenario 5/model",
    "skenario_6": "/Users/naufalabrarabhista/Downloads/FILE SKRIPSI/Skenario 6/model",
    "skenario_7": "/Users/naufalabrarabhista/Downloads/FILE SKRIPSI/Skenario 7/model",
    "skenario_8": "/Users/naufalabrarabhista/Downloads/FILE SKRIPSI/Skenario 8/model",
}