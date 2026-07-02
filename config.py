import os
import torch

# Device yang digunakan untuk inferensi
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Label Mapping
LABEL_MAP = {
    0: "Negatif",
    1: "Netral",
    2: "Positif"
}

LABEL_TO_NUM = {
    "negatif": 0,
    "netral": 1,
    "positif": 2
}

# Daftar skenario model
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

# Informasi masing-masing model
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

# Direktori utama project
BASE_DIR = os.path.dirname(os.path.abspath(__file__))