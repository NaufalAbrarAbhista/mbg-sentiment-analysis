# 🍱 MBG-Sentiment

**MBG-Sentiment** merupakan aplikasi analisis sentimen komentar TikTok mengenai **Program Makan Bergizi Gratis (MBG)** menggunakan metode **fine-tuning IndoBERT**. Repository ini dikembangkan sebagai implementasi penelitian skripsi Program Studi Teknik Informatika Universitas Sriwijaya.

Aplikasi dibangun menggunakan **Python**, **Hugging Face Transformers**, dan **Streamlit** sehingga dapat digunakan untuk melakukan prediksi sentimen baik terhadap satu komentar maupun banyak komentar sekaligus melalui unggahan file CSV.

---

# Fitur

* Prediksi sentimen satu komentar (manual input).
* Prediksi banyak komentar melalui file CSV.
* Delapan model hasil *fine-tuning* dengan konfigurasi *hyperparameter* yang berbeda.
* Menampilkan tingkat kepercayaan (*confidence score*) hasil prediksi.
* Visualisasi distribusi hasil prediksi.
* Visualisasi *confusion matrix*.
* Antarmuka berbasis Streamlit yang mudah digunakan.

---

# Struktur Repository

```text
mbg-sentiment/
│
├── app.py                 # Aplikasi utama Streamlit
├── config.py              # Konfigurasi aplikasi
├── utils.py               # Fungsi-fungsi pendukung
├── requirements.txt       # Daftar library yang dibutuhkan
│
├── models/                # Model hasil fine-tuning
├── dataset/               # Dataset (opsional)
├── assets/                # Gambar dan aset pendukung
│
└── README.md
```

---

# Persyaratan

Pastikan perangkat telah terpasang:

* Python 3.10 atau lebih baru
* Git
* pip

Disarankan menggunakan Virtual Environment agar instalasi library lebih rapi.

---

# Cara Menggunakan

## 1. Clone Repository

```bash
git clone https://github.com/username/mbg-sentiment.git
```

Masuk ke folder proyek.

```bash
cd mbg-sentiment
```

---

## 2. Membuat Virtual Environment (Opsional)

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### macOS / Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

---

## 3. Install Library

Install seluruh library yang dibutuhkan.

```bash
pip install -r requirements.txt
```

---

## 4. Menjalankan Aplikasi

Jalankan aplikasi Streamlit.

```bash
streamlit run app.py
```

Tunggu beberapa saat hingga browser terbuka secara otomatis.

---

# Cara Menggunakan Aplikasi

## Prediksi Manual

1. Pilih model yang ingin digunakan.
2. Masukkan komentar pada kotak input.
3. Tekan tombol **Prediksi**.
4. Sistem akan menampilkan:

   * Label sentimen
   * Confidence Score
   * Grafik probabilitas setiap kelas

---

## Prediksi Batch

1. Siapkan file CSV.
2. Pastikan terdapat kolom bernama:

```text
comment
```

Contoh isi file:

```csv
comment
Programnya sangat membantu masyarakat
Semoga anggarannya digunakan dengan baik
Saya kurang setuju dengan kebijakan ini
```

3. Upload file CSV.
4. Sistem akan memproses seluruh komentar.
5. Hasil prediksi dapat diunduh kembali.

---

# Daftar Model

Repository ini menyediakan delapan model hasil *fine-tuning* IndoBERT.

| Skenario | Learning Rate | Epoch |
| -------- | ------------- | ----- |
| 1        | 2e-5          | 2     |
| 2        | 2e-5          | 3     |
| 3        | 2e-5          | 4     |
| 4        | 2e-5          | 5     |
| 5        | 3e-5          | 2     |
| 6        | 3e-5          | 3     |
| 7        | 3e-5          | 4     |
| 8        | 3e-5          | 5     |

Berdasarkan hasil penelitian, **Skenario 6** menghasilkan performa terbaik.

---

# Label Sentimen

| Label   | Keterangan               |
| ------- | ------------------------ |
| Positif | Komentar bernada positif |
| Netral  | Komentar bersifat netral |
| Negatif | Komentar bernada negatif |

---

# Dataset

Dataset yang digunakan berasal dari komentar TikTok mengenai Program Makan Bergizi Gratis (MBG). Demi menjaga kepatuhan terhadap kebijakan distribusi data dan privasi, dataset asli tidak disertakan dalam repository ini.

Apabila ingin mereplikasi penelitian, pengguna dapat menggunakan dataset serupa dan mengikuti tahapan *preprocessing* serta *fine-tuning* sebagaimana dijelaskan pada skripsi.

---

# Teknologi yang Digunakan

* Python
* Hugging Face Transformers
* PyTorch
* Streamlit
* Pandas
* Scikit-learn
* Matplotlib

---

# Tujuan Repository

Repository ini dibuat sebagai:

* Implementasi penelitian skripsi.
* Media pembelajaran analisis sentimen menggunakan IndoBERT.
* Referensi bagi mahasiswa yang ingin mempelajari *fine-tuning* model Transformer untuk Bahasa Indonesia.
* Contoh implementasi aplikasi analisis sentimen berbasis Streamlit.

---

# Lisensi

Repository ini dibuat untuk keperluan penelitian dan pendidikan. Silakan menggunakan maupun mengembangkan proyek ini dengan tetap mencantumkan atribusi kepada penulis apabila digunakan sebagai referensi.
