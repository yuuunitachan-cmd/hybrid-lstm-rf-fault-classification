# Sistem Klasifikasi Gangguan Jaringan Listrik Menggunakan Metode Hybrid Random Forest dan Long Short-Term Memory (LSTM)

Repositori ini berisi implementasi sistem klasifikasi gangguan jaringan listrik tiga fasa. Sistem menggunakan arsitektur hybrid kaskade dua tahap: LSTM sebagai detektor biner yang memanfaatkan pola urutan waktu, dan Random Forest sebagai pengklasifikasi jenis gangguan pada segmen yang terdeteksi.

## Deskripsi Sistem

Sistem bekerja pada data arus dan tegangan tiga fasa (Ia, Ib, Ic, Va, Vb, Vc) dari simulasi sistem transmisi, dan terdiri dari dua tahap:

1. **Tahap deteksi (LSTM).** Model LSTM biner menerima window berukuran (10, 6) hasil normalisasi z-score dan menghasilkan probabilitas adanya gangguan, p_LSTM. Jika p_LSTM < 0,50, window langsung diberi label Normal (0000). Jika p_LSTM ≥ 0,50, window diteruskan ke tahap klasifikasi.
2. **Tahap klasifikasi (Random Forest).** Model Random Forest mengklasifikasikan jenis kondisi jaringan dari fitur pada timestep terakhir window. Keenam kelas adalah Normal (0000), satu fasa ke tanah (1001), antar-fasa (0110), dua fasa ke tanah (0111), tiga fasa (1011), dan tiga fasa ke tanah (1111).

Dengan mekanisme ini, Random Forest hanya memproses window yang terindikasi gangguan, sehingga beban klasifikasi berkurang pada kondisi normal yang dominan.

## Alur Sistem

```
detect_dataset.csv ──► pra-pemrosesan ──► window (10, 6) ──► LSTM ──► p_LSTM
                                                                  │
                                       p_LSTM < 0,50 ─────────────┼──► Normal (0000)
                                       p_LSTM ≥ 0,50 ─────────────┘
                                                                  │
classData.csv ──► label 4-bit (G, C, B, A) ──► Random Forest ◄────┘
                                                  │
                                                  └──► jenis gangguan (6 kelas)
```

Pra-pemrosesan meliputi:
- Penggabungan label kelas dari `classData.csv` ke `detect_dataset.csv` berdasarkan kesamaan nilai enam fitur secara persis.
- Normalisasi z-score dengan mean dan simpangan baku yang dihitung dari data latih saja.
- Pembentukan sliding window dengan panjang 10 timestep dan langkah geser 1.

## Struktur Folder

```
EKSPERIMEN/
├── eksperimen_jst.ipynb          # notebook utama
├── eksperimen3_kaskade.py        # verifikasi pipeline kaskade (opsional)
├── requirements.txt
├── data/                         # dibuat manual, berisi dataset dari Kaggle
│   ├── detect_dataset.csv
│   └── classData.csv
└── presentasi_hasil/             # dibuat otomatis saat notebook dijalankan
    ├── model_terbaik/            # model LSTM (.keras) dan RF (.joblib)
    ├── hasil_eksperimen1.csv
    ├── hasil_eksperimen2.csv
    ├── eksperimen3_per_run.csv
    ├── eksperimen3_ringkasan.csv
    ├── eksperimen4_per_run.csv
    ├── eksperimen4_ringkasan.csv
    ├── riwayat_lstm_*.csv
    └── *.png
```

## Dataset

Dataset tidak disertakan dalam repositori. Unduh terlebih dahulu dari Kaggle:

https://www.kaggle.com/datasets/esathyaprakash/electrical-fault-detection-and-classification?resource=download

Setelah diunduh:

1. Buat folder `data/` di dalam folder `EKSPERIMEN/` jika belum ada.
2. Salin `detect_dataset.csv` (12.001 baris) dan `classData.csv` (7.861 baris) ke dalam folder `data/`.

Notebook membaca kedua file dari `data/` dan akan berhenti dengan error jika file tersebut tidak ditemukan.

## Persyaratan

- Python 3.9 hingga 3.12 (TensorFlow 2.16 tidak mendukung versi di luar rentang ini).
- Pustaka yang tercantum di `requirements.txt`.

Eksperimen dijalankan pada prosesor AMD Ryzen 5 dengan RAM 8 GB tanpa GPU.

## Instalasi

Buka terminal di folder `EKSPERIMEN/`, lalu jalankan:

```powershell
# Windows (PowerShell)
python -m venv venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

```bash
# macOS / Linux
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Menjalankan Sistem

### 1. Melalui notebook (disarankan)

1. Pastikan folder `data/` sudah berisi dua file CSV dari Kaggle.
2. Buka `eksperimen_jst.ipynb` di VS Code atau Jupyter.
3. Pilih kernel dari environment `venv` yang sudah dibuat.
4. Pastikan kernel dijalankan dari folder `EKSPERIMEN/`, agar path `data/` dan `presentasi_hasil/` terbaca.
5. Jalankan **Restart & Run All**.

Folder `presentasi_hasil/` dibuat otomatis oleh notebook. Notebook menjalankan empat eksperimen secara berurutan:
- **Eksperimen 1:** pelatihan dan evaluasi detektor LSTM biner.
- **Eksperimen 2:** pelatihan dan evaluasi klasifikasi Random Forest enam kelas.
- **Eksperimen 3:** evaluasi sistem kaskade dibandingkan RF saja.
- **Eksperimen 4:** perbandingan klasifikasi enam kelas dengan LSTM 6-kelas dan KNN.

### 2. Verifikasi pipeline kaskade (satu split dan seed)

```powershell
python eksperimen3_kaskade.py
```

Skrip ini memuat model LSTM dan RF yang sesuai dari `presentasi_hasil/model_terbaik/`, menghitung prediksi kaskade pada data uji, lalu mencetak jumlah window uji, jumlah window yang diteruskan ke RF, serta akurasi dan macro F1. Hasilnya disimpan ke `presentasi_hasil/verifikasi_kaskade_split70_seed42.csv`.

Konfigurasi split dan seed diatur di bagian atas skrip (`SPLIT` dan `SEED`). Jalankan notebook terlebih dahulu agar model dan CSV pembanding sudah tersedia.

## Konfigurasi Utama

| Komponen | Nilai |
|---|---|
| Window | 10 timestep, langkah geser 1, input (10, 6) |
| Normalisasi | z-score, statistik dari data latih |
| LSTM | 64 unit, tanh, dropout 0,2, Adam (lr 0,001), batch 32, maksimum 50 epoch, early stopping (patience 10) |
| Ambang deteksi | p_LSTM ≥ 0,50 |
| Random Forest | 200 pohon, kedalaman maksimum 15, kriteria Gini, class_weight balanced |
| Pembagian data | 70:30, 80:20, 90:10 (LSTM kronologis; RF stratified) |
| Seed | 42, 43, 44, 45, 46 |

## Hasil

Hasil lengkap tersimpan di folder `presentasi_hasil/` setelah notebook dijalankan. Ringkasan untuk pembagian 70:30 dengan lima seed:

- **Deteksi LSTM:** akurasi, precision, recall, dan F1 tinggi, dengan rata-rata detection delay sekitar 1,4 window (`hasil_eksperimen1.csv`).
- **Klasifikasi enam kelas:** Random Forest memperoleh akurasi tertinggi dibandingkan LSTM 6-kelas dan KNN (`hasil_eksperimen2.csv`, `eksperimen4_ringkasan.csv`).
- **Sistem kaskade:** akurasi pada seluruh window sama dengan RF saja, sementara RF hanya memproses sekitar sepertiga window uji (`eksperimen3_ringkasan.csv`).

Riwayat training per epoch untuk setiap split dan seed tersedia di file `riwayat_lstm_*.csv`.

## Keterbatasan

- Segmen uji kronologis 70:30 hanya memuat satu jenis gangguan (1111) dan satu kejadian onset. Hasil deteksi dan kaskade mencerminkan kondisi ini.
- Evaluasi klasifikasi enam kelas menggunakan pembagian stratified acak pada `classData.csv`.
- Mekanisme notifikasi bertingkat (Waspada, Peringatan, Kritis) belum dievaluasi dan tidak termasuk hasil sistem ini.
- Sistem belum diuji pada data jaringan listrik riil.

## Catatan Reproduktifitas

- Model di `model_terbaik/` dibuat dengan scikit-learn 1.5.0. Versi lain dapat menghasilkan sedikit perbedaan.
- Notebook menggunakan nama folder `presentasi_hasil` (huruf kecil). Jika ada sel yang masih memakai `PRESENTASI_HASIL`, samakan penulisannya agar berjalan di Linux maupun Windows.
- Jika hasil verifikasi kaskade tidak sama dengan `eksperimen3_per_run.csv`, periksa cara penggabungan label dan standardisasi fitur RF terlebih dahulu.

## Penulis

- Yunita Muthmainnah Ibrahim
- Sulfiana

Program Studi Teknik Komputer, Jurusan Teknik Informatika dan Komputer, Universitas Negeri Makassar.

## Lisensi

MIT  