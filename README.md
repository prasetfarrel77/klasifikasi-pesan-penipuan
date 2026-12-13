# Filter Pesan Penipuan Mahasiswa UHO dengan AdaBoost dan SGD Classifier, Dilengkapi Forward Chaining dan Certainty Factor

Proyek mata kuliah Artificial Intelligence.

- **Nama:** Muh. Farrel Prasetya Rasit
- **NIM:** E1E125057
- **Kelas:** B
- **Jurnal tujuan:** [Jurnal RESTI (Rekayasa Sistem dan Teknologi Informasi)](https://jurnal.iaii.or.id/index.php/RESTI)

## Deskripsi

Sistem peringatan dini untuk pesan penipuan (SMS atau WhatsApp) yang menyasar mahasiswa, seperti beasiswa palsu,
UKT palsu, akun diblokir, permintaan OTP, lowongan fiktif, dan penyamaran dosen. Sistem menggabungkan dua bagian
yang bekerja bersama:

1. **Machine learning:** TF-IDF + AdaBoost dan SGD Classifier (dibandingkan), menghasilkan probabilitas penipuan.
2. **AI klasik:** 8 aturan IF-THEN dengan forward chaining dan Certainty Factor (CF). Aturan R8 memakai probabilitas
   dari model sebagai fakta, sehingga kedua bagian benar-benar saling terhubung.

Keluarannya adalah tingkat bahaya (Bahaya tinggi, Waspada, Relatif aman), aturan yang terpicu, dan saran tindakan.

## Lima komponen wajib

| No | Komponen | Lokasi |
|---|---|---|
| 1 | Analisis masalah: penipuan pesan yang menyasar mahasiswa, pengguna sistem adalah mahasiswa, kebutuhan data berupa pesan berlabel | paper |
| 2 | Model machine learning: AdaBoost vs SGD Classifier, pembagian data latih dan uji 80:20, validasi silang 5-fold, confusion matrix, presisi, recall, F1 | `train.py`, `reports/` |
| 3 | Komponen AI klasik: forward chaining dan Certainty Factor, 8 aturan | `rules.py` |
| 4 | Etika dan keberlanjutan: bias, privasi, risiko salah prediksi, mitigasi, SDGs 16 dan 9 | bagian "Etika dan keterbatasan" |
| 5 | Aplikasi sederhana (Streamlit) | `app.py` |

## Struktur repositori

```
data/
  dataset_sms_indonesia_anonim.xlsx   data latih dan uji (anonim)
  data_uji_akademik.xlsx              40 pesan akademik buatan sendiri (hanya untuk pengujian)
models/                               model terlatih (.joblib)
reports/                              hasil evaluasi dan confusion matrix
train.py                              melatih dan mengevaluasi kedua model
rules.py                              forward chaining dan Certainty Factor
evaluasi_akademik.py                  menguji model, aturan, dan gabungan pada pesan akademik
app.py                                aplikasi Streamlit
requirements.txt
```

## Cara Menjalankan

### Yang dibutuhkan
- **Python 3.13** (cek dengan `python --version`). Unduh di https://www.python.org/downloads/ dan centang **"Add python.exe to PATH"** saat memasang.
- **Git** (opsional). Kalau tidak mau memakai Git, gunakan cara unduh ZIP di langkah 1.

### Langkah 1. Unduh proyek
**Cara A (pakai Git):**
```
git clone https://github.com/prasetfarrel77/klasifikasi-pesan-penipuan.git
cd klasifikasi-pesan-penipuan
```
**Cara B (tanpa Git):** buka halaman repositori di GitHub, klik tombol hijau **Code**, pilih **Download ZIP**, lalu ekstrak. Buka folder hasil ekstraknya (yang berisi `app.py` dan `train.py`).

### Langkah 2. Buka terminal di folder proyek
Di Windows: buka folder proyek di File Explorer, klik kolom alamat, ketik `powershell`, lalu tekan Enter. Atau klik kanan di dalam folder lalu pilih **Open in Terminal**.

### Langkah 3. Buat lingkungan virtual dan pasang library
**Windows (PowerShell):**
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
Kalau muncul pesan bahwa skrip tidak boleh dijalankan, ketik dulu `Set-ExecutionPolicy -Scope Process RemoteSigned`, lalu ulangi `.venv\Scripts\activate`.

**Linux atau macOS:**
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Library harus berversi sama dengan `requirements.txt` (terutama `scikit-learn==1.10.0`) agar file model di `models/` dapat dimuat.

### Langkah 4A. Jalankan aplikasi saja (paling cepat)
Model terlatih sudah ada di folder `models/`, jadi tidak perlu melatih ulang:
```
python -m streamlit run app.py
```
Browser akan terbuka di `http://localhost:8501`. Kalau tidak, buka alamat itu secara manual. Lalu:
1. Pilih salah satu contoh pesan (misalnya "Akun diblokir + OTP"), atau tempel pesanmu sendiri.
2. Centang atau hilangkan centang "Pengirim bukan kontak yang saya kenal".
3. Klik **Analisis pesan**.
4. Hasilnya berupa tingkat bahaya, saran tindakan, probabilitas model, Certainty Factor gabungan, dan aturan yang terpicu.

Untuk menghentikan aplikasi, tekan **Ctrl + C** di terminal.

### Langkah 4B. Ulangi eksperimen (opsional)
Jalankan dari folder proyek, berurutan:
```
python train.py               # latih dan evaluasi AdaBoost dan SGD Classifier (hasil di reports/)
python evaluasi_akademik.py   # uji pada 40 pesan akademik: model saja, aturan saja, gabungan
python rules.py               # demo aturan dan Certainty Factor pada beberapa contoh
python uji_batas_fitur.py     # bandingkan kedua model pada batas fitur TF-IDF yang sama
```
`train.py` membutuhkan file `data/dataset_sms_indonesia_anonim.xlsx`. [Pilih salah satu sesuai keputusanmu: *(a)* file itu sudah disertakan di folder `data/`; atau *(b)* dataset publik tidak dibagikan ulang di repositori ini, unduh sendiri dari Kaggle (lihat bagian Dataset), bersihkan dan anonimkan, lalu simpan sebagai `data/dataset_sms_indonesia_anonim.xlsx` dengan sheet bernama `data` dan kolom `teks` dan `label_penipuan`.]

### Masalah yang sering muncul
| Pesan atau gejala | Penyebab dan solusi |
|---|---|
| `streamlit` is not recognized | Jangan ketik `streamlit` langsung. Pakai `python -m streamlit run app.py` |
| `No module named ...` | Lingkungan virtual belum aktif atau library belum terpasang. Ulangi langkah 3 |
| Model tidak bisa dimuat | Versi scikit-learn berbeda. Pasang ulang dengan `pip install -r requirements.txt` |
| Halaman tidak terbuka | Buka `http://localhost:8501` manual, atau jalankan di port lain: `python -m streamlit run app.py --server.port 8502` |
| Banyak peringatan "missing ScriptRunContext" | Aplikasi dijalankan dengan `python app.py`. Gunakan `python -m streamlit run app.py` |

## Pernyataan Penggunaan AI

Proyek ini dikerjakan dengan bantuan alat AI generatif, yaitu Claude (Anthropic)  dan ChatGPT (OpenAI), sesuai ketentuan dosen pengampu. AI dipakai untuk  menyusun draf teks penjelasan berdasarkan Arahan dari Penyusun, mengusulkan eksperimen tambahan tentang batas fitur TF-IDF (uji_batas_fitur.py, yang dijalankan sendiri oleh penulis), membuat diagram dan gambar hasil dari angka penulis, membantu memberi saran untuk poster dan slide, serta memeriksa kecocokan angka di naskah dengan repositori dan membantu menulis atau memperbaiki bagian kode, Pemilihan topik, pengumpulan dan anonimisasi data, penyusunan 40 pesan uji akademik, penentuan delapan aturan dan nilai CF, serta seluruh eksperimen dikerjakan sendiri oleh penulis, yang telah meninjau dan memverifikasi seluruh keluaran AI dan bertanggung jawab penuh atas isi proyek ini


```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python train.py                       # latih dan evaluasi model
python rules.py                       # demo aturan dan CF pada 5 contoh
python evaluasi_akademik.py           # uji pada pesan akademik
python -m streamlit run app.py        # jalankan aplikasi
```

File model di `models/` dilatih dengan scikit-learn 1.10.0. Gunakan versi yang sama (lihat `requirements.txt`) agar model dapat dimuat.

## Dataset

- **Sumber:** dataset SMS spam berbahasa Indonesia di Kaggle (`agtbaskara/dataset_sms_spam_v2`), 1.143 SMS dalam tiga kategori: normal, penipuan, promo. Lisensinya belum diverifikasi.
- **Pembersihan:** file gabungan awal memuat SMS bahasa Inggris dan baris yang kolomnya bergeser karena tanda koma. Hanya SMS bahasa Indonesia yang dipakai, baris rusak dibuang, sehingga tersisa **1.118 pesan** (567 normal, 239 promo, 312 penipuan).
- **Label:** `label_penipuan` = 1 untuk kategori penipuan, 0 untuk normal dan promo.
- **Anonimisasi:** nomor telepon, angka 10 digit atau lebih, email, PIN BB, dan NIM diganti `[NOMOR]`, `[EMAIL]`, `[PIN]`, `[NIM]`. Nama kontak di dalam pesan tidak diubah.
- **Data uji akademik:** 40 pesan sintetis (20 penipuan, 20 normal) bergaya mahasiswa, dibuat berdasarkan pola penipuan yang didokumentasikan sumber publik. Alasan: dataset publik bergaya lama (promo, undian, judi) dan pesan asli mengandung data pribadi. Data ini hanya untuk pengujian, bukan untuk melatih model.

## Hasil model (data uji 224 pesan, kelas penipuan)

| Model | Akurasi | Presisi | Recall | F1 | F1 validasi silang 5-fold |
|---|---|---|---|---|---|
| AdaBoost | 0,955 | 0,949 | 0,889 | 0,918 | 0,900 ± 0,055 |
| SGD Classifier | 0,973 | 0,938 | 0,968 | 0,953 | 0,955 ± 0,035 |

Confusion matrix (baris = sebenarnya, kolom = prediksi): AdaBoost `[[158, 3], [7, 56]]`, SGD Classifier `[[157, 4], [2, 61]]`.
Gambar ada di folder `reports/`. SGD Classifier dipakai di aplikasi karena recall-nya lebih tinggi (penipuan yang lolos lebih sedikit).

## Aturan (forward chaining dan Certainty Factor)

| Aturan | Kondisi | CF |
|---|---|---|
| R1 | Meminta OTP atau kode verifikasi | 0,90 |
| R2 | Meminta data pribadi (NIM, password, KTP, PIN) | 0,85 |
| R3 | Meminta transfer atau biaya administrasi | 0,85 |
| R4 | Menjanjikan hadiah, beasiswa, atau penghasilan | 0,70 |
| R5 | Memuat tautan pendek atau tidak dikenal | 0,70 |
| R6 | Mengaku instansi dari pengirim tidak dikenal | 0,60 |
| R7 | Bernada mendesak atau mengancam | 0,50 |
| R8 | Probabilitas model >= 0,8 | 0,80 |

CF aturan yang terpicu digabung dengan rumus `CF = CF1 + CF2 x (1 - CF1)`. Tingkat bahaya: CF >= 0,8 Bahaya tinggi, 0,5 sampai 0,8 Waspada, di bawah 0,5 Relatif aman. Nilai CF ditetapkan peneliti berdasarkan pola penipuan yang didokumentasikan, bukan dikalibrasi dari data.

## Etika dan keterbatasan

- **Privasi:** data publik mengandung nomor telepon dan identitas dalam pesan. Data yang diunggah sudah dianonimkan secara otomatis, tetapi nama kontak masih mungkin tersisa. Pengguna aplikasi diminta tidak memasukkan data pribadi sensitif.
- **Bias dan data lama:** dataset publik bergaya promo, undian, dan judi, dan berumur beberapa tahun. Model mengenali modus lama dengan baik tetapi lebih lemah pada modus akademik yang baru. Aturan berbasis kata kunci menutup sebagian celah ini.
- **Kesalahan aturan:** aturan membaca kata kunci tanpa memahami konteks, sehingga pesan peringatan resmi yang menyebut "OTP" atau pesan kampus yang menyebut "segera" dapat salah ditandai.
- **Risiko salah prediksi:** penipuan yang lolos (false negative) lebih berbahaya daripada pesan normal yang salah ditandai, sehingga recall diprioritaskan.
- **Mitigasi:** keluaran dua lapis (model dan aturan) beserta penjelasan aturan yang terpicu, saran verifikasi lewat kanal resmi, dan peringatan bahwa hasil bukan keputusan akhir.
- **SDGs:** 16 (institusi yang kuat dan perdamaian) dan 9 (inovasi dan infrastruktur).
