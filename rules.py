"""Sistem pakar sederhana: forward chaining + Certainty Factor (CF) untuk pesan penipuan.

Alur:
1. Pesan dibaca -> fakta (misal: minta_otp) dari kata kunci.
2. Fakta + probabilitas model machine learning -> aturan R1-R8 dicek (forward chaining).
3. CF aturan yang terpicu digabung: CF = CF1 + CF2 x (1 - CF1)
4. CF gabungan -> tingkat bahaya (R9-R11) -> saran tindakan.
"""
import re
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "model_sgd_classifier.joblib"

# --- 1. Pendeteksi fakta dari teks ------------------------------------------
POLA_FAKTA = {
    "minta_otp": r"\botp\b|kode verifikasi|kode rahasia",
    "minta_data_pribadi": r"password|kata sandi|\bpin\b|\bnim\b|\bktp\b|cvv|nomor kartu|selfie",
    "minta_transfer": r"transfer|biaya admin|biaya administrasi|rekening|setor|top ?up|bayar dulu",
    "iming_iming": r"hadiah|undian|pemenang|selamat anda|beasiswa|anda menang|komisi|bonus|gaji \w+ juta",
    "tautan_mencurigakan": r"bit\.ly|tinyurl|cutt\.ly|s\.id|wa\.me|https?://|www\.|\.apk",
    "mengaku_instansi": r"\bbank\b|\bbri\b|\bbni\b|\bbca\b|mandiri|telkomsel|kampus|siakad|universitas|dikti|bpjs|\bojk\b",
    "nada_mendesak": r"segera|diblokir|dibekukan|ditutup|1x24|24 jam|\d+ jam lagi|\d+ menit lagi|batas waktu|hari ini juga|sekarang juga",
}


def ekstrak_fakta(teks, probabilitas_model, pengirim_tidak_dikenal=True):
    teks = teks.lower()
    fakta = {nama for nama, pola in POLA_FAKTA.items() if re.search(pola, teks)}
    if pengirim_tidak_dikenal:
        fakta.add("pengirim_tidak_dikenal")
    if probabilitas_model >= 0.8:
        fakta.add("model_yakin_penipuan")
    return fakta


# --- 2. Basis aturan: (id, syarat (semua harus ada), keterangan, CF) --------------
ATURAN = [
    ("R1", {"minta_otp"}, "Meminta OTP atau kode verifikasi", 0.90),
    ("R2", {"minta_data_pribadi"}, "Meminta data pribadi (NIM, password, KTP, PIN)", 0.85),
    ("R3", {"minta_transfer"}, "Meminta transfer atau biaya administrasi", 0.85),
    ("R4", {"iming_iming"}, "Menjanjikan hadiah, beasiswa, atau penghasilan", 0.70),
    ("R5", {"tautan_mencurigakan"}, "Memuat tautan pendek atau tidak dikenal", 0.70),
    ("R6", {"mengaku_instansi", "pengirim_tidak_dikenal"}, "Mengaku instansi dari pengirim tidak dikenal", 0.60),
    ("R7", {"nada_mendesak"}, "Bernada mendesak atau mengancam", 0.50),
    ("R8", {"model_yakin_penipuan"}, "Model machine learning yakin (probabilitas >= 0,8)", 0.80),
]

TINGKAT = [  # (batas bawah CF, nama, saran)
    (0.80, "BAHAYA TINGGI", "Jangan klik tautan, jangan kirim kode atau uang. Blokir dan laporkan pengirim."),
    (0.50, "WASPADA", "Verifikasi dulu lewat kanal resmi kampus atau instansi sebelum merespons."),
    (0.00, "RELATIF AMAN", "Tidak ada indikasi kuat, tetap berhati-hati dengan tautan dan permintaan data."),
]


def gabung_cf(cf_lama, cf_baru):
    """Rumus CF gabungan untuk dua bukti yang sama-sama mendukung."""
    return cf_lama + cf_baru * (1 - cf_lama)


def forward_chaining(fakta):
    """Putaran 1: cek semua aturan R1-R8 terhadap fakta yang ada."""
    terpicu, cf_total = [], 0.0
    for id_aturan, syarat, ket, cf in ATURAN:
        if syarat <= fakta:                 # semua syarat ada di fakta
            terpicu.append((id_aturan, ket, cf))
            cf_total = gabung_cf(cf_total, cf)
    return terpicu, cf_total


def tingkat_bahaya(cf_total):
    """Putaran 2: dari CF gabungan ke tingkat bahaya dan saran (R9-R11)."""
    for batas, nama, saran in TINGKAT:
        if cf_total >= batas:
            return nama, saran


_model = None


def analisis(teks, pengirim_tidak_dikenal=True):
    """Fungsi utama: dipanggil oleh aplikasi."""
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    prob = float(_model.predict_proba([teks.lower()])[0, 1])
    fakta = ekstrak_fakta(teks, prob, pengirim_tidak_dikenal)
    terpicu, cf_total = forward_chaining(fakta)
    tingkat, saran = tingkat_bahaya(cf_total)
    return {"probabilitas_model": prob, "fakta": sorted(fakta), "aturan_terpicu": terpicu,
            "cf_total": cf_total, "tingkat": tingkat, "saran": saran}


if __name__ == "__main__":
    contoh = [
        "Selamat Anda terpilih menerima beasiswa Rp5.000.000. Transfer biaya admin Rp250.000 ke rekening 1234 hari ini juga",
        "Akun SIAKAD Anda akan diblokir 1 jam lagi. Verifikasi di bit.ly/xyz dan kirim kode OTP",
        "Perkuliahan Basis Data hari ini pindah ke ruang 204 pukul 10.00",
        "Pembayaran UKT dilakukan lewat portal resmi kampus sebelum 15 Januari",
        "Pengumuman beasiswa dapat dilihat di portal resmi. Jangan berikan kode OTP kepada siapa pun.",
    ]
    for t in contoh:
        h = analisis(t)
        print("\nPesan   :", t)
        print(f"Model   : probabilitas penipuan = {h['probabilitas_model']:.3f}")
        for i, k, c in h["aturan_terpicu"]:
            print(f"  {i} ({c:.2f}) {k}")
        print(f"CF total: {h['cf_total']:.3f} -> {h['tingkat']}")
        print("Saran   :", h["saran"])