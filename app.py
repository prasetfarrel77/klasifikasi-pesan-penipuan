"""Aplikasi sederhana: Filter Pesan Penipuan (model machine learning + forward chaining + CF)."""
import pandas as pd
import streamlit as st

from rules import analisis

st.set_page_config(page_title="Filter Pesan Penipuan", page_icon="🛡️")

st.title("🛡️ Filter Pesan Penipuan")
st.write(
    "Tempel pesan SMS atau WhatsApp yang mencurigakan. Sistem menggabungkan **model machine learning** "
    "(SGD Classifier) dan **aturan IF-THEN dengan Certainty Factor** untuk menilai tingkat bahayanya."
)

CONTOH = {
    "(tulis sendiri)": "",
    "Beasiswa palsu": "Selamat Anda terpilih menerima beasiswa Rp5.000.000. Transfer biaya admin Rp250.000 ke rekening 1234 hari ini juga",
    "Akun diblokir + OTP": "Akun SIAKAD Anda akan diblokir 1 jam lagi. Verifikasi di bit.ly/xyz dan kirim kode OTP",
    "Pengumuman kuliah": "Perkuliahan Basis Data hari ini pindah ke ruang 204 pukul 10.00",
}
pilihan = st.selectbox("Pilih contoh (opsional)", list(CONTOH.keys()))
teks = st.text_area("Pesan yang ingin dicek", value=CONTOH[pilihan], height=150)
tidak_dikenal = st.checkbox("Pengirim bukan kontak yang saya kenal", value=True)

if st.button("Analisis pesan", type="primary"):
    if not teks.strip():
        st.warning("Tulis atau tempel pesan dulu.")
    else:
        hasil = analisis(teks, pengirim_tidak_dikenal=tidak_dikenal)

        if hasil["tingkat"] == "BAHAYA TINGGI":
            st.error(f"🚨 {hasil['tingkat']}")
        elif hasil["tingkat"] == "WASPADA":
            st.warning(f"⚠️ {hasil['tingkat']}")
        else:
            st.success(f"✅ {hasil['tingkat']}")
        st.write("**Saran:**", hasil["saran"])

        kol1, kol2 = st.columns(2)
        kol1.metric("Probabilitas penipuan (model)", f"{hasil['probabilitas_model']:.1%}")
        kol2.metric("Certainty Factor gabungan", f"{hasil['cf_total']:.2f}")

        st.subheader("Aturan yang terpicu")
        if hasil["aturan_terpicu"]:
            tabel = pd.DataFrame(hasil["aturan_terpicu"], columns=["Aturan", "Keterangan", "CF"])
            st.dataframe(tabel, hide_index=True, width="stretch")
        else:
            st.write("Tidak ada aturan yang terpicu.")

        with st.expander("Fakta yang terdeteksi"):
            st.write(", ".join(hasil["fakta"]) if hasil["fakta"] else "Tidak ada.")

st.caption(
    "Hasil ini hanya peringatan dini, bukan keputusan akhir. Jangan memasukkan data pribadi yang sensitif. "
    "Sistem bisa salah, misalnya pada pesan baru atau pesan berisi peringatan keamanan."
)
