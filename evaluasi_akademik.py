"""Menguji sistem (model, aturan, dan gabungan) pada pesan akademik buatan sendiri."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from rules import MODEL_PATH, ekstrak_fakta, forward_chaining

ROOT = Path(__file__).resolve().parent
PENGIRIM_TIDAK_DIKENAL = True      # skenario terburuk: semua pesan dari pengirim tidak dikenal

df = pd.read_excel(ROOT / "data" / "data_uji_akademik.xlsx", sheet_name="data_uji")
model = joblib.load(MODEL_PATH)

hasil = []
for _, baris in df.iterrows():
    teks = baris["teks"]
    prob = float(model.predict_proba([teks.lower()])[0, 1])
    fakta = ekstrak_fakta(teks, prob, PENGIRIM_TIDAK_DIKENAL)
    _, cf_aturan = forward_chaining(fakta - {"model_yakin_penipuan"})   # hanya R1-R7
    _, cf_gabung = forward_chaining(fakta)                              # R1-R8 (termasuk model)
    hasil.append({"teks": teks, "asli": int(baris["label_penipuan"]), "kategori": baris["kategori"],
                "prob_model": round(prob, 3), "cf_aturan": round(cf_aturan, 3),
                "cf_gabungan": round(cf_gabung, 3)})
h = pd.DataFrame(hasil)
h["pred_model"] = (h["prob_model"] >= 0.5).astype(int)
for batas in (0.5, 0.8):
    h[f"pred_aturan_{batas}"] = (h["cf_aturan"] >= batas).astype(int)
    h[f"pred_gabungan_{batas}"] = (h["cf_gabungan"] >= batas).astype(int)
h.to_csv(ROOT / "reports" / "hasil_uji_akademik.csv", index=False)


def ringkas(nama, kolom):
    tn, fp, fn, tp = confusion_matrix(h["asli"], h[kolom]).ravel()
    return {"metode": nama, "TP": tp, "FN": fn, "FP": fp, "TN": tn,
            "presisi": round(precision_score(h["asli"], h[kolom]), 3),
            "recall": round(recall_score(h["asli"], h[kolom]), 3),
            "f1": round(f1_score(h["asli"], h[kolom]), 3)}


print(f"Data uji akademik: {len(h)} pesan ({h['asli'].sum()} penipuan, {(h['asli'] == 0).sum()} normal)")
for batas, ket in ((0.5, "Waspada ke atas"), (0.8, "Bahaya tinggi saja")):
    print(f"\n--- Batas CF >= {batas} ({ket}) ---")
    tabel = [ringkas("Model saja (prob >= 0,5)", "pred_model"),
            ringkas("Aturan saja (R1-R7)", f"pred_aturan_{batas}"),
            ringkas("Gabungan (R1-R8)", f"pred_gabungan_{batas}")]
    print(pd.DataFrame(tabel).to_string(index=False))

for nama, kolom in (("Model saja", "pred_model"), ("Gabungan, batas 0,8", "pred_gabungan_0.8")):
    salah = h[h["asli"] != h[kolom]]
    print(f"\nPesan yang salah ({nama}): {len(salah)}")
    for _, s in salah.iterrows():
        jenis = "penipuan lolos" if s["asli"] == 1 else "normal salah ditandai"
        print(f"  [{jenis}] {s['teks'][:80]}")
