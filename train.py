"""Melatih dan mengevaluasi dua model deteksi pesan penipuan (AdaBoost vs SGD Classifier)."""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")                      # simpan gambar tanpa membuka jendela
import matplotlib.pyplot as plt
import pandas as pd
import sklearn
from sklearn.ensemble import AdaBoostClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                            classification_report, confusion_matrix,
                            f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "dataset_sms_indonesia_anonim.xlsx"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)
SEED = 42

# 1. Baca data -------------------------------------------------------------
df = pd.read_excel(DATA, sheet_name="data")
X = df["teks"].str.lower()
y = df["label_penipuan"]          # 1 = penipuan, 0 = normal atau promo
print(f"Jumlah data: {len(df)} | penipuan: {y.sum()} | bukan penipuan: {(y == 0).sum()}")

# 2. Bagi data latih (80%) dan uji (20%), proporsi penipuan dijaga sama --------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)
print(f"Data latih: {len(X_train)} | data uji: {len(X_test)}")

# 3. Dua model: TF-IDF + algoritma --------------------------------------------
models = {
    "AdaBoost": make_pipeline(
        TfidfVectorizer(max_features=5000, ngram_range=(1, 2)),
        AdaBoostClassifier(n_estimators=200, random_state=SEED)),
    "SGD Classifier": make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2)),
        SGDClassifier(loss="log_loss", class_weight="balanced", random_state=SEED)),
}

# 4. Latih, evaluasi, simpan ------------------------------------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
rows = []
for nama, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    print(f"\n===== {nama} =====")
    print("Confusion matrix (baris = sebenarnya, kolom = prediksi):")
    print(confusion_matrix(y_test, pred))
    print(classification_report(y_test, pred, target_names=["bukan penipuan", "penipuan"], digits=3))

    cv_f1 = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1")
    print(f"F1 validasi silang 5-fold: {cv_f1.mean():.3f} (+/- {cv_f1.std():.3f})")

    rows.append({
        "model": nama,
        "akurasi": round(accuracy_score(y_test, pred), 3),
        "presisi": round(precision_score(y_test, pred), 3),
        "recall": round(recall_score(y_test, pred), 3),
        "f1": round(f1_score(y_test, pred), 3),
        "f1_cv5_rata2": round(cv_f1.mean(), 3),
        "f1_cv5_std": round(cv_f1.std(), 3),
    })

    kode = nama.lower().replace(" ", "_")
    joblib.dump(model, MODEL_DIR / f"model_{kode}.joblib")
    ConfusionMatrixDisplay.from_predictions(
        y_test, pred, display_labels=["bukan penipuan", "penipuan"], cmap="Blues")
    plt.title(f"Confusion matrix - {nama}")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / f"confusion_matrix_{kode}.png", dpi=200)
    plt.close()

hasil = pd.DataFrame(rows)
hasil.to_csv(REPORT_DIR / "hasil_evaluasi.csv", index=False)
print("\nRingkasan (kelas penipuan, data uji):")
print(hasil.to_string(index=False))
print(f"\nscikit-learn versi {sklearn.__version__}")