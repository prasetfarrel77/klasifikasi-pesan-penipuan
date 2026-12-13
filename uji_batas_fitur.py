import pandas as pd
from sklearn.ensemble import AdaBoostClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline

df = pd.read_excel("data/dataset_sms_indonesia_anonim.xlsx", sheet_name="data")
X, y = df["teks"].str.lower(), df["label_penipuan"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
cv = StratifiedKFold(5, shuffle=True, random_state=42)

for mf in (5000, None):
    for nama, clf in (("AdaBoost", AdaBoostClassifier(n_estimators=200, random_state=42)),
                    ("SGD", SGDClassifier(loss="log_loss", class_weight="balanced", random_state=42))):
        m = make_pipeline(TfidfVectorizer(max_features=mf, ngram_range=(1, 2)), clf).fit(Xtr, ytr)
        p = m.predict(Xte)
        f = cross_val_score(m, Xtr, ytr, cv=cv, scoring="f1")
        print(nama, mf, round(accuracy_score(yte, p), 3), round(precision_score(yte, p), 3),
            round(recall_score(yte, p), 3), round(f1_score(yte, p), 3),
            f"{f.mean():.3f} ± {f.std():.3f}")