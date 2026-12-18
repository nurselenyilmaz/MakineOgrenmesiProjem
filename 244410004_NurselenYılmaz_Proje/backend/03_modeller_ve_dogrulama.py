# -*- coding: utf-8 -*-
"""
PARÇA 3: 5 Sınıflandırıcı + 2 Topluluk Modeli ve Doğrulama Yöntemleri
---------------------------------------------------------------------
Amaç:
1. 'outputs/eeg_ozellikleri.csv' tablosunu okumak,
2. Veri Sızıntısı (Data Leakage) olmadan Pipeline kurmak (StandardScaler + Model),
3. 5 Tekil Sınıflandırıcı + 2 Topluluk Öğrenmesi modelini:
   a) Dışarıda Tutma (Hold-out %80 Eğitim - %20 Test)
   b) 5-Kat Çapraz Doğrulama (Stratified 5-Fold CV)
   yöntemleriyle değerlendirmek,
4. Doğruluk, Duyarlılık (Sensitivity), Özgüllük (Specificity) ve F1-Skoru
   sonuçlarını tablo halinde sunmak ve kaydetmek.
"""

import os
import warnings
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, recall_score, f1_score, confusion_matrix
from sklearn.exceptions import ConvergenceWarning

# 5 Tekil Sınıflandırıcı
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier

# 2 Topluluk Öğrenmesi (Ensemble Learning) Yaklaşımı
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

# Uyarıları konsolu kirletmemesi için gizleyelim
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# Klasör yolları
BACKEND_DIZIN = os.path.dirname(os.path.abspath(__file__))
PROJE_DIZIN = os.path.dirname(BACKEND_DIZIN)
CIKTI_DIZIN = os.path.join(PROJE_DIZIN, "outputs")
CSV_YOLU = os.path.join(CIKTI_DIZIN, "eeg_ozellikleri.csv")


def metrikleri_hesapla(y_gercek, y_tahmin):
    """
    Karışıklık matrisinden (TN, FP, FN, TP) 4 temel başarı metriğini hesaplar.
    """
    dogruluk = accuracy_score(y_gercek, y_tahmin)
    duyarlilik = recall_score(y_gercek, y_tahmin)  # Sensitivity = TP / (TP + FN)
    f1 = f1_score(y_gercek, y_tahmin)

    cm = confusion_matrix(y_gercek, y_tahmin)
    tn, fp, fn, tp = cm.ravel()
    ozgulluk = tn / (tn + fp) if (tn + fp) > 0 else 0.0  # Specificity = TN / (TN + FP)

    return dogruluk, duyarlilik, ozgulluk, f1


def modelleri_olustur():
    """
    Veri sızıntısını önlemek için her modeli:
    1) StandardScaler (ölçekleme - sadece eğitim verisinden öğrenir)
    2) Sınıflandırıcı Model
    şeklinde Pipeline içine alır.
    """
    modeller = {
        # --- 5 TEKİL SINIFLANDIRICI ---
        "1. Lojistik Regresyon": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42))
        ]),
        "2. Destek Vektör Makinesi (SVM)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=10.0, probability=True, random_state=42))
        ]),
        "3. k-En Yakın Komşu (k-NN)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=5))
        ]),
        "4. Karar Ağacı (Decision Tree)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", DecisionTreeClassifier(max_depth=5, random_state=42))
        ]),
        "5. Yapay Sinir Ağları (YSA)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(hidden_layer_sizes=(64, 32), learning_rate_init=0.003, max_iter=120, n_iter_no_change=200, random_state=42))
        ]),
        # --- 2 TOPLULUK ÖĞRENMESİ (ENSEMBLE) YAKLAŞIMI ---
        "6. Rastgele Orman (Bagging Topluluk)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42))
        ]),
        "7. Gradient Boosting (Boosting Topluluk)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42))
        ]),
    }
    return modeller


def deneyleri_calistir():
    if not os.path.exists(CSV_YOLU):
        raise FileNotFoundError(f"'{CSV_YOLU}' bulunamadı! Önce 02_ozellik_cikarimi.py çalıştırılmalıdır.")

    df = pd.read_csv(CSV_YOLU)
    X = df.drop(columns=["subject_id", "label"]).values
    y = df["label"].values

    print(f"Veri yüklendi -> X boyutu: {X.shape}, y boyutu: {y.shape}")

    # A) DIŞARIDA TUTMA (HOLD-OUT: %80 Eğitim, %20 Test)
    # stratify=y -> Eğitim ve testte sağlıklı/hasta oranını eşit korur!
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # B) 5-KAT ÇAPRAZ DOĞRULAMA (STRATIFIED 5-FOLD CV)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    modeller = modelleri_olustur()
    sonuclar = []

    for model_adi, pipeline in modeller.items():
        # --- 1. Hold-out Eğitimi ve Testi ---
        if model_adi == "5. Yapay Sinir Ağları (YSA)":
            # Parça 4'teki 120 Epoch warm_start döngüsüyle birebir aynı YSA eğitimi
            sc_ysa = StandardScaler()
            X_tr_sc = sc_ysa.fit_transform(X_train)
            X_te_sc = sc_ysa.transform(X_test)
            ysa_loop = MLPClassifier(
                hidden_layer_sizes=(64, 32), activation="relu", solver="adam",
                learning_rate_init=0.003, max_iter=1, warm_start=True, random_state=42
            )
            for _ in range(120):
                ysa_loop.fit(X_tr_sc, y_train)
            y_pred_holdout = ysa_loop.predict(X_te_sc)
        else:
            pipeline.fit(X_train, y_train)
            y_pred_holdout = pipeline.predict(X_test)
        acc, sens, spec, f1 = metrikleri_hesapla(y_test, y_pred_holdout)

        sonuclar.append({
            "Model": model_adi,
            "Doğrulama": "Hold-out (%80-%20)",
            "Doğruluk": round(acc * 100, 2),
            "Duyarlılık": round(sens * 100, 2),
            "Özgüllük": round(spec * 100, 2),
            "F1-Skoru": round(f1 * 100, 2)
        })

        # --- 2. 5-Kat Çapraz Doğrulama ---
        cv_acc, cv_sens, cv_spec, cv_f1 = [], [], [], []
        for train_idx, val_idx in skf.split(X, y):
            X_tr_kat, X_val_kat = X[train_idx], X[val_idx]
            y_tr_kat, y_val_kat = y[train_idx], y[val_idx]

            # Her katman için taze bir pipeline eğitilir (Data Leakage olmaz!)
            kat_modeli = modelleri_olustur()[model_adi]
            kat_modeli.fit(X_tr_kat, y_tr_kat)
            y_pred_kat = kat_modeli.predict(X_val_kat)

            a, s, sp, f = metrikleri_hesapla(y_val_kat, y_pred_kat)
            cv_acc.append(a)
            cv_sens.append(s)
            cv_spec.append(sp)
            cv_f1.append(f)

        sonuclar.append({
            "Model": model_adi,
            "Doğrulama": "5-Kat Çapraz Doğr.",
            "Doğruluk": round(np.mean(cv_acc) * 100, 2),
            "Duyarlılık": round(np.mean(cv_sens) * 100, 2),
            "Özgüllük": round(np.mean(cv_spec) * 100, 2),
            "F1-Skoru": round(np.mean(cv_f1) * 100, 2)
        })

    sonuc_df = pd.DataFrame(sonuclar)

    print("\n" + "=" * 88)
    print(" TÜM MODELLERİN KARŞILAŞTIRMALI PERFORMANS TABLOSU (%)")
    print("=" * 88)
    print(sonuc_df.to_string(index=False))

    cikti_csv = os.path.join(CIKTI_DIZIN, "model_performans_tablosu.csv")
    sonuc_df.to_csv(cikti_csv, index=False, encoding="utf-8-sig")
    print(f"\nTablo kaydedildi: {cikti_csv}")


if __name__ == "__main__":
    deneyleri_calistir()
