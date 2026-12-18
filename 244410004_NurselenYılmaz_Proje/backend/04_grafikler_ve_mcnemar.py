# -*- coding: utf-8 -*-
"""
PARÇA 4: YSA (Epoch >= 100) Grafikleri, Karışıklık Matrisi, ROC, McNemar ve Model Kaydı
---------------------------------------------------------------------------------------
Bu script ödevin deneysel analiz görsellerini ve istatistiksel testlerini üretir:
1. Yapay Sinir Ağları (YSA) için 120 Epoch boyunca Eğitim/Test Doğruluk ve Kayıp Grafikleri
2. 7 Modelin (5 Sınıflandırıcı + 2 Topluluk) Karışıklık Matrisleri (Confusion Matrices)
3. Alıcı-İşlem Karakteristiği (ROC) Eğrileri ve AUC Puanları
4. McNemar İstatistiksel Anlamlılık Testi Matrisi ve Isı Haritası
5. En başarılı modelin PyQt6 arayüzü için 'outputs/en_iyi_model.joblib' olarak kaydedilmesi
"""

import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, roc_curve, auc
from sklearn.exceptions import ConvergenceWarning

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from statsmodels.stats.contingency_tables import mcnemar

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

BACKEND_DIZIN = os.path.dirname(os.path.abspath(__file__))
PROJE_DIZIN = os.path.dirname(BACKEND_DIZIN)
CIKTI_DIZIN = os.path.join(PROJE_DIZIN, "outputs")
CSV_YOLU = os.path.join(CIKTI_DIZIN, "eeg_ozellikleri.csv")


def main():
    df = pd.read_csv(CSV_YOLU)
    X = df.drop(columns=["subject_id", "label"]).values
    y = df["label"].values

    # Parça 3 ile birebir aynı Hold-out bölünmesi (random_state=42, stratify=y)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # =========================================================================
    # 1. YAPAY SİNİR AĞLARI (YSA) - EPOCH >= 100 EĞİTİM VE KAYIP GRAFİKLERİ
    # =========================================================================
    print("[1/5] YSA 120 Epoch boyunca eğitiliyor ve kayıp/doğruluk grafiği çiziliyor...")
    # Veri sızıntısı olmaması için ölçekleyiciyi SADECE eğitim verisine fit ediyoruz
    ysa_scaler = StandardScaler()
    X_train_sc = ysa_scaler.fit_transform(X_train)
    X_test_sc = ysa_scaler.transform(X_test)

    epochs = 120  # Ödev şartı: Epoch >= 100
    ysa_clf = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        learning_rate_init=0.003,
        max_iter=1,       # Her döngüde 1 epoch ilerle
        warm_start=True,  # Ağırlıkları sıfırlamadan eğitime devam et
        random_state=42
    )

    kayip_listesi = []
    egitim_acc_listesi = []
    test_acc_listesi = []

    for epoch in range(1, epochs + 1):
        ysa_clf.fit(X_train_sc, y_train)
        kayip_listesi.append(ysa_clf.loss_)
        egitim_acc_listesi.append(accuracy_score(y_train, ysa_clf.predict(X_train_sc)))
        test_acc_listesi.append(accuracy_score(y_test, ysa_clf.predict(X_test_sc)))

    # Grafiği çiz ve kaydet
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(range(1, epochs + 1), kayip_listesi, color="#DC2626", lw=2, label="Eğitim Kaybı (Loss)")
    plt.title("YSA Eğitim Kayıp Grafiği (120 Epoch)", fontsize=12, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Kayıp (Log-Loss)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(range(1, epochs + 1), egitim_acc_listesi, color="#2563EB", lw=2, label="Eğitim Doğruluğu")
    plt.plot(range(1, epochs + 1), test_acc_listesi, color="#D97706", lw=2, linestyle="--", label="Test Doğruluğu")
    plt.title("YSA Eğitim ve Test Doğruluğu (120 Epoch)", fontsize=12, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Doğruluk (Accuracy)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(CIKTI_DIZIN, "ysa_egitim_ve_kayip_grafikleri.png"), dpi=300)
    plt.show()

    # =========================================================================
    # 2. TÜM 7 MODELİ PIPELINE İLE EĞİT VE TAHMİNLERİ TOPLA
    # =========================================================================
    print("[2/5] 7 model (5 Sınıflandırıcı + 2 Topluluk) eğitiliyor...")
    modeller = {
        "1. Lojistik Regresyon": Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))]),
        "2. SVM": Pipeline([("scaler", StandardScaler()), ("clf", SVC(kernel="rbf", C=10.0, probability=True, random_state=42))]),
        "3. k-NN": Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=5))]),
        "4. Karar Ağacı": Pipeline([("scaler", StandardScaler()), ("clf", DecisionTreeClassifier(max_depth=5, random_state=42))]),
        "5. YSA (MLP)": Pipeline([("scaler", ysa_scaler), ("clf", ysa_clf)]),
        "6. Rastgele Orman (Bagging)": Pipeline([("scaler", StandardScaler()), ("clf", RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42))]),
        "7. Gradient Boosting (Boosting)": Pipeline([("scaler", StandardScaler()), ("clf", GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42))]),
    }

    tahminler = {}
    olasiliklar = {}
    cm_sozluk = {}
    performans_ozeti = []

    for ad, pipe in modeller.items():
        if ad != "5. YSA (MLP)":
            pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        tahminler[ad] = y_pred
        olasiliklar[ad] = y_prob
        cm_sozluk[ad] = confusion_matrix(y_test, y_pred)

        performans_ozeti.append({
            "Model": ad,
            "Dogruluk": accuracy_score(y_test, y_pred),
            "F1": f1_score(y_test, y_pred)
        })

    # =========================================================================
    # 3. KARIŞIKLIK MATRİSLERİ (CONFUSION MATRICES)
    # =========================================================================
    print("[3/5] Karışıklık matrisleri çiziliyor...")
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    axes = axes.flatten()

    for idx, (ad, cm) in enumerate(cm_sozluk.items()):
        ax = axes[idx]
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
            xticklabels=["Sağlıklı", "Şizofreni"],
            yticklabels=["Sağlıklı", "Şizofreni"],
            annot_kws={"size": 13, "weight": "bold"}
        )
        ax.set_title(ad, fontsize=11, fontweight="bold")
        ax.set_xlabel("Tahmin Edilen")
        ax.set_ylabel("Gerçek Değer")

    axes[-1].axis("off")  # 8. boş kutuyu gizle
    plt.tight_layout()
    plt.savefig(os.path.join(CIKTI_DIZIN, "karisiklik_matrisleri.png"), dpi=300)
    plt.show()

    # =========================================================================
    # 4. ALICI-İŞLEM KARAKTERİSTİĞİ (ROC EĞRİLERİ VE AUC)
    # =========================================================================
    print("[4/5] ROC eğrileri ve AUC puanları hesaplanıyor...")
    plt.figure(figsize=(10, 7))
    for ad, y_prob in olasiliklar.items():
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f"{ad} (AUC = {roc_auc:.3f})")

    plt.plot([0, 1], [0, 1], color="gray", lw=1.5, linestyle="--", label="Rastgele Tahmin (0.500)")
    plt.xlim([-0.02, 1.02])
    plt.ylim([-0.02, 1.05])
    plt.xlabel("Yanlış Pozitif Oranı (1 - Özgüllük / FPR)")
    plt.ylabel("Doğru Pozitif Oranı (Duyarlılık / TPR)")
    plt.title("Alıcı-İşlem Karakteristiği (ROC) Eğrileri", fontsize=13, fontweight="bold")
    plt.legend(loc="lower right", fontsize=9)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(CIKTI_DIZIN, "roc_egrileri.png"), dpi=300)
    plt.show()

    # =========================================================================
    # 5. MCNEMAR İSTATİSTİKSEL ANLAMLILIK TESTİ
    # =========================================================================
    print("[5/5] McNemar testi hesaplanıyor...")
    model_adlari = list(tahminler.keys())
    n = len(model_adlari)
    mcnemar_df = pd.DataFrame(index=model_adlari, columns=model_adlari, dtype=float)

    for i in range(n):
        for j in range(n):
            if i == j:
                mcnemar_df.iloc[i, j] = 1.0
            else:
                m1_dogru = (tahminler[model_adlari[i]] == y_test)
                m2_dogru = (tahminler[model_adlari[j]] == y_test)

                n00 = np.sum(m1_dogru & m2_dogru)        # İkisi de doğru
                n01 = np.sum(m1_dogru & (~m2_dogru))     # M1 doğru, M2 yanlış
                n10 = np.sum((~m1_dogru) & m2_dogru)     # M1 yanlış, M2 doğru
                n11 = np.sum((~m1_dogru) & (~m2_dogru))  # İkisi de yanlış

                # Küçük örneklem için exact=True (Kesin Binom Testi)
                sonuc = mcnemar([[n00, n01], [n10, n11]], exact=True)
                mcnemar_df.iloc[i, j] = sonuc.pvalue

    print("\n--- McNemar Testi p-Değerleri (p < 0.05 ise anlamlı fark vardır) ---")
    print(mcnemar_df.round(4).to_string())
    mcnemar_df.to_csv(os.path.join(CIKTI_DIZIN, "mcnemar_testi_sonuclari.csv"), encoding="utf-8-sig")

    plt.figure(figsize=(9, 7))
    sns.heatmap(
        mcnemar_df, annot=True, fmt=".3f", cmap="YlGnBu",
        xticklabels=[f"M{i+1}" for i in range(n)],
        yticklabels=model_adlari
    )
    plt.title("Modeller Arası McNemar Testi p-Değerleri", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(CIKTI_DIZIN, "mcnemar_isi_haritasi.png"), dpi=300)
    plt.show()

    # =========================================================================
    # 6. EN İYİ MODELİ FRONT-END (PyQt6) İÇİN KAYDET
    # =========================================================================
    en_iyi = sorted(performans_ozeti, key=lambda x: (x["Dogruluk"], x["F1"]), reverse=True)[0]
    en_iyi_ad = en_iyi["Model"]
    en_iyi_pipeline = modeller[en_iyi_ad]

    paket = {
        "model_name": en_iyi_ad,
        "pipeline": en_iyi_pipeline,
        "feature_names": list(df.drop(columns=["subject_id", "label"]).columns),
        "X_train": X_train,
        "y_train": y_train,
    }
    model_yolu = os.path.join(CIKTI_DIZIN, "en_iyi_model.joblib")
    joblib.dump(paket, model_yolu)

    print("\n" + "=" * 65)
    print(f" EN İYİ MODEL SEÇİLDİ VE KAYDEDİLDİ: {en_iyi_ad}")
    print(f" Hold-out Doğruluk: %{en_iyi['Dogruluk']*100:.2f} | F1: %{en_iyi['F1']*100:.2f}")
    print(f" Dosya: {model_yolu}")
    print("=" * 65)


if __name__ == "__main__":
    main()
