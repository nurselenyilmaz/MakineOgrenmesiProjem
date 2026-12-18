# -*- coding: utf-8 -*-
"""
PARÇA 5 (YENİ): Ablasyon Çalışması + SHAP & LIME Açıklanabilir Yapay Zeka (XAI)
---------------------------------------------------------------------------------
Ödev İsterleri:
- Madde 3: Ablasyon Çalışması
    1) Öznitelik Grubu Ablasyonu (Sadece Zaman vs. Sadece Frekans vs. Tam 190 Özellik)
    2) YSA Mimari Ablasyonu ((32,) vs (64,) vs (64, 32) vs (128, 64, 32))
- Madde 4: SHAP Analizi ve LIME Analizi
    1) Global SHAP Özet Grafiği (En etkili EEG kanalları ve bantları)
    2) LIME Yerel Nedensellik Analizi (Örnek Sağlıklı & Şizofreni hastaları için)
"""

import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from lime.lime_tabular import LimeTabularExplainer

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
from sklearn.exceptions import ConvergenceWarning

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

BACKEND_DIZIN = os.path.dirname(os.path.abspath(__file__))
PROJE_DIZIN = os.path.dirname(BACKEND_DIZIN)
CIKTI_DIZIN = os.path.join(PROJE_DIZIN, "outputs")
CSV_YOLU = os.path.join(CIKTI_DIZIN, "eeg_ozellikleri.csv")


def ysa_120_epoch_egit(X_tr, y_tr, gizli_katman=(64, 32)):
    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr)
    clf = MLPClassifier(
        hidden_layer_sizes=gizli_katman, activation="relu", solver="adam",
        learning_rate_init=0.003, max_iter=1, warm_start=True, random_state=42
    )
    for _ in range(120):
        clf.fit(X_tr_s, y_tr)
    return Pipeline([("scaler", sc), ("clf", clf)])


def ablasyon_calismasi_yap(df, prefix="", cikti_dizini=CIKTI_DIZIN):
    """
    Madde 3: Öznitelik Grubu ve YSA Mimari Ablasyon Çalışmasını çalıştırır.
    (Hem ön-seçim 190 özellikte hem öznitelik seçimi sonrasında yeniden kullanılabilir.)
    """
    ozellik_sutunlari = [c for c in df.columns if c not in ("subject_id", "label")]
    zaman_tipleri = ("_mean", "_std", "_rms", "_skew", "_kurt")
    frekans_tipleri = ("_delta", "_theta", "_alpha", "_beta", "_gamma")

    zaman_cols = [c for c in ozellik_sutunlari if c.endswith(zaman_tipleri)]
    frekans_cols = [c for c in ozellik_sutunlari if c.endswith(frekans_tipleri)]

    gruplar = {
        f"Sadece Zaman Alanı ({len(zaman_cols)} özellik)": zaman_cols,
        f"Sadece Frekans Alanı ({len(frekans_cols)} özellik)": frekans_cols,
        f"Tam Özellik Seti ({len(ozellik_sutunlari)} özellik)": ozellik_sutunlari,
    }

    y = df["label"].to_numpy()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    kayitlar = []

    print("\n--- [1/2] ÖZNİTELİK GRUBU ABLASYONU ---")
    for grup_adi, cols in gruplar.items():
        if not cols:
            continue
        X_sub = df[cols].to_numpy()
        X_tr, X_te, y_tr, y_te = train_test_split(X_sub, y, test_size=0.20, random_state=42, stratify=y)

        modeller = {
            "Lojistik Regresyon": Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))]),
            "SVM": Pipeline([("sc", StandardScaler()), ("clf", SVC(kernel="rbf", C=10.0, probability=True, random_state=42))]),
            "Rastgele Orman": Pipeline([("sc", StandardScaler()), ("clf", RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42))]),
            "Gradient Boosting": Pipeline([("sc", StandardScaler()), ("clf", GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42))]),
        }

        for m_ad, m_pipe in modeller.items():
            m_pipe.fit(X_tr, y_tr)
            ho_acc = accuracy_score(y_te, m_pipe.predict(X_te)) * 100
            ho_f1 = f1_score(y_te, m_pipe.predict(X_te)) * 100

            cv_acc = []
            for tr_i, va_i in skf.split(X_sub, y):
                p_cv = Pipeline([("sc", StandardScaler()), ("clf", m_pipe.named_steps["clf"].__class__(**m_pipe.named_steps["clf"].get_params()))])
                p_cv.fit(X_sub[tr_i], y[tr_i])
                cv_acc.append(accuracy_score(y[va_i], p_cv.predict(X_sub[va_i])) * 100)

            kayitlar.append({
                "Ablasyon Türü": "Öznitelik Grubu",
                "Konfigürasyon": grup_adi,
                "Model": m_ad,
                "Hold-out Doğruluk (%)": round(ho_acc, 2),
                "Hold-out F1 (%)": round(ho_f1, 2),
                "5-Kat CV Doğruluk (%)": round(np.mean(cv_acc), 2)
            })

        # YSA
        ysa_pipe = ysa_120_epoch_egit(X_tr, y_tr, (64, 32))
        ho_acc_y = accuracy_score(y_te, ysa_pipe.predict(X_te)) * 100
        ho_f1_y = f1_score(y_te, ysa_pipe.predict(X_te)) * 100
        cv_acc_y = []
        for tr_i, va_i in skf.split(X_sub, y):
            p_y = Pipeline([("sc", StandardScaler()), ("clf", MLPClassifier(hidden_layer_sizes=(64, 32), learning_rate_init=0.003, max_iter=120, n_iter_no_change=200, random_state=42))])
            p_y.fit(X_sub[tr_i], y[tr_i])
            cv_acc_y.append(accuracy_score(y[va_i], p_y.predict(X_sub[va_i])) * 100)

        kayitlar.append({
            "Ablasyon Türü": "Öznitelik Grubu",
            "Konfigürasyon": grup_adi,
            "Model": "YSA (MLP)",
            "Hold-out Doğruluk (%)": round(ho_acc_y, 2),
            "Hold-out F1 (%)": round(ho_f1_y, 2),
            "5-Kat CV Doğruluk (%)": round(np.mean(cv_acc_y), 2)
        })

    print("--- [2/2] YSA MİMARİ (KATMAN) ABLASYONU ---")
    X_full = df[ozellik_sutunlari].to_numpy()
    X_tr_f, X_te_f, y_tr_f, y_te_f = train_test_split(X_full, y, test_size=0.20, random_state=42, stratify=y)
    mimariler = [(32,), (64,), (64, 32), (128, 64, 32)]
    for mimari in mimariler:
        ysa_m = ysa_120_epoch_egit(X_tr_f, y_tr_f, mimari)
        ho_acc = accuracy_score(y_te_f, ysa_m.predict(X_te_f)) * 100
        ho_f1 = f1_score(y_te_f, ysa_m.predict(X_te_f)) * 100

        cv_acc = []
        for tr_i, va_i in skf.split(X_full, y):
            p_m = Pipeline([("sc", StandardScaler()), ("clf", MLPClassifier(hidden_layer_sizes=mimari, learning_rate_init=0.003, max_iter=120, n_iter_no_change=200, random_state=42))])
            p_m.fit(X_full[tr_i], y[tr_i])
            cv_acc.append(accuracy_score(y[va_i], p_m.predict(X_full[va_i])) * 100)

        kayitlar.append({
            "Ablasyon Türü": "YSA Mimarisi",
            "Konfigürasyon": f"Gizli Katman: {mimari}",
            "Model": "YSA (MLP)",
            "Hold-out Doğruluk (%)": round(ho_acc, 2),
            "Hold-out F1 (%)": round(ho_f1, 2),
            "5-Kat CV Doğruluk (%)": round(np.mean(cv_acc), 2)
        })

    ablasyon_df = pd.DataFrame(kayitlar)
    csv_cikti = os.path.join(cikti_dizini, f"{prefix}ablasyon_calismasi.csv")
    ablasyon_df.to_csv(csv_cikti, index=False, encoding="utf-8-sig")
    print(ablasyon_df.to_string(index=False))

    # Görselleştirme: Öznitelik Grubu Ablasyonu ve YSA Mimari Ablasyonu
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    df_feat = ablasyon_df[ablasyon_df["Ablasyon Türü"] == "Öznitelik Grubu"]
    pivot_feat = df_feat.pivot(index="Model", columns="Konfigürasyon", values="Hold-out Doğruluk (%)")
    pivot_feat.plot(kind="bar", ax=axes[0], colormap="viridis", edgecolor="black", alpha=0.88)
    axes[0].set_title("Öznitelik Grubu Ablasyonu (Hold-out %)", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Doğruluk (%)")
    axes[0].set_ylim(0, 105)
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)
    axes[0].legend(fontsize=8, loc="lower right")

    df_arch = ablasyon_df[ablasyon_df["Ablasyon Türü"] == "YSA Mimarisi"]
    axes[1].bar(df_arch["Konfigürasyon"], df_arch["Hold-out Doğruluk (%)"], color="#2563EB", alpha=0.85, label="Hold-out (%)")
    axes[1].plot(df_arch["Konfigürasyon"], df_arch["5-Kat CV Doğruluk (%)"], color="#DC2626", marker="o", lw=2.2, label="5-Kat CV (%)")
    axes[1].set_title("YSA Katman Mimarisi Ablasyonu", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Doğruluk (%)")
    axes[1].set_ylim(0, 105)
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(cikti_dizini, f"{prefix}ablasyon_calismasi.png"), dpi=300)
    plt.close()
    print(f"-> Ablasyon çıktıları kaydedildi: {csv_cikti}")
    return ablasyon_df


def shap_ve_lime_analizi_yap(pipeline, X_train, X_test, y_test, feature_names, prefix="", cikti_dizini=CIKTI_DIZIN):
    """
    Madde 4: SHAP (Global + Önem) ve LIME (Yerel) Açıklanabilirlik Analizlerini üretir.
    """
    print("\n--- [1/2] SHAP ANALİZİ HESAPLANIYOR ---")
    # Arka plan özeti (KernelExplainer hızı için 15 küme merkezi)
    arka_plan = shap.kmeans(X_train, 15)
    tahmin_fonk = lambda x: pipeline.predict_proba(x)[:, 1]
    explainer = shap.KernelExplainer(tahmin_fonk, arka_plan)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        shap_values = explainer.shap_values(X_test, nsamples=100, silent=True)

    # 1) Global SHAP Summary Dot Plot
    plt.figure(figsize=(10, 6.5))
    shap.summary_plot(shap_values, X_test, feature_names=feature_names, max_display=15, show=False)
    plt.title("SHAP Global Öznitelik Etki Analizi (Sınıf: Şizofreni)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(cikti_dizini, f"{prefix}shap_ozet_grafigi.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # 2) Global SHAP Bar Plot (Ortalama Mutlak SHAP Değeri)
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    top_idx = np.argsort(mean_abs_shap)[-15:]
    plt.figure(figsize=(9, 6))
    plt.barh([feature_names[i] for i in top_idx], mean_abs_shap[top_idx], color="#7C3AED", alpha=0.88)
    plt.xlabel("Ortalama |SHAP Değeri| (Model Çıktısına Etki Büyüklüğü)")
    plt.title("SHAP En Önemli 15 EEG Özniteliği", fontsize=12, fontweight="bold")
    plt.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(cikti_dizini, f"{prefix}shap_onem_grafigi.png"), dpi=300)
    plt.close()
    print(f"-> SHAP grafikleri kaydedildi: {prefix}shap_ozet_grafigi.png & {prefix}shap_onem_grafigi.png")

    print("\n--- [2/2] LIME ANALİZİ HESAPLANIYOR ---")
    lime_explainer = LimeTabularExplainer(
        training_data=X_train,
        feature_names=feature_names,
        class_names=["Hasta Değil", "Şizofreni"],
        mode="classification",
        random_state=42
    )

    preds = pipeline.predict(X_test)
    # Doğru tahmin edilen 1 Sağlıklı ve 1 Şizofreni örneği seç
    saglikli_idx = next((i for i in range(len(y_test)) if y_test[i] == 0 and preds[i] == 0), 0)
    sz_idx = next((i for i in range(len(y_test)) if y_test[i] == 1 and preds[i] == 1), 0)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    for ax, idx, baslik in [
        (axes[0], saglikli_idx, f"LIME Yerel Açıklama - Sağlıklı Örnek (Test #{saglikli_idx+1})"),
        (axes[1], sz_idx, f"LIME Yerel Açıklama - Şizofreni Örneği (Test #{sz_idx+1})")
    ]:
        exp = lime_explainer.explain_instance(X_test[idx], pipeline.predict_proba, num_features=10)
        elemanlar = exp.as_list()
        etiketler = [e[0] for e in elemanlar][::-1]
        degerler = [e[1] for e in elemanlar][::-1]
        renkler = ["#DC2626" if v > 0 else "#059669" for v in degerler]

        ax.barh(etiketler, degerler, color=renkler, alpha=0.88)
        ax.axvline(0, color="black", linewidth=0.9)
        ax.set_title(baslik, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Katkı (Kırmızı: Şizofreni lehine | Yeşil: Sağlıklı lehine)")
        ax.grid(axis="x", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(os.path.join(cikti_dizini, f"{prefix}lime_analizi.png"), dpi=300)
    plt.close()
    print(f"-> LIME grafiği kaydedildi: {prefix}lime_analizi.png")


def main():
    print("=" * 70)
    print(" ABLASYON ÇALIŞMASI + SHAP & LIME ANALİZLERİ BAŞLIYOR (190 ÖZELLİK)")
    print("=" * 70)

    df = pd.read_csv(CSV_YOLU)
    ablasyon_calismasi_yap(df, prefix="", cikti_dizini=CIKTI_DIZIN)

    paket = joblib.load(os.path.join(CIKTI_DIZIN, "en_iyi_model.joblib"))
    pipeline = paket["pipeline"]
    feature_names = paket["feature_names"]
    X = df.drop(columns=["subject_id", "label"]).to_numpy()
    y = df["label"].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    shap_ve_lime_analizi_yap(pipeline, X_train, X_test, y_test, feature_names, prefix="", cikti_dizini=CIKTI_DIZIN)
    print("\nTEBRİKLER! Madde 3 (Ablasyon) ve Madde 4 (SHAP & LIME) tamamlandı.")


if __name__ == "__main__":
    main()
