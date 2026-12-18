# -*- coding: utf-8 -*-
"""
PARÇA 6 (YENİ): Öznitelik Seçimi (RFE) ve Sonrasında [1-4] Tüm İşlemler
--------------------------------------------------------------------------
Ödev İsteri (Madde 5):
"Öznitelik seçimi ve sonrasında [1-4] arası işlemlerin gerçekleştirimi"

Yöntem:
- Recursive Feature Elimination (RFE - Lojistik Regresyon tabanlı) ile
  190 öznitelikten en bilgilendirici 60 öznitelik seçilir.
- Veri sızıntısını (Data Leakage) önlemek için:
  * Hold-out deneylerinde RFE yalnızca eğitim kümesine (X_train) uygulanır.
  * 5-Kat Çapraz Doğrulamada RFE her katın kendi Pipeline'ı içinde çalışır.
- Seçim sonrası [1] Modeller + Hold-out/CV + YSA 120 Epoch + CM + Tablo + ROC,
  [2] McNemar, [3] Ablasyon, [4] SHAP & LIME analizlerinin tamamı
  'outputs/ozellik_secimi_sonrasi/' klasörüne kaydedilir.
"""

import os
import warnings
import importlib.util
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import RFE
from sklearn.metrics import (
    accuracy_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
)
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
FS_CIKTI_DIZIN = os.path.join(CIKTI_DIZIN, "ozellik_secimi_sonrasi")
os.makedirs(FS_CIKTI_DIZIN, exist_ok=True)

CSV_YOLU = os.path.join(CIKTI_DIZIN, "eeg_ozellikleri.csv")

# 05_ablasyon_ve_xai.py içindeki yardımcı fonksiyonları yeniden kullanalım (kod tekrarı yok)
spec = importlib.util.spec_from_file_location("xai_mod", os.path.join(BACKEND_DIZIN, "05_ablasyon_ve_xai.py"))
xai_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(xai_mod)
ablasyon_calismasi_yap = xai_mod.ablasyon_calismasi_yap
shap_ve_lime_analizi_yap = xai_mod.shap_ve_lime_analizi_yap


def metrikleri_hesapla(y_gercek, y_tahmin):
    acc = accuracy_score(y_gercek, y_tahmin)
    sens = recall_score(y_gercek, y_tahmin)
    f1 = f1_score(y_gercek, y_tahmin)
    tn, fp, fn, tp = confusion_matrix(y_gercek, y_tahmin).ravel()
    spec_val = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return acc, sens, spec_val, f1


def temel_modeller():
    return {
        "1. Lojistik Regresyon": LogisticRegression(max_iter=1000, random_state=42),
        "2. SVM": SVC(kernel="rbf", C=10.0, probability=True, random_state=42),
        "3. k-NN": KNeighborsClassifier(n_neighbors=5),
        "4. Karar Ağacı": DecisionTreeClassifier(max_depth=5, random_state=42),
        "5. YSA (MLP)": MLPClassifier(hidden_layer_sizes=(64, 32), learning_rate_init=0.003, max_iter=120, n_iter_no_change=200, random_state=42),
        "6. Rastgele Orman (Bagging)": RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42),
        "7. Gradient Boosting (Boosting)": GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42),
    }


def main():
    print("=" * 75)
    print(" MADDE 5: ÖZNİTELİK SEÇİMİ (RFE-60) VE SONRASINDA [1-4] İŞLEMLERİ")
    print("=" * 75)

    df = pd.read_csv(CSV_YOLU)
    tum_sutunlar = [c for c in df.columns if c not in ("subject_id", "label")]
    X = df[tum_sutunlar].to_numpy()
    y = df["label"].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # =========================================================================
    # ADIM A: ÖZNİTELİK SEÇİMİ (SADECE X_train ÜZERİNDEN - SIZINTISIZ)
    # =========================================================================
    print("[0/5] RFE ile 190 öznitelikten en iyi 60 öznitelik seçiliyor (yalnızca X_train)...")
    rfe_scaler = StandardScaler()
    X_train_sc_full = rfe_scaler.fit_transform(X_train)
    rfe = RFE(LogisticRegression(max_iter=1000, random_state=42), n_features_to_select=60, step=15)
    rfe.fit(X_train_sc_full, y_train)

    secili_maske = rfe.support_
    secili_sutunlar = [col for col, keep in zip(tum_sutunlar, secili_maske) if keep]
    pd.DataFrame({"Secilen_Oznitelik": secili_sutunlar}).to_csv(
        os.path.join(FS_CIKTI_DIZIN, "secilen_60_ozellik.csv"), index=False, encoding="utf-8-sig"
    )
    print(f"-> Seçilen özellik sayısı: {len(secili_sutunlar)} (İlk 5: {secili_sutunlar[:5]})")

    X_train_fs = X_train[:, secili_maske]
    X_test_fs = X_test[:, secili_maske]

    # =========================================================================
    # [1a] YSA EPOCH >= 100 EĞİTİM VE KAYIP GRAFİĞİ (SEÇİM SONRASI)
    # =========================================================================
    print("[1/5] Öznitelik seçimi sonrası YSA 120 Epoch eğitiliyor...")
    ysa_sc = StandardScaler()
    X_tr_y = ysa_sc.fit_transform(X_train_fs)
    X_te_y = ysa_sc.transform(X_test_fs)

    epochs = 120
    ysa_clf = MLPClassifier(
        hidden_layer_sizes=(64, 32), activation="relu", solver="adam",
        learning_rate_init=0.003, max_iter=1, warm_start=True, random_state=42
    )
    kayip, tr_acc, te_acc = [], [], []
    for _ in range(epochs):
        ysa_clf.fit(X_tr_y, y_train)
        kayip.append(ysa_clf.loss_)
        tr_acc.append(accuracy_score(y_train, ysa_clf.predict(X_tr_y)))
        te_acc.append(accuracy_score(y_test, ysa_clf.predict(X_te_y)))

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(range(1, epochs + 1), kayip, color="#DC2626", lw=2, label="Eğitim Kaybı (Loss)")
    plt.title("Öznitelik Seçimi Sonrası YSA Kayıp Grafiği (120 Epoch)", fontsize=11, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Kayıp (Log-Loss)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(range(1, epochs + 1), tr_acc, color="#2563EB", lw=2, label="Eğitim Doğruluğu")
    plt.plot(range(1, epochs + 1), te_acc, color="#D97706", lw=2, linestyle="--", label="Test Doğruluğu")
    plt.title("Öznitelik Seçimi Sonrası YSA Doğruluk Grafiği", fontsize=11, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Doğruluk")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FS_CIKTI_DIZIN, "fs_ysa_egitim_ve_kayip_grafikleri.png"), dpi=300)
    plt.close()

    # =========================================================================
    # [1b, 1c, 1d] HOLD-OUT & 5-KAT CV (PIPELINE İÇİNDE RFE İLE SIFIR SIZINTI)
    # =========================================================================
    print("[2/5] 7 model için Hold-out ve 5-Kat Çapraz Doğrulama çalıştırılıyor...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    sonuclar = []
    tahminler = {}
    olasiliklar = {}
    cm_sozluk = {}
    holdout_pipelines = {}

    for ad, clf_obj in temel_modeller().items():
        # --- Hold-out (60 seçilmiş özellik üzerinde) ---
        if ad == "5. YSA (MLP)":
            pipe_ho = Pipeline([("scaler", ysa_sc), ("clf", ysa_clf)])
        else:
            pipe_ho = Pipeline([("scaler", StandardScaler()), ("clf", clf_obj)])
            pipe_ho.fit(X_train_fs, y_train)

        holdout_pipelines[ad] = pipe_ho
        y_pred_ho = pipe_ho.predict(X_test_fs)
        y_prob_ho = pipe_ho.predict_proba(X_test_fs)[:, 1]
        tahminler[ad] = y_pred_ho
        olasiliklar[ad] = y_prob_ho
        cm_sozluk[ad] = confusion_matrix(y_test, y_pred_ho)

        acc, sens, spec_v, f1 = metrikleri_hesapla(y_test, y_pred_ho)
        sonuclar.append({
            "Model": ad, "Doğrulama": "Hold-out (%80-%20)",
            "Doğruluk": round(acc * 100, 2), "Duyarlılık": round(sens * 100, 2),
            "Özgüllük": round(spec_v * 100, 2), "F1-Skoru": round(f1 * 100, 2)
        })

        # --- 5-Kat CV (Her katta sıfırdan RFE seçimi - zero leakage!) ---
        cv_acc, cv_sens, cv_spec, cv_f1 = [], [], [], []
        for tr_i, va_i in skf.split(X, y):
            clf_cv = temel_modeller()[ad]
            pipe_cv = Pipeline([
                ("scaler", StandardScaler()),
                ("rfe", RFE(LogisticRegression(max_iter=1000, random_state=42), n_features_to_select=60, step=15)),
                ("clf", clf_cv)
            ])
            pipe_cv.fit(X[tr_i], y[tr_i])
            yp_cv = pipe_cv.predict(X[va_i])
            a, s, sp, f = metrikleri_hesapla(y[va_i], yp_cv)
            cv_acc.append(a); cv_sens.append(s); cv_spec.append(sp); cv_f1.append(f)

        sonuclar.append({
            "Model": ad, "Doğrulama": "5-Kat Çapraz Doğr.",
            "Doğruluk": round(np.mean(cv_acc) * 100, 2), "Duyarlılık": round(np.mean(cv_sens) * 100, 2),
            "Özgüllük": round(np.mean(cv_spec) * 100, 2), "F1-Skoru": round(np.mean(cv_f1) * 100, 2)
        })

    sonuc_df = pd.DataFrame(sonuclar)
    print("\n=== ÖZNİTELİK SEÇİMİ SONRASI MODEL PERFORMANS TABLOSU (%) ===")
    print(sonuc_df.to_string(index=False))
    sonuc_df.to_csv(os.path.join(FS_CIKTI_DIZIN, "fs_model_performans_tablosu.csv"), index=False, encoding="utf-8-sig")

    # Karışıklık Matrisleri
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    axes = axes.flatten()
    for idx, (ad, cm) in enumerate(cm_sozluk.items()):
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Greens", cbar=False, ax=axes[idx],
            xticklabels=["Sağlıklı", "Şizofreni"], yticklabels=["Sağlıklı", "Şizofreni"],
            annot_kws={"size": 13, "weight": "bold"}
        )
        axes[idx].set_title(ad, fontsize=11, fontweight="bold")
        axes[idx].set_xlabel("Tahmin Edilen")
        axes[idx].set_ylabel("Gerçek Değer")
    axes[-1].axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(FS_CIKTI_DIZIN, "fs_karisiklik_matrisleri.png"), dpi=300)
    plt.close()

    # ROC Eğrileri
    plt.figure(figsize=(10, 7))
    for ad, y_prob in olasiliklar.items():
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        plt.plot(fpr, tpr, lw=2, label=f"{ad} (AUC = {auc(fpr, tpr):.3f})")
    plt.plot([0, 1], [0, 1], color="gray", lw=1.5, linestyle="--", label="Rastgele (0.500)")
    plt.xlabel("Yanlış Pozitif Oranı (FPR)")
    plt.ylabel("Doğru Pozitif Oranı (TPR)")
    plt.title("Öznitelik Seçimi Sonrası ROC Eğrileri", fontsize=13, fontweight="bold")
    plt.legend(loc="lower right", fontsize=9)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(FS_CIKTI_DIZIN, "fs_roc_egrileri.png"), dpi=300)
    plt.close()

    # =========================================================================
    # [2] MCNEMAR TESTİ (SEÇİM SONRASI)
    # =========================================================================
    print("[3/5] Öznitelik seçimi sonrası McNemar testi hesaplanıyor...")
    adlar = list(tahminler.keys())
    n = len(adlar)
    mc_df = pd.DataFrame(index=adlar, columns=adlar, dtype=float)
    for i in range(n):
        for j in range(n):
            if i == j:
                mc_df.iloc[i, j] = 1.0
            else:
                m1 = (tahminler[adlar[i]] == y_test)
                m2 = (tahminler[adlar[j]] == y_test)
                tab = [[np.sum(m1 & m2), np.sum(m1 & (~m2))], [np.sum((~m1) & m2), np.sum((~m1) & (~m2))]]
                mc_df.iloc[i, j] = mcnemar(tab, exact=True).pvalue
    mc_df.to_csv(os.path.join(FS_CIKTI_DIZIN, "fs_mcnemar_testi_sonuclari.csv"), encoding="utf-8-sig")

    plt.figure(figsize=(9, 7))
    sns.heatmap(mc_df, annot=True, fmt=".3f", cmap="YlGnBu",
                xticklabels=[f"M{i+1}" for i in range(n)], yticklabels=adlar)
    plt.title("Öznitelik Seçimi Sonrası McNemar p-Değerleri", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(FS_CIKTI_DIZIN, "fs_mcnemar_isi_haritasi.png"), dpi=300)
    plt.close()

    # =========================================================================
    # [3 & 4] ABLASYON + SHAP & LIME (SEÇİLMİŞ 60 ÖZELLİK ÜZERİNDE)
    # =========================================================================
    print("[4/5] Öznitelik seçimi sonrası Ablasyon Çalışması yapılıyor...")
    df_fs = df[["subject_id"] + secili_sutunlar + ["label"]].copy()
    ablasyon_calismasi_yap(df_fs, prefix="fs_", cikti_dizini=FS_CIKTI_DIZIN)

    # En iyi post-FS modeli seç
    ho_rows = sonuc_df[sonuc_df["Doğrulama"] == "Hold-out (%80-%20)"].sort_values(
        by=["Doğruluk", "F1-Skoru"], ascending=False
    )
    en_iyi_ad = ho_rows.iloc[0]["Model"]
    en_iyi_pipe = holdout_pipelines[en_iyi_ad]

    print(f"[5/5] Seçim sonrası en iyi model ({en_iyi_ad}) için SHAP & LIME hesaplanıyor...")
    shap_ve_lime_analizi_yap(
        en_iyi_pipe, X_train_fs, X_test_fs, y_test, secili_sutunlar,
        prefix="fs_", cikti_dizini=FS_CIKTI_DIZIN
    )

    # Seçim sonrası en iyi tam pipeline (190 özellik alır -> rfe maske veya Pipeline)
    tam_pipeline_fs = Pipeline([
        ("rfe_mask", Pipeline([("scaler", rfe_scaler), ("rfe", rfe)])),
        ("clf", en_iyi_pipe.named_steps["clf"])
    ])
    joblib.dump({
        "model_name": f"{en_iyi_ad} (RFE-60)",
        "pipeline": tam_pipeline_fs,
        "selected_features": secili_sutunlar,
        "feature_names": tum_sutunlar,
    }, os.path.join(FS_CIKTI_DIZIN, "en_iyi_model_fs.joblib"))

    print("\n" + "=" * 75)
    print(f" MADDE 5 TAMAMLANDI! Seçim Sonrası En İyi Model: {en_iyi_ad}")
    print(f" Tüm çıktılar: {FS_CIKTI_DIZIN}")
    print("=" * 75)


if __name__ == "__main__":
    main()
