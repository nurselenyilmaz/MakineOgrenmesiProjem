# -*- coding: utf-8 -*-
"""
PARÇA 5 (GÜNCELLENMİŞ): Front-End Karar Destek Sistemi (PyQt6)
----------------------------------------------------------------
Ödev İsterleri (II. Kullanıcı Arayüzü):
1. Masaüstü tabanlı en iyi modelin koşturulduğu kullanıcı dostu ekran ile
   predict_proba ve predict ile sonuç gösterimi (Örnek: %88 olasılıkla Hasta değil.)
2. Modelin tahmininin yorumlanmasını ve bir yazı alanında (Text Area) raporunu sunan
   ve PDF üretme özelliği olan bir AI raporu:
   - Girdi 1: Modelin Tahmini (predict + predict_proba)
   - Girdi 2: Nedensellik Analizi (LIME yerel XAI + referans grup karşılaştırması)
   Bu iki girdi AI Rapor Üretici modülüne verilerek klinik & teknik yorum raporu üretilir.
"""

import sys
import os
import importlib.util
import csv
from datetime import datetime
import joblib
import h5py
import numpy as np
import requests
from lime.lime_tabular import LimeTabularExplainer

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QWidget, QFileDialog,
    QMessageBox, QProgressBar, QFrame, QTextEdit, QLineEdit,
    QTabWidget, QComboBox, QTableWidget, QTableWidgetItem,
    QHeaderView, QScrollArea
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont, QTextDocument, QPageSize, QPixmap
from PyQt6.QtPrintSupport import QPrinter

# =========================================================================
# 1. Klasör Yolları ve Back-End Fonksiyonu İçe Aktarma
# =========================================================================
FRONTEND_DIZIN = os.path.dirname(os.path.abspath(__file__))
PROJE_DIZIN = os.path.dirname(FRONTEND_DIZIN)
BACKEND_DIZIN = os.path.join(PROJE_DIZIN, "backend")
CIKTI_DIZIN = os.path.join(PROJE_DIZIN, "outputs")

ozellik_modul_yolu = os.path.join(BACKEND_DIZIN, "02_ozellik_cikarimi.py")
spec = importlib.util.spec_from_file_location("ozellik_modulu", ozellik_modul_yolu)
ozellik_modulu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ozellik_modulu)
sinyalden_ozellik_cikar = ozellik_modulu.sinyalden_ozellik_cikar

# 10-20 Uluslararası Elektrot Haritası (Nedensellik yorumu için)
KANAL_HARITASI = {
    1: "Fp1 (Sol Alın)", 2: "Fp2 (Sağ Alın)", 3: "F7 (Sol Ön Şakak)",
    4: "F3 (Sol Frontal)", 5: "Fz (Orta Frontal)", 6: "F4 (Sağ Frontal)",
    7: "F8 (Sağ Ön Şakak)", 8: "T3 (Sol Şakak)", 9: "C3 (Sol Merkezi)",
    10: "Cz (Orta Merkezi)", 11: "C4 (Sağ Merkezi)", 12: "T4 (Sağ Şakak)",
    13: "T5 (Sol Arka Şakak)", 14: "P3 (Sol Parietal)", 15: "Pz (Orta Parietal)",
    16: "P4 (Sağ Parietal)", 17: "T6 (Sağ Arka Şakak)", 18: "O1 (Sol Oksipital)",
    19: "O2 (Sağ Oksipital)"
}

OZELLIK_ACIKLAMA = {
    "mean": "Ortalama Voltaj",
    "std": "Sinyal Dalgalanma Şiddeti (Std)",
    "rms": "Etkin Sinyal Gücü (RMS)",
    "skew": "Sinyal Çarpıklığı",
    "kurt": "Sinyal Basıklığı (Ani Pikler)",
    "delta": "Delta Dalga Gücü (0.5-4 Hz)",
    "theta": "Theta Dalga Gücü (4-8 Hz)",
    "alpha": "Alpha Dalga Gücü (8-12 Hz)",
    "beta": "Beta Dalga Gücü (12-30 Hz)",
    "gamma": "Gamma Dalga Gücü (30-45 Hz)"
}


def ozellik_adi_yorumla(ozellik_kodu):
    """'ch1_delta' -> 'Fp1 (Sol Alın) - Delta Dalga Gücü (0.5-4 Hz)' çevirisi yapar."""
    try:
        parca = ozellik_kodu.split("_", 1)
        kanal_no = int(parca[0].replace("ch", ""))
        tip = parca[1]
        kanal_txt = KANAL_HARITASI.get(kanal_no, f"Kanal {kanal_no}")
        tip_txt = OZELLIK_ACIKLAMA.get(tip, tip)
        return f"{ozellik_kodu} [{kanal_txt} | {tip_txt}]"
    except Exception:
        return ozellik_kodu


# =========================================================================
# 2. AI Rapor Üretici (Girdi 1: Tahmin + Girdi 2: Nedensellik Analizi)
# =========================================================================
def ai_raporu_olustur(tahmin_girdisi, nedensellik_girdisi, dosya_bilgisi, api_anahtari=""):
    """
    AI Rapor Modülü:
    Girdi 1 -> Modelin tahmini ve sınıf olasılıkları (predict & predict_proba)
    Girdi 2 -> LIME Nedensellik analizi ve biyobelirteç sapmaları

    Eğer kullanıcı isteğe bağlı Gemini API anahtarı girdiyse canlı LLM ile,
    boş bıraktıysa veya çevrimdışıysa dahili Klinik AI Sentez Motoru ile rapor üretir.
    """
    # Opsiyonel Canlı LLM (Gemini) Desteği
    if api_anahtari.strip():
        prompt = (
            "Sen bir nörofizyoloji ve yapay zeka karar destek raporlama asistanısın. "
            "Aşağıdaki 2 girdi verisine dayanarak hekim için profesyonel, Türkçe, anlaşılır, "
            "klinik yorum ve değerlendirme içeren bir karar destek raporu yaz.\n\n"
            f"DOSYA: {dosya_bilgisi}\n"
            f"GİRDİ 1 - MODELİN TAHMİNİ:\n{tahmin_girdisi}\n\n"
            f"GİRDİ 2 - NEDENSELLİK ANALİZİ (LIME XAI):\n{nedensellik_girdisi}\n\n"
            "Not: Tıbbi kararın nihai olarak uzman hekim değerlendirmesi gerektirdiğini belirt."
        )
        try:
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"gemini-2.0-flash:generateContent?key={api_anahtari.strip()}"
            )
            resp = requests.post(
                url,
                json={"contents": [{"parts": [{"text": prompt}]}]},
                timeout=15
            )
            if resp.status_code == 200:
                data = resp.json()
                metin = data["candidates"][0]["content"]["parts"][0]["text"]
                return f"[Harici LLM (Gemini) Tarafından Üretildi]\n\n{metin}"
        except Exception:
            pass  # Bağlantı veya anahtar hatasında yerel AI motoruna güvenli geçiş

    # Dahili Klinik & XAI AI Sentez Motoru (Çevrimdışı / Güvenilir Mod)
    tarih = datetime.now().strftime("%d.%m.%Y %H:%M")
    tahmin_sinif = tahmin_girdisi["tahmin_etiketi"]
    p_saglik = tahmin_girdisi["olasilik_saglikli"]
    p_sz = tahmin_girdisi["olasilik_sz"]
    guven = max(p_saglik, p_sz)

    if guven >= 85.0:
        guven_yorumu = "Yüksek Güven Düzeyi: Model sınıf ayrımında oldukça kararlı bir olasılık dağılımı üretmiştir."
    elif guven >= 65.0:
        guven_yorumu = "Orta Güven Düzeyi: Belirgin bir eğilim mevcuttur ancak ara bölgede kalan sinyaller gözlenmiştir."
    else:
        guven_yorumu = (
            "Sınır / Düşük Güven Düzeyi (%50-%65 bandı): Model kararsız bölgede tahmin üretmiştir! "
            "Tek başına bu sonuca güvenilmemeli, ek klinik muayene mutlaka yapılmalıdır."
        )

    etken_satirlari = []
    sz_lehine_sayac = 0
    saglik_lehine_sayac = 0
    for madde in nedensellik_girdisi["etkenler"]:
        yon = "Şizofreni lehine (+)" if madde["katki"] > 0 else "Sağlıklı lehine (-)"
        if madde["katki"] > 0:
            sz_lehine_sayac += 1
        else:
            saglik_lehine_sayac += 1
        etken_satirlari.append(
            f"  • {madde['aciklama']}\n"
            f"    Hasta Değeri: {madde['hasta_degeri']:.2f} | Sağlıklı Ort.: {madde['saglikli_ort']:.2f} "
            f"| LIME Katkısı: {madde['katki']:+.4f} ({yon})"
        )

    etkenler_blogu = "\n".join(etken_satirlari)

    if tahmin_sinif == 1:
        klinik_yorum = (
            "Hastanın dinlenim durumu (gözler kapalı) EEG kaydında, özellikle yukarıda listelenen beyin "
            "bölgelerindeki frekans bant güçleri ve sinyal genlik dalgalanmaları Şizofreni hasta grubu "
            f"örüntüleriyle yüksek benzerlik göstermektedir ({sz_lehine_sayac} ana etken pozitif yönde katkı vermiştir). "
            "Literatürde şizofreni hastalarında uyanıklık halinde dahi yavaş dalga (Delta/Theta) aktivitesinde artış "
            "ve ön/şakak lob senkronizasyonunda bozulmalar raporlanmaktadır."
        )
    else:
        klinik_yorum = (
            "Hastanın 19 kanallı EEG sinyallerinden çıkarılan zaman ve frekans alanı örüntüleri, "
            f"sağlıklı kontrol grubunun referans profili ile uyumlu bulunmuştur ({saglik_lehine_sayac} ana etken "
            "sağlıklı sınıf lehine ağırlık oluşturmuştur). Patolojik düzeyde yavaş dalga artışı veya belirgin "
            "spektral düzensizlik baskın değildir."
        )

    rapor = (
        f"====================================================================\n"
        f"   EEG TABANLI ŞİZOFRENİ KARAR DESTEK VE NEDENSELLİK RAPORU\n"
        f"====================================================================\n"
        f"Rapor Tarihi   : {tarih}\n"
        f"İncelenen Kayıt: {dosya_bilgisi}\n"
        f"Aktif Model    : {tahmin_girdisi['model_adi']}\n\n"
        f"1. MODEL TAHMİN GİRDİSİ (predict & predict_proba)\n"
        f"--------------------------------------------------------------------\n"
        f"• Karar Sonucu         : {tahmin_girdisi['sonuc_cumlesi']}\n"
        f"• Hasta Değil Olasılığı: %{p_saglik:.1f}\n"
        f"• Şizofreni Olasılığı  : %{p_sz:.1f}\n"
        f"• Güven Değerlendirmesi: {guven_yorumu}\n\n"
        f"2. NEDENSELLİK ANALİZİ GİRDİSİ (LIME Yerel XAI Açıklaması)\n"
        f"--------------------------------------------------------------------\n"
        f"Bu karar üzerinde en belirleyici olan ilk {len(nedensellik_girdisi['etkenler'])} EEG biyobelirteci:\n"
        f"{etkenler_blogu}\n\n"
        f"3. YAPAY ZEKA YORUMU VE KLİNİK DEĞERLENDİRME\n"
        f"--------------------------------------------------------------------\n"
        f"{klinik_yorum}\n\n"
        f"Önerilen Sonraki Adım:\n"
        f"Bu çıktı istatistiksel ve makine öğrenmesi temelli bir karar destek raporudur; "
        f"nihai psikiyatrik tanı mutlaka uzman hekim klinik muayenesi ile doğrulanmalıdır.\n"
        f"===================================================================="
    )
    return rapor


# =========================================================================
# 3. PyQt6 Ana Pencere Sınıfı
# =========================================================================
class SizofreniTeshisEkrani(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Şizofreni Tespit ve AI Raporlama Sistemi")
        self.resize(1180, 720)
        self.setStyleSheet("background-color: #F8FAFC;")

        self.pipeline = None
        self.model_adi = "Yüklenmedi"
        self.feature_names = []
        self.X_train = None
        self.y_train = None
        self.lime_explainer = None
        self.saglikli_ortalamalar = None

        self.eeg_verisi = None
        self.dosya_bilgisi_metni = ""
        self.son_tahmin_girdisi = None
        self.son_nedensellik_girdisi = None

        self.modeli_yukle()
        self.arayuzu_olustur()

    def modeli_yukle(self):
        model_yolu = os.path.join(CIKTI_DIZIN, "en_iyi_model.joblib")
        if not os.path.exists(model_yolu):
            QMessageBox.warning(
                self,
                "Model Bulunamadı",
                f"'{model_yolu}' bulunamadı.\nLütfen önce Back-End'deki '04_grafikler_ve_mcnemar.py' dosyasını çalıştırın."
            )
            return

        paket = joblib.load(model_yolu)
        ham_ad = paket["model_name"]
        self.model_adi = ham_ad.split(". ", 1)[-1] if ". " in ham_ad else ham_ad
        self.pipeline = paket["pipeline"]
        self.feature_names = paket.get("feature_names", [])
        self.X_train = paket.get("X_train", None)
        self.y_train = paket.get("y_train", None)

        if self.X_train is not None and self.feature_names:
            self.lime_explainer = LimeTabularExplainer(
                training_data=self.X_train,
                feature_names=self.feature_names,
                class_names=["Hasta Değil", "Şizofreni"],
                mode="classification",
                random_state=42
            )
            if self.y_train is not None:
                self.saglikli_ortalamalar = np.mean(self.X_train[self.y_train == 0], axis=0)

    def arayuzu_olustur(self):
        ana_kapsayici = QVBoxLayout()
        ana_kapsayici.setSpacing(12)
        ana_kapsayici.setContentsMargins(22, 16, 22, 16)

        # Üst Başlık
        lbl_baslik = QLabel("EEG TABANLI ŞİZOFRENİ TESPİT VE AÇIKLANABİLİR AI RAPOR SİSTEMİ")
        lbl_baslik.setFont(QFont("Segoe UI", 15, QFont.Weight.Bold))
        lbl_baslik.setStyleSheet("color: #1E3A8A;")
        lbl_baslik.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ana_kapsayici.addWidget(lbl_baslik)

        lbl_model = QLabel(f"Aktif Model: {self.model_adi}  |  19 Kanal EEG + LIME Nedensellik Analizi")
        lbl_model.setFont(QFont("Segoe UI", 10))
        lbl_model.setStyleSheet("color: #475569;")
        lbl_model.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ana_kapsayici.addWidget(lbl_model)

        # İki Sütunlu Ana Düzen (Sol: Tahmin & Nedensellik | Sağ: AI Rapor Text Area & PDF)
        govde_duzen = QHBoxLayout()
        govde_duzen.setSpacing(18)

        # ==================== SOL PANEL ====================
        sol_panel = QVBoxLayout()
        sol_panel.setSpacing(12)

        self.btn_dosya_sec = QPushButton("1. EEG Dosyası Seç (.mat)")
        self.btn_dosya_sec.setFont(QFont("Segoe UI", 11, QFont.Weight.Bold))
        self.btn_dosya_sec.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_dosya_sec.setStyleSheet("""
            QPushButton { background-color: #2563EB; color: white; padding: 11px; border-radius: 6px; }
            QPushButton:hover { background-color: #1D4ED8; }
        """)
        self.btn_dosya_sec.clicked.connect(self.dosya_sec)
        sol_panel.addWidget(self.btn_dosya_sec)

        self.lbl_dosya_bilgi = QLabel("Henüz bir EEG dosyası seçilmedi.")
        self.lbl_dosya_bilgi.setFont(QFont("Segoe UI", 10))
        self.lbl_dosya_bilgi.setWordWrap(True)
        self.lbl_dosya_bilgi.setStyleSheet(
            "color: #64748B; background-color: white; padding: 10px; border: 1px dashed #CBD5E1; border-radius: 6px;"
        )
        self.lbl_dosya_bilgi.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sol_panel.addWidget(self.lbl_dosya_bilgi)

        self.btn_tahmin = QPushButton("2. Analiz Et ve Teşhis Koy")
        self.btn_tahmin.setFont(QFont("Segoe UI", 11, QFont.Weight.Bold))
        self.btn_tahmin.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_tahmin.setEnabled(False)
        self.btn_tahmin.setStyleSheet("""
            QPushButton { background-color: #059669; color: white; padding: 12px; border-radius: 6px; }
            QPushButton:hover { background-color: #047857; }
            QPushButton:disabled { background-color: #94A3B8; }
        """)
        self.btn_tahmin.clicked.connect(self.tahmin_yap)
        sol_panel.addWidget(self.btn_tahmin)

        # Teşhis Sonuç Kartı
        kart = QFrame()
        kart.setObjectName("SonucKart")
        kart.setStyleSheet("#SonucKart { background-color: white; border: 1px solid #E2E8F0; border-radius: 8px; }")
        kart_duzen = QVBoxLayout(kart)
        kart_duzen.setSpacing(10)
        kart_duzen.setContentsMargins(16, 14, 16, 14)

        lbl_kart_baslik = QLabel("Teşhis Sonucu")
        lbl_kart_baslik.setFont(QFont("Segoe UI", 11, QFont.Weight.Bold))
        lbl_kart_baslik.setStyleSheet("color: #0F172A; background-color: transparent;")
        kart_duzen.addWidget(lbl_kart_baslik)

        self.lbl_sonuc = QLabel("Dosya seçip analiz butonuna basınız...")
        self.lbl_sonuc.setFont(QFont("Segoe UI", 13, QFont.Weight.Bold))
        self.lbl_sonuc.setWordWrap(True)
        self.lbl_sonuc.setStyleSheet("color: #64748B; background-color: transparent; padding: 10px;")
        self.lbl_sonuc.setAlignment(Qt.AlignmentFlag.AlignCenter)
        kart_duzen.addWidget(self.lbl_sonuc)

        # Sağlıklı Bar
        satir_0 = QHBoxLayout()
        lbl_0 = QLabel("Hasta Değil (Sağlıklı):")
        lbl_0.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
        lbl_0.setStyleSheet("color: #1E293B; background-color: transparent;")
        lbl_0.setFixedWidth(155)
        self.bar_saglikli = QProgressBar()
        self.bar_saglikli.setTextVisible(False)
        self.bar_saglikli.setFixedHeight(15)
        self.bar_saglikli.setStyleSheet("""
            QProgressBar { border: 1px solid #E2E8F0; border-radius: 6px; background-color: #F1F5F9; }
            QProgressBar::chunk { background-color: #10B981; border-radius: 5px; }
        """)
        self.lbl_yuzde_0 = QLabel("%0.0")
        self.lbl_yuzde_0.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
        self.lbl_yuzde_0.setStyleSheet("color: #059669; background-color: transparent;")
        self.lbl_yuzde_0.setFixedWidth(65)
        self.lbl_yuzde_0.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        satir_0.addWidget(lbl_0); satir_0.addWidget(self.bar_saglikli); satir_0.addWidget(self.lbl_yuzde_0)
        kart_duzen.addLayout(satir_0)

        # Şizofreni Bar
        satir_1 = QHBoxLayout()
        lbl_1 = QLabel("Şizofreni Hastası:")
        lbl_1.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
        lbl_1.setStyleSheet("color: #1E293B; background-color: transparent;")
        lbl_1.setFixedWidth(155)
        self.bar_sz = QProgressBar()
        self.bar_sz.setTextVisible(False)
        self.bar_sz.setFixedHeight(15)
        self.bar_sz.setStyleSheet("""
            QProgressBar { border: 1px solid #E2E8F0; border-radius: 6px; background-color: #F1F5F9; }
            QProgressBar::chunk { background-color: #EF4444; border-radius: 5px; }
        """)
        self.lbl_yuzde_1 = QLabel("%0.0")
        self.lbl_yuzde_1.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
        self.lbl_yuzde_1.setStyleSheet("color: #DC2626; background-color: transparent;")
        self.lbl_yuzde_1.setFixedWidth(60)
        self.lbl_yuzde_1.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        satir_1.addWidget(lbl_1); satir_1.addWidget(self.bar_sz); satir_1.addWidget(self.lbl_yuzde_1)
        kart_duzen.addLayout(satir_1)

        sol_panel.addWidget(kart)

        # Nedensellik Analizi Kutusu (Girdi 2 Özeti)
        neden_kart = QFrame()
        neden_kart.setObjectName("NedenKart")
        neden_kart.setStyleSheet("#NedenKart { background-color: white; border: 1px solid #E2E8F0; border-radius: 8px; }")
        neden_duzen = QVBoxLayout(neden_kart)
        neden_duzen.setContentsMargins(16, 12, 16, 12)

        lbl_neden_baslik = QLabel("Nedensellik Analizi (LIME - En Etkili 5 EEG Etkeni)")
        lbl_neden_baslik.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
        lbl_neden_baslik.setStyleSheet("color: #0F172A; background-color: transparent;")
        neden_duzen.addWidget(lbl_neden_baslik)

        self.lbl_nedensellik = QLabel("Analiz yapıldığında modele en çok etki eden EEG kanalları burada listelenecektir.")
        self.lbl_nedensellik.setFont(QFont("Segoe UI", 9))
        self.lbl_nedensellik.setWordWrap(True)
        self.lbl_nedensellik.setStyleSheet("color: #475569; background-color: transparent;")
        neden_duzen.addWidget(self.lbl_nedensellik)

        sol_panel.addWidget(neden_kart, stretch=1)

        # ==================== SAĞ PANEL (AI RAPORU & PDF) ====================
        sag_kart = QFrame()
        sag_kart.setObjectName("SagKart")
        sag_kart.setStyleSheet("#SagKart { background-color: white; border: 1px solid #E2E8F0; border-radius: 8px; }")
        sag_panel = QVBoxLayout(sag_kart)
        sag_panel.setSpacing(10)
        sag_panel.setContentsMargins(16, 14, 16, 14)

        lbl_ai_baslik = QLabel("3. Yapay Zeka Yorumlama Raporu (Tahmin + Nedensellik Girdili)")
        lbl_ai_baslik.setFont(QFont("Segoe UI", 11, QFont.Weight.Bold))
        lbl_ai_baslik.setStyleSheet("color: #1E3A8A; background-color: transparent;")
        sag_panel.addWidget(lbl_ai_baslik)

        # İsteğe Bağlı API Anahtarı Girişi
        api_satir = QHBoxLayout()
        lbl_api = QLabel("Gemini API (Opsiyonel):")
        lbl_api.setFont(QFont("Segoe UI", 9))
        lbl_api.setStyleSheet("color: #475569; background-color: transparent;")
        self.txt_api_key = QLineEdit()
        self.txt_api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.txt_api_key.setPlaceholderText("Boş bırakılırsa dahili Çevrimdışı AI Rapor Motoru kullanılır")
        self.txt_api_key.setStyleSheet(
            "padding: 6px; border: 1px solid #CBD5E1; border-radius: 4px; background-color: #F8FAFC; font-size: 11px;"
        )
        api_satir.addWidget(lbl_api)
        api_satir.addWidget(self.txt_api_key)
        sag_panel.addLayout(api_satir)

        # Text Area (Yazı Alanı)
        self.txt_rapor = QTextEdit()
        self.txt_rapor.setFont(QFont("Consolas", 10))
        self.txt_rapor.setPlaceholderText(
            "EEG dosyası analiz edildiğinde:\n"
            "  1) Modelin Tahmini\n"
            "  2) LIME Nedensellik Analizi\n"
            "girdilerine dayanarak oluşturulan AI raporu bu yazı alanında sunulacaktır."
        )
        self.txt_rapor.setStyleSheet(
            "background-color: #F8FAFC; color: #0F172A; border: 1px solid #CBD5E1; border-radius: 6px; padding: 8px;"
        )
        sag_panel.addWidget(self.txt_rapor, stretch=1)

        # Alt Butonlar: AI Raporunu Yenile & PDF Kaydet
        btn_satir = QHBoxLayout()
        self.btn_ai_uret = QPushButton("AI Raporunu Yeniden Üret")
        self.btn_ai_uret.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
        self.btn_ai_uret.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_ai_uret.setEnabled(False)
        self.btn_ai_uret.setStyleSheet("""
            QPushButton { background-color: #7C3AED; color: white; padding: 10px; border-radius: 6px; }
            QPushButton:hover { background-color: #6D28D9; }
            QPushButton:disabled { background-color: #94A3B8; }
        """)
        self.btn_ai_uret.clicked.connect(self.ai_raporu_yenile)

        self.btn_pdf = QPushButton("Raporu PDF Olarak Kaydet")
        self.btn_pdf.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
        self.btn_pdf.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_pdf.setEnabled(False)
        self.btn_pdf.setStyleSheet("""
            QPushButton { background-color: #DC2626; color: white; padding: 10px; border-radius: 6px; }
            QPushButton:hover { background-color: #B91C1C; }
            QPushButton:disabled { background-color: #94A3B8; }
        """)
        self.btn_pdf.clicked.connect(self.raporu_pdf_kaydet)

        btn_satir.addWidget(self.btn_ai_uret)
        btn_satir.addWidget(self.btn_pdf)
        sag_panel.addLayout(btn_satir)

        govde_duzen.addLayout(sol_panel, stretch=45)
        govde_duzen.addWidget(sag_kart, stretch=55)

        tab_klinik = QWidget()
        tab_klinik.setLayout(govde_duzen)

        # ==================== SEKME 2: DENEYSEL SONUÇLAR ====================
        tab_deney = QWidget()
        deney_duzen = QVBoxLayout(tab_deney)
        deney_duzen.setSpacing(10)
        deney_duzen.setContentsMargins(10, 10, 10, 10)

        filtre_bar = QHBoxLayout()
        lbl_asama = QLabel("Deney Aşaması:")
        lbl_asama.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
        self.cmb_asama = QComboBox()
        self.cmb_asama.addItems([
            "Öznitelik Seçimi Öncesi (190 Özellik)",
            "Öznitelik Seçimi Sonrası (RFE - 60 Özellik)"
        ])
        self.cmb_asama.setStyleSheet("padding: 6px; background-color: white; border: 1px solid #CBD5E1; border-radius: 4px;")
        self.cmb_asama.currentIndexChanged.connect(self.deney_gorunumu_guncelle)

        lbl_gosterim = QLabel("Görüntülenecek Çıktı:")
        lbl_gosterim.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
        self.cmb_cikti = QComboBox()
        self.cmb_cikti.addItems([
            "1. Performans Tablosu (Hold-out & 5-Kat CV)",
            "2. YSA Eğitim & Kayıp Grafiği (120 Epoch)",
            "3. Karışıklık Matrisleri",
            "4. ROC Eğrileri (Alıcı-İşlem Karakteristiği)",
            "5. McNemar Testi Sonuçları",
            "6. Ablasyon Çalışması (Tablo & Grafik)",
            "7. SHAP Analizi (Global Özet)",
            "8. LIME Analizi (Yerel Nedensellik)"
        ])
        self.cmb_cikti.setStyleSheet("padding: 6px; background-color: white; border: 1px solid #CBD5E1; border-radius: 4px;")
        self.cmb_cikti.currentIndexChanged.connect(self.deney_gorunumu_guncelle)

        filtre_bar.addWidget(lbl_asama)
        filtre_bar.addWidget(self.cmb_asama, stretch=1)
        filtre_bar.addWidget(lbl_gosterim)
        filtre_bar.addWidget(self.cmb_cikti, stretch=1)
        deney_duzen.addLayout(filtre_bar)

        self.deney_tablo = QTableWidget()
        self.deney_tablo.setStyleSheet("background-color: white; border: 1px solid #CBD5E1;")
        self.deney_tablo.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        deney_duzen.addWidget(self.deney_tablo)

        self.deney_resim_scroll = QScrollArea()
        self.deney_resim_scroll.setWidgetResizable(True)
        self.deney_resim_scroll.setStyleSheet("background-color: white; border: 1px solid #CBD5E1;")
        self.lbl_deney_resim = QLabel("Grafik yükleniyor...")
        self.lbl_deney_resim.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.deney_resim_scroll.setWidget(self.lbl_deney_resim)
        deney_duzen.addWidget(self.deney_resim_scroll, stretch=1)

        sekmeler = QTabWidget()
        sekmeler.setStyleSheet("""
            QTabBar::tab { padding: 8px 18px; font-weight: bold; font-size: 12px; }
            QTabBar::tab:selected { background-color: #1E3A8A; color: white; border-top-left-radius: 6px; border-top-right-radius: 6px; }
        """)
        sekmeler.addTab(tab_klinik, "1. Klinik Teşhis ve AI Raporu")
        sekmeler.addTab(tab_deney, "2. Deneysel Sonuçlar (Hold-out / 5-Kat CV / XAI)")
        ana_kapsayici.addWidget(sekmeler, stretch=1)

        govde = QWidget()
        govde.setLayout(ana_kapsayici)
        self.setCentralWidget(govde)

        self.deney_gorunumu_guncelle()

    def csv_tabloya_yukle(self, csv_yolu):
        if not os.path.exists(csv_yolu):
            self.deney_tablo.setRowCount(0)
            return
        with open(csv_yolu, "r", encoding="utf-8-sig") as f:
            satirlar = list(csv.reader(f))
        if not satirlar:
            return
        basliklar = satirlar[0]
        veri = satirlar[1:]
        self.deney_tablo.setColumnCount(len(basliklar))
        self.deney_tablo.setHorizontalHeaderLabels(basliklar)
        self.deney_tablo.setRowCount(len(veri))
        for r_i, satir in enumerate(veri):
            for c_i, deger in enumerate(satir):
                item = QTableWidgetItem(deger)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.deney_tablo.setItem(r_i, c_i, item)

    def resim_goster(self, png_yolu):
        if not os.path.exists(png_yolu):
            self.lbl_deney_resim.setText(f"Görsel bulunamadı: {png_yolu}")
            return
        pixmap = QPixmap(png_yolu)
        olcekli = pixmap.scaledToWidth(1040, Qt.TransformationMode.SmoothTransformation)
        self.lbl_deney_resim.setPixmap(olcekli)

    def deney_gorunumu_guncelle(self):
        fs_secili = (self.cmb_asama.currentIndex() == 1)
        klasor = os.path.join(CIKTI_DIZIN, "ozellik_secimi_sonrasi") if fs_secili else CIKTI_DIZIN
        p = "fs_" if fs_secili else ""
        secim = self.cmb_cikti.currentIndex()

        if secim == 0:  # Performans Tablosu
            self.deney_tablo.show()
            self.deney_resim_scroll.hide()
            self.csv_tabloya_yukle(os.path.join(klasor, f"{p}model_performans_tablosu.csv"))
        elif secim == 1:  # YSA 120 Epoch
            self.deney_tablo.hide()
            self.deney_resim_scroll.show()
            self.resim_goster(os.path.join(klasor, f"{p}ysa_egitim_ve_kayip_grafikleri.png"))
        elif secim == 2:  # Karışıklık Matrisleri
            self.deney_tablo.hide()
            self.deney_resim_scroll.show()
            self.resim_goster(os.path.join(klasor, f"{p}karisiklik_matrisleri.png"))
        elif secim == 3:  # ROC Eğrileri
            self.deney_tablo.hide()
            self.deney_resim_scroll.show()
            self.resim_goster(os.path.join(klasor, f"{p}roc_egrileri.png"))
        elif secim == 4:  # McNemar
            self.deney_tablo.show()
            self.deney_tablo.setMaximumHeight(230)
            self.deney_resim_scroll.show()
            self.csv_tabloya_yukle(os.path.join(klasor, f"{p}mcnemar_testi_sonuclari.csv"))
            self.resim_goster(os.path.join(klasor, f"{p}mcnemar_isi_haritasi.png"))
        elif secim == 5:  # Ablasyon
            self.deney_tablo.show()
            self.deney_tablo.setMaximumHeight(240)
            self.deney_resim_scroll.show()
            self.csv_tabloya_yukle(os.path.join(klasor, f"{p}ablasyon_calismasi.csv"))
            self.resim_goster(os.path.join(klasor, f"{p}ablasyon_calismasi.png"))
        elif secim == 6:  # SHAP
            self.deney_tablo.hide()
            self.deney_resim_scroll.show()
            self.resim_goster(os.path.join(klasor, f"{p}shap_ozet_grafigi.png"))
        elif secim == 7:  # LIME
            self.deney_tablo.hide()
            self.deney_resim_scroll.show()
            self.resim_goster(os.path.join(klasor, f"{p}lime_analizi.png"))

        if secim == 0:
            self.deney_tablo.setMaximumHeight(16777215)

    def dosya_sec(self):
        baslangic = os.path.expanduser(r"~\Downloads\EC\EC")
        if not os.path.exists(baslangic):
            baslangic = os.getcwd()

        yol, _ = QFileDialog.getOpenFileName(
            self, "EEG Dosyası Seçin", baslangic, "MATLAB Dosyaları (*.mat)"
        )
        if not yol:
            return

        try:
            with h5py.File(yol, "r") as f:
                if "preprocessed_data" not in f:
                    QMessageBox.critical(self, "Hata", "Dosyada 'preprocessed_data' bulunamadı!")
                    return
                self.eeg_verisi = np.array(f["preprocessed_data"])

            satir, sutun = self.eeg_verisi.shape
            sure = satir / 250.0
            dosya_adi = os.path.basename(yol)
            self.dosya_bilgisi_metni = f"{dosya_adi} ({sutun} Kanal, {satir} Nokta, ~{sure:.1f} sn)"

            self.lbl_dosya_bilgi.setText(f"Seçilen Dosya: {self.dosya_bilgisi_metni}")
            self.lbl_dosya_bilgi.setStyleSheet(
                "color: #065F46; background-color: #ECFDF5; padding: 10px; border: 1px solid #10B981; border-radius: 6px;"
            )
            self.btn_tahmin.setEnabled(self.pipeline is not None)
        except Exception as e:
            QMessageBox.critical(self, "Okuma Hatası", f"Dosya okunamadı:\n{str(e)}")

    def tahmin_yap(self):
        if self.eeg_verisi is None or self.pipeline is None:
            return

        try:
            # 1. Öznitelik çıkarımı ve tahmin
            ozellikler_1d = sinyalden_ozellik_cikar(self.eeg_verisi, fs=250)
            ozellikler_2d = ozellikler_1d.reshape(1, -1)

            tahmin = int(self.pipeline.predict(ozellikler_2d)[0])
            olasiliklar = self.pipeline.predict_proba(ozellikler_2d)[0]
            yuzde_saglikli = float(olasiliklar[0] * 100.0)
            yuzde_sz = float(olasiliklar[1] * 100.0)

            self.bar_saglikli.setValue(int(round(yuzde_saglikli)))
            self.bar_sz.setValue(int(round(yuzde_sz)))
            self.lbl_yuzde_0.setText(f"%{yuzde_saglikli:.1f}")
            self.lbl_yuzde_1.setText(f"%{yuzde_sz:.1f}")

            if tahmin == 0:
                sonuc_cumlesi = f"%{yuzde_saglikli:.1f} olasılıkla Hasta değil."
                self.lbl_sonuc.setText(sonuc_cumlesi)
                self.lbl_sonuc.setStyleSheet(
                    "color: #059669; background-color: #ECFDF5; padding: 10px; border: 2px solid #059669; border-radius: 8px;"
                )
            else:
                sonuc_cumlesi = f"%{yuzde_sz:.1f} olasılıkla Şizofreni Hastası."
                self.lbl_sonuc.setText(sonuc_cumlesi)
                self.lbl_sonuc.setStyleSheet(
                    "color: #DC2626; background-color: #FEF2F2; padding: 10px; border: 2px solid #DC2626; border-radius: 8px;"
                )

            # 2. Canlı LIME Nedensellik Analizi (Girdi 2)
            etkenler_listesi = []
            kisa_ozet_satirlari = []
            if self.lime_explainer is not None:
                exp = self.lime_explainer.explain_instance(
                    ozellikler_1d, self.pipeline.predict_proba, num_features=5, num_samples=600
                )
                # exp.as_map()[1] -> (feature_index, weight) sınıf 1 (Şizofreni) katkıları
                katki_haritasi = exp.as_map().get(1, [])
                for f_idx, katki in katki_haritasi:
                    kod = self.feature_names[f_idx]
                    aciklama = ozellik_adi_yorumla(kod)
                    hasta_deg = float(ozellikler_1d[f_idx])
                    sag_ort = float(self.saglikli_ortalamalar[f_idx]) if self.saglikli_ortalamalar is not None else 0.0
                    etkenler_listesi.append({
                        "kod": kod, "aciklama": aciklama, "hasta_degeri": hasta_deg,
                        "saglikli_ort": sag_ort, "katki": float(katki)
                    })
                    yon_etiket = "Şizofreni (+)" if katki > 0 else "Sağlıklı (-)"
                    kisa_ozet_satirlari.append(f"• {aciklama}: {katki:+.3f} [{yon_etiket}]")

            self.lbl_nedensellik.setText("\n".join(kisa_ozet_satirlari) if kisa_ozet_satirlari else "Nedensellik hesaplanamadı.")

            # 3. İki Girdiyi Paketle ve AI Raporunu Üret
            self.son_tahmin_girdisi = {
                "model_adi": self.model_adi,
                "tahmin_etiketi": tahmin,
                "sonuc_cumlesi": sonuc_cumlesi,
                "olasilik_saglikli": yuzde_saglikli,
                "olasilik_sz": yuzde_sz,
            }
            self.son_nedensellik_girdisi = {"etkenler": etkenler_listesi}

            self.ai_raporu_yenile()
            self.btn_ai_uret.setEnabled(True)
            self.btn_pdf.setEnabled(True)

        except Exception as e:
            QMessageBox.critical(self, "Analiz Hatası", f"Analiz sırasında hata oluştu:\n{str(e)}")

    def ai_raporu_yenile(self):
        if self.son_tahmin_girdisi is None or self.son_nedensellik_girdisi is None:
            return
        rapor_metni = ai_raporu_olustur(
            self.son_tahmin_girdisi,
            self.son_nedensellik_girdisi,
            self.dosya_bilgisi_metni,
            api_anahtari=self.txt_api_key.text()
        )
        self.txt_rapor.setPlainText(rapor_metni)

    def raporu_pdf_kaydet(self):
        rapor_metni = self.txt_rapor.toPlainText().strip()
        if not rapor_metni:
            QMessageBox.warning(self, "Uyarı", "Kaydedilecek bir rapor metni bulunmuyor.")
            return

        varsayilan_ad = os.path.join(CIKTI_DIZIN, "AI_Teshis_Raporu.pdf")
        pdf_yolu, _ = QFileDialog.getSaveFileName(
            self, "AI Raporunu PDF Olarak Kaydet", varsayilan_ad, "PDF Dosyaları (*.pdf)"
        )
        if not pdf_yolu:
            return

        try:
            printer = QPrinter(QPrinter.PrinterMode.HighResolution)
            printer.setOutputFormat(QPrinter.OutputFormat.PdfFormat)
            printer.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
            printer.setOutputFileName(pdf_yolu)

            doc = QTextDocument()
            doc.setDefaultFont(QFont("Segoe UI", 10))
            # Satır sonlarını ve boşlukları düzgün korumak için <pre> benzeri temiz HTML şablonu
            html_govde = rapor_metni.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br>")
            doc.setHtml(
                "<div style='font-family: Consolas, Segoe UI, sans-serif; font-size: 10pt; line-height: 1.45; color: #0F172A;'>"
                f"{html_govde}"
                "</div>"
            )
            doc.print(printer)
            QMessageBox.information(self, "Başarılı", f"AI Raporu PDF olarak kaydedildi:\n{pdf_yolu}")
        except Exception as e:
            QMessageBox.critical(self, "PDF Hatası", f"PDF oluşturulurken hata oluştu:\n{str(e)}")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    pencere = SizofreniTeshisEkrani()
    pencere.show()
    sys.exit(app.exec())
