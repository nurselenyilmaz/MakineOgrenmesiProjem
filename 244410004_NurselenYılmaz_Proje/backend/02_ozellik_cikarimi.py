# -*- coding: utf-8 -*-
"""
PARÇA 2: Öznitelik Mühendisliği (Feature Engineering / Transform)
-----------------------------------------------------------------
Amaç:
Parça 1'de gördüğümüz farklı uzunluktaki ham EEG kayıtlarını ((38400, 19) veya (33152, 19))
makine öğrenmesi modellerinin anlayabileceği sabit boyutlu bir tabloya dönüştürmek.

Her bir hastanın 19 kanalından:
- 5 adet Zaman Alanı özelliği (Mean, Std, RMS, Skewness, Kurtosis)
- 5 adet Frekans Alanı özelliği (Delta, Theta, Alpha, Beta, Gamma bant güçleri)
çıkarılarak toplam 19 * 10 = 190 öznitelik elde edilir ve 'outputs/eeg_ozellikleri.csv' kaydedilir.
"""

import os
import glob
import h5py
import numpy as np
import pandas as pd
from scipy import signal, stats
from scipy.integrate import trapezoid

# 1. Klasör yolları (Çalıştırılan dosyanın konumuna göre güvenli yol tanımı)
BACKEND_DIZIN = os.path.dirname(os.path.abspath(__file__))
PROJE_DIZIN = os.path.dirname(BACKEND_DIZIN)
CIKTI_DIZIN = os.path.join(PROJE_DIZIN, "outputs")
os.makedirs(CIKTI_DIZIN, exist_ok=True)  # outputs klasörü yoksa otomatik oluştur

ANA_DIZIN = os.path.expanduser(r"~\Downloads\EC\EC")
NORMAL_KLASOR = os.path.join(ANA_DIZIN, "normal")
SZ_KLASOR = os.path.join(ANA_DIZIN, "sz")

ORNEKLEME_HIZI = 250  # 250 Hz (Saniyede 250 ölçüm)


def bant_gucu_hesapla(psd, frekanslar, alt_hz, ust_hz):
    """Belirli bir frekans aralığının (örn: 8-12 Hz Alpha) altındaki alanı (gücü) hesaplar."""
    secili_aralik = np.logical_and(frekanslar >= alt_hz, frekanslar <= ust_hz)
    return trapezoid(psd[secili_aralik, :], frekanslar[secili_aralik], axis=0)


def sinyalden_ozellik_cikar(eeg_matrisi, fs=250):
    """
    Tek bir kişinin (Zaman, 19) boyutundaki ham sinyalinden 190 sayılık öznitelik vektörü üretir.
    """
    # A) ZAMAN ALANI İSTATİSTİKLERİ (Her sütun/kanal için ayrı ayrı -> axis=0)
    ortalama = np.mean(eeg_matrisi, axis=0)
    std_sapma = np.std(eeg_matrisi, axis=0)
    rms = np.sqrt(np.mean(eeg_matrisi ** 2, axis=0))
    carpiklik = stats.skew(eeg_matrisi, axis=0)
    basiklik = stats.kurtosis(eeg_matrisi, axis=0)

    # B) FREKANS ALANI GÜÇLERİ (Welch Yöntemi ile Güç Spektral Yoğunluğu - PSD)
    frekanslar, psd = signal.welch(eeg_matrisi, fs=fs, nperseg=fs * 2, axis=0)

    delta = bant_gucu_hesapla(psd, frekanslar, 0.5, 4)
    theta = bant_gucu_hesapla(psd, frekanslar, 4, 8)
    alpha = bant_gucu_hesapla(psd, frekanslar, 8, 12)
    beta = bant_gucu_hesapla(psd, frekanslar, 12, 30)
    gamma = bant_gucu_hesapla(psd, frekanslar, 30, 45)

    return np.hstack([
        ortalama, std_sapma, rms, carpiklik, basiklik,
        delta, theta, alpha, beta, gamma
    ])


def sutun_isimleri_olustur(kanal_sayisi=19):
    """Tabloda her sayının hangi kanal ve özellik olduğunu anlamak için sütun adları üretir."""
    ozellik_tipleri = [
        "mean", "std", "rms", "skew", "kurt",
        "delta", "theta", "alpha", "beta", "gamma"
    ]
    isimler = []
    for tip in ozellik_tipleri:
        for kanal in range(1, kanal_sayisi + 1):
            isimler.append(f"ch{kanal}_{tip}")
    return isimler


def veriyi_isle_ve_kaydet():
    normal_dosyalar = sorted(glob.glob(os.path.join(NORMAL_KLASOR, "*.mat")))
    sz_dosyalar = sorted(glob.glob(os.path.join(SZ_KLASOR, "*.mat")))

    satirlar, etiketler, kisi_kodlari = [], [], []

    print("1/2: Sağlıklı (Normal) bireylerin öznitelikleri çıkarılıyor...")
    for dosya_yolu in normal_dosyalar:
        with h5py.File(dosya_yolu, "r") as f:
            veri = np.array(f["preprocessed_data"])
        satirlar.append(sinyalden_ozellik_cikar(veri, fs=ORNEKLEME_HIZI))
        etiketler.append(0)
        kisi_kodlari.append(os.path.basename(dosya_yolu))

    print("2/2: Şizofreni (SZ) hastalarının öznitelikleri çıkarılıyor...")
    for dosya_yolu in sz_dosyalar:
        with h5py.File(dosya_yolu, "r") as f:
            veri = np.array(f["preprocessed_data"])
        satirlar.append(sinyalden_ozellik_cikar(veri, fs=ORNEKLEME_HIZI))
        etiketler.append(1)
        kisi_kodlari.append(os.path.basename(dosya_yolu))

    df = pd.DataFrame(satirlar, columns=sutun_isimleri_olustur(19))
    df.insert(0, "subject_id", kisi_kodlari)
    df["label"] = etiketler

    cikti_yolu = os.path.join(CIKTI_DIZIN, "eeg_ozellikleri.csv")
    df.to_csv(cikti_yolu, index=False)

    print("\n=== ÖZNİTELİK ÇIKARIMI TAMAMLANDI ===")
    print(f"Oluşan tablo boyutu : {df.shape} (101 kişi x 190 öznitelik + ID + etiket)")
    print(f"Kaydedilen dosya    : {cikti_yolu}")


if __name__ == "__main__":
    veriyi_isle_ve_kaydet()
