# -*- coding: utf-8 -*-
"""
PARÇA 1: Veri Kalitesi Kontrolü (Data Profiling & Validation)
-------------------------------------------------------------
Amaç:
Model kurmaya başlamadan önce ham EEG dosyalarının tamamını tarayıp:
1. Kaç tane sağlıklı, kaç tane şizofreni dosyası olduğunu görmek,
2. Boyutları bozuk veya eksik dosya olup olmadığını kontrol etmek,
3. Verilerin içinde NaN (boş) veya Inf (sonsuz) değer var mı bakmak,
4. Sayısal değer aralıklarını (min, max, ortalama) incelemek.
"""

import os
import glob
import h5py
import numpy as np

# 1. Veri klasörlerinin adreslerini tanımlıyoruz
ANA_DIZIN = os.path.expanduser(r"~\Downloads\EC\EC")
NORMAL_KLASOR = os.path.join(ANA_DIZIN, "normal")
SZ_KLASOR = os.path.join(ANA_DIZIN, "sz")

# 2. Klasörlerdeki tüm .mat uzantılı dosyaları listeliyoruz
normal_dosyalar = sorted(glob.glob(os.path.join(NORMAL_KLASOR, "*.mat")))
sz_dosyalar = sorted(glob.glob(os.path.join(SZ_KLASOR, "*.mat")))

print("=== VERİ SETİ GENEL DURUMU ===")
print(f"Sağlıklı (Normal) kişi sayısı : {len(normal_dosyalar)}")
print(f"Şizofreni (SZ) hasta sayısı   : {len(sz_dosyalar)}")
print(f"Toplam örnek sayısı           : {len(normal_dosyalar) + len(sz_dosyalar)}")


def klasor_kontrol_et(dosya_listesi, grup_adi):
    """Verilen listedeki tüm .mat dosyalarını tek tek açıp kalite kontrolü yapar."""
    boyutlar = set()
    veri_tipleri = set()
    nan_sayisi = 0
    inf_sayisi = 0
    hatali_dosyalar = []

    min_degerler = []
    max_degerler = []

    for dosya_yolu in dosya_listesi:
        dosya_adi = os.path.basename(dosya_yolu)
        try:
            with h5py.File(dosya_yolu, "r") as f:
                # Her dosyanın içinde 'preprocessed_data' anahtarı var mı?
                if "preprocessed_data" not in f:
                    hatali_dosyalar.append((dosya_adi, "preprocessed_data anahtarı yok"))
                    continue

                veri = np.array(f["preprocessed_data"])

            # Boyut ve tip bilgilerini kümelere ekle
            boyutlar.add(veri.shape)
            veri_tipleri.add(str(veri.dtype))

            # Eksik (NaN) veya Sonsuz (Inf) değer var mı kontrol et
            if np.isnan(veri).any():
                nan_sayisi += 1
            if np.isinf(veri).any():
                inf_sayisi += 1

            min_degerler.append(np.min(veri))
            max_degerler.append(np.max(veri))

        except Exception as hata:
            hatali_dosyalar.append((dosya_adi, str(hata)))

    print(f"\n--- {grup_adi} Grubu Kalite Raporu ---")
    print(f"Farklı boyut (shape) çeşitleri : {boyutlar}")
    print(f"Veri tipleri (dtype)           : {veri_tipleri}")
    print(f"Eksik değer (NaN) içeren dosya : {nan_sayisi}")
    print(f"Sonsuz değer (Inf) içeren dosya: {inf_sayisi}")
    print(f"Hatalı / okunamayan dosya      : {len(hatali_dosyalar)}")
    if hatali_dosyalar:
        print("Hata detayları:", hatali_dosyalar)
    if min_degerler and max_degerler:
        print(f"Genel En Küçük Değer (Min)     : {min(min_degerler):.2f} uV")
        print(f"Genel En Büyük Değer (Max)     : {max(max_degerler):.2f} uV")


# 3. İki grubu da kontrol edelim
if __name__ == "__main__":
    klasor_kontrol_et(normal_dosyalar, "SAĞLIKLI (Normal)")
    klasor_kontrol_et(sz_dosyalar, "ŞİZOFRENİ (SZ)")
