"""Ders notlarındaki (20-26) örnekleri yeniden hesaplar; tutmayanları işaretler.

Çalıştır: python ornekler/02-ders-hesaplari.py
"""

from __future__ import annotations

import numpy as np

from gozetimsiz.anomali import IzolasyonOrmani, anomali_skoru_hesapla, ortalama_yol_uzunlugu
from gozetimsiz.donusum import box_cox, yeo_johnson, yeo_johnson_ters
from gozetimsiz.veri.ders_verileri import (BOX_COX_ORNEGI, IF_TEK_BOYUT, KAYNAK_NOTLARI,
                                           YEO_JOHNSON_ORNEGI)


def satir(ad, hesap, notta, tolerans=5e-3):
    hesap, notta = np.atleast_1d(hesap), np.atleast_1d(notta)
    durum = "OK    " if np.allclose(hesap, notta, atol=tolerans) else "FARKLI"
    print(f"  {durum} {ad:<34} hesap={np.round(hesap, 3).tolist()}  not={np.round(notta, 3).tolist()}")


print("20. BOX-COX / YEO-JOHNSON")
satir("Box-Cox λ=0", box_cox(BOX_COX_ORNEGI, 0), [0, 0.693, 1.386, 2.079, 2.773])
satir("Box-Cox λ=0.5, y=4", box_cox([4.0], 0.5), [2.0])
satir("Yeo-Johnson λ=0 (pozitif taraf)", yeo_johnson(YEO_JOHNSON_ORNEGI, 0)[2:], [0, 0.693, 1.386])
satir("Yeo-Johnson λ=0 (negatif taraf)", yeo_johnson(YEO_JOHNSON_ORNEGI, 0)[:2], [-1.386, -0.693])
z = yeo_johnson(np.array([-3.0, -1.0]), 0.5)
notun_tersi = 1 - np.power(-(z * 1.5 + 1), 1 / 1.5)
satir("YJ ters (λ=0.5), notun formülü", notun_tersi, [-3.0, -1.0])
satir("YJ ters (λ=0.5), doğru formül", yeo_johnson_ters(z, 0.5), [-3.0, -1.0])

print("\n26. ISOLATION FOREST")
print(f"         c(5) = {ortalama_yol_uzunlugu(5):.3f}  (notta sayısal değer yok; formülden hesaplandı)")
print(f"         derinlik 1'de izole (ψ=5): s = {anomali_skoru_hesapla(1.0, 5):.3f}")
skor = IzolasyonOrmani(200, tohum=0).fit(IF_TEK_BOYUT).anomali_skoru(IF_TEK_BOYUT)
print(f"         [10, 12, 11, 13, 200] skorları: {np.round(skor, 3).tolist()}  (200 en yüksek)")
print(f"         yol=8: ψ=256 ile s={anomali_skoru_hesapla(8, 256):.3f}, "
      f"notun n=1e6 tanımıyla s={anomali_skoru_hesapla(8, 1e6):.3f}")

print(f"\n{len(KAYNAK_NOTLARI)} kaynak notu belgelendi: {', '.join(KAYNAK_NOTLARI)}")
print("Ayrıntı: dokuman/KAYNAK-NOTLARI.md  ·  pytest -m ders -v")
