"""Uçtan uca müşteri segmentasyonu: dönüşüm, PCA, k seçimi, kararlılık, anomali.

Veri sentetiktir (gerçek müşteri verisi değil): dört davranış segmenti ve bir
avuç olağandışı müşteri. Adımlar:
    1. Çarpık harcama değişkenlerini Yeo-Johnson ile düzelt, PCA ile boyut indir
    2. k'yı seçmeye çalış: anomaliler verideyken yöntemler anlaşmıyor
    3. Isolation Forest ile olağandışı müşterileri ayıkla
    4. Temiz veride k'yı yeniden seç: yöntemler anlaşıyor
    5. Segmentleri kur, iç metrikleri ve profilleri raporla

Çalıştır: python ornekler/01-musteri-segmentasyonu.py
"""

from __future__ import annotations

import numpy as np

from gozetimsiz.anomali import IzolasyonOrmani
from gozetimsiz.donusum import GucDonusturucu, carpiklik
from gozetimsiz.kumeleme import KOrtalamalar, dirsek_noktasi, dirsek_tarama
from gozetimsiz.metrikler import dis, ic
from gozetimsiz.pca import TBA
from gozetimsiz.secim import (anomali_ilk_k_kesinlik, gap_istatistigi, kararlilik_skoru,
                              siluet_tarama)

TOHUM = 42


def baslik(metin):
    print(f"\n{'=' * 68}\n{metin}\n{'=' * 68}")


def veri_uret():
    """Özellikler: aylık harcama, ziyaret sıklığı, sepet tutarı, indirim oranı, hafta sonu payı, teknoloji payı."""
    u = np.random.default_rng(TOHUM)
    segmentler = {                    # (ortalama log-harcama, ziyaret, sepet, indirim, hafta sonu, teknoloji)
        "hafta sonu teknoloji": (7.0, 4, 6.0, 0.10, 0.85, 0.70),
        "düzenli organik": (6.3, 14, 4.2, 0.05, 0.30, 0.05),
        "indirim avcısı": (5.5, 8, 3.8, 0.60, 0.50, 0.15),
        "seyrek büyük sepet": (7.6, 2, 7.2, 0.15, 0.40, 0.35),
    }
    X, y = [], []
    for kimlik, (lh, z, s, i, h, t) in enumerate(segmentler.values()):
        n = 250
        X.append(np.column_stack([
            u.lognormal(lh, 0.35, n), u.poisson(z, n) + 1.0, u.lognormal(s, 0.3, n),
            np.clip(u.normal(i, 0.07, n), 0, 1), np.clip(u.normal(h, 0.08, n), 0, 1),
            np.clip(u.normal(t, 0.08, n), 0, 1)]))
        y += [kimlik] * n
    X = np.vstack(X)
    anomali = np.column_stack([u.lognormal(10, 0.3, 15), u.poisson(60, 15) + 1.0,
                               u.lognormal(9.5, 0.3, 15), u.uniform(0.8, 1, 15),
                               u.uniform(0, 1, 15), u.uniform(0.9, 1, 15)])
    return np.vstack([X, anomali]), np.array(y + [-1] * 15), list(segmentler)


def k_sec(Z, baslik_metni):
    kler = range(1, 9)
    print(baslik_metni)
    print(f"  Dirsek     : k = {dirsek_noktasi(kler, dirsek_tarama(Z, kler, tohum=TOHUM))}")
    sil = siluet_tarama(Z, range(2, 9), tohum=TOHUM)
    print(f"  Silhouette : k = {max(sil, key=sil.get)}   "
          f"{{{', '.join(f'{k}: {v:.3f}' for k, v in sil.items())}}}")
    print(f"  Gap        : k = {gap_istatistigi(Z, kler, referans_sayisi=5, tohum=TOHUM)[0]}")


def main():
    X, y, adlar = veri_uret()
    gercek_anomali = y == -1

    baslik("1. VERİ VE ÇARPIKLIK")
    print(f"{len(X)} müşteri, {X.shape[1]} özellik (15'i bilinçli olarak olağandışı)")
    print("çarpıklık (ham):     ", np.round([carpiklik(X[:, j]) for j in range(X.shape[1])], 2))
    Xd = GucDonusturucu("yeo-johnson").fit_transform(X)
    print("çarpıklık (dönüşüm): ", np.round([carpiklik(Xd[:, j]) for j in range(X.shape[1])], 2))
    Z = TBA(0.90).fit_transform(Xd)

    baslik("2. k SEÇİMİ, ANOMALİLER VERİDEYKEN")
    k_sec(Z, "Yöntemler anlaşmıyor:")
    boyut = np.bincount(KOrtalamalar(5, tohum=TOHUM).fit_predict(Z))
    print(f"k = 5 küme boyutları: {boyut.tolist()}")
    print("-> Beşinci 'segment' aslında olağandışı müşterilerin kendisi. Kümeleme")
    print("   anomalileri bir segment sanıyor; önce onları ayıklamak gerekiyor.")

    baslik("3. OLAĞANDIŞI MÜŞTERİLER (Isolation Forest)")
    orman = IzolasyonOrmani(200, kirlilik=0.015, tohum=TOHUM).fit(Xd)
    skor = orman.anomali_skoru(Xd)
    isaretli = orman.predict(Xd) == 1
    print(f"İşaretlenen: {isaretli.sum()} | bunların gerçek anomali olanı: "
          f"{(isaretli & gercek_anomali).sum()} / {gercek_anomali.sum()}")
    print(f"Skor medyanı (normal): {np.median(skor[~gercek_anomali]):.3f} | "
          f"gerçek anomalilerin en düşük skoru: {skor[gercek_anomali].min():.3f}")
    print(f"İlk 15 vakanın kaçı gerçek anomali: {anomali_ilk_k_kesinlik(gercek_anomali, skor, 15):.0%}")

    baslik("4. k SEÇİMİ, TEMİZ VERİDE")
    Xt, yt = X[~isaretli], y[~isaretli]
    donusturucu = GucDonusturucu("yeo-johnson").fit(Xt)     # temiz veride yeniden öğren
    tba = TBA(0.90).fit(donusturucu.transform(Xt))
    Zt = tba.transform(donusturucu.transform(Xt))
    print(f"PCA: varyansın %90'ı için {tba.bilesen_sayisi_} bileşen")
    k_sec(Zt, "Üç yöntem artık anlaşıyor:")
    for k in (3, 4, 5, 6):
        ari, _ = kararlilik_skoru(Zt, lambda k=k: KOrtalamalar(k, tohum=TOHUM), tekrar=8)
        print(f"  Kararlılık : k = {k} -> ortalama ARI {ari:.3f}")

    baslik("5. SEGMENTLER (k = 4)")
    etiket = KOrtalamalar(4, tohum=TOHUM).fit_predict(Zt)
    print(f"Silhouette {ic.siluet_skoru(Zt, etiket):.3f} | Davies-Bouldin "
          f"{ic.davies_bouldin(Zt, etiket):.3f} | Calinski-Harabasz {ic.calinski_harabasz(Zt, etiket):.1f}")
    print(f"Gerçek segmentlerle ARI (yalnızca doğrulama; gerçek hayatta bu etiket yok): "
          f"{dis.duzeltilmis_rand(yt, etiket):.3f}")
    print()
    print("Segment profilleri (ham ölçekte medyan):")
    print(f"{'küme':>5} {'n':>5} {'harcama':>9} {'ziyaret':>8} {'indirim':>8} {'h.sonu':>7} {'tekno':>6}")
    for j in range(4):
        m = np.median(Xt[etiket == j], axis=0)
        print(f"{j:>5} {np.sum(etiket == j):>5} {m[0]:>9.0f} {m[1]:>8.0f} {m[3]:>8.2f} {m[4]:>7.2f} {m[5]:>6.2f}")
    print()
    print("Ders: gözetimsiz öğrenmede sıra önemlidir. Anomaliler kümelemeden önce")
    print("ayıklanmazsa k seçim yöntemleri onları bir segment olarak sayar.")


if __name__ == "__main__":
    main()
