"""Model seçimi: kaç küme, ne kadar kararlı, anomali dedektörü ne kadar iyi?

Gözetimsiz öğrenmenin "test" sorunu: doğru cevap yoktur, dolayısıyla
gözetimli öğrenmedeki gibi test seti doğruluğu ölçülemez. Değerlendirme
üç ayağa dayanır ve bu modül her birine bir araç verir:

  1. İç tutarlılık  : siluet_tarama, gap_istatistigi
  2. Kararlılık     : kararlilik_skoru (aynı yapı alt örneklemlerde tekrar çıkıyor mu?)
  3. Dış doğrulama  : az sayıda etiketli örnek varsa anomali_ilk_k_kesinlik,
                      anomali_roc_auc ve metrikler.dis

Gap istatistiği ders notunda (24) alternatif olarak adı geçer ama anlatılmaz;
kararlılık analizi notlarda yoktur. İkisi de standart literatürdendir
(Tibshirani vd. 2001; Ben-Hur vd. 2002).
"""

from __future__ import annotations

import numpy as np

from .kumeleme.kortalamalar import KOrtalamalar, wcss
from .metrikler.dis import duzeltilmis_rand
from .metrikler.ic import siluet_skoru
from .ortak import etiketlere_cevir, matrise_cevir, uretec_al

__all__ = ["siluet_tarama", "gap_istatistigi", "kararlilik_skoru",
           "anomali_ilk_k_kesinlik", "anomali_roc_auc"]


def siluet_tarama(X, k_degerleri=range(2, 11), *, tohum=0) -> dict:
    """Her k için K-Means + ortalama silhouette. {k: skor}."""
    X = matrise_cevir(X)
    return {int(k): siluet_skoru(X, KOrtalamalar(k, tohum=tohum).fit_predict(X))
            for k in k_degerleri}


def gap_istatistigi(X, k_degerleri=range(1, 11), *, referans_sayisi: int = 10, tohum=0):
    """Gap(k) = E*[log W_k] - log W_k.

    Gerçek verinin WCSS'i, aynı sınırlar içinde düzgün dağılmış (yapısız)
    referans verilerinin WCSS'iyle karşılaştırılır. Yapı varsa gerçek WCSS
    belirgin küçüktür. Seçim kuralı: Gap(k) >= Gap(k+1) - s(k+1) sağlayan en
    küçük k. Dirsek yönteminden farkı: k = 1'i (hiç yapı yok) de seçebilir.

    Dönüş: (secilen_k, gap_dizisi, s_dizisi)
    """
    X = matrise_cevir(X)
    k_degerleri = list(k_degerleri)
    uretec = uretec_al(tohum)
    alt, ust = X.min(axis=0), X.max(axis=0)
    gap, s = [], []
    for k in k_degerleri:
        gercek = np.log(KOrtalamalar(k, tohum=tohum, n_baslatma=5).fit(X).wcss_ + 1e-300)
        ref = np.array([
            np.log(KOrtalamalar(k, tohum=tohum, n_baslatma=3)
                   .fit(uretec.uniform(alt, ust, size=X.shape)).wcss_ + 1e-300)
            for _ in range(referans_sayisi)])
        gap.append(ref.mean() - gercek)
        s.append(ref.std() * np.sqrt(1 + 1.0 / referans_sayisi))
    gap, s = np.array(gap), np.array(s)
    secilen = k_degerleri[-1]
    for i in range(len(k_degerleri) - 1):
        if gap[i] >= gap[i + 1] - s[i + 1]:
            secilen = k_degerleri[i]
            break
    return int(secilen), gap, s


def kararlilik_skoru(X, kumeleyici_kurucu, *, tekrar: int = 10, oran: float = 0.8,
                     tohum=0) -> tuple[float, np.ndarray]:
    """Alt örneklem kararlılığı: iki rastgele alt örneklemin ortak noktalarındaki ARI ortalaması.

    kumeleyici_kurucu: çağrıldığında fit_predict'i olan yeni bir model döndüren fonksiyon.
    Yüksek (≈ 1) kararlılık, bulunan yapının verinin şans eseri bir özelliği
    değil gerçek olduğuna işaret eder. Yanlış k seçildiğinde kümeler alt
    örneklemden alt örnekleme bölünüp birleşir ve ARI düşer.
    """
    X = matrise_cevir(X)
    n = X.shape[0]
    m = max(2, int(round(n * oran)))
    uretec = uretec_al(tohum)
    skorlar = []
    for _ in range(tekrar):
        a = uretec.choice(n, m, replace=False)
        b = uretec.choice(n, m, replace=False)
        ortak = np.intersect1d(a, b)
        etiket_a = dict(zip(a, kumeleyici_kurucu().fit_predict(X[a])))
        etiket_b = dict(zip(b, kumeleyici_kurucu().fit_predict(X[b])))
        skorlar.append(duzeltilmis_rand([etiket_a[i] for i in ortak],
                                        [etiket_b[i] for i in ortak]))
    skorlar = np.array(skorlar)
    return float(skorlar.mean()), skorlar


def anomali_ilk_k_kesinlik(gercek_anomali, skorlar, k: int) -> float:
    """En yüksek skorlu k örnekten kaçı gerçekten anomali? (Precision@k)

    Anomali tespitinde pratik soru genelde budur: "analistin inceleyebileceği
    ilk 50 vakanın kaçı gerçek?" Eşikten bağımsızdır.
    """
    gercek = etiketlere_cevir(gercek_anomali).astype(bool)
    skorlar = np.asarray(skorlar, dtype=float)
    if not 1 <= k <= gercek.size:
        raise ValueError("k 1 ile örnek sayısı arasında olmalı.")
    ilk = np.argsort(-skorlar, kind="mergesort")[:k]
    return float(gercek[ilk].mean())


def anomali_roc_auc(gercek_anomali, skorlar) -> float:
    """ROC-AUC (Mann-Whitney U ile, beraberlikler yarım sayılır).

    Anomaliler nadirse (%1 gibi) ROC-AUC iyimserdir; ilk-k kesinlik veya
    ortalama kesinlik (PR-AUC) ile birlikte raporlayın.
    """
    gercek = etiketlere_cevir(gercek_anomali).astype(bool)
    skorlar = np.asarray(skorlar, dtype=float)
    poz, neg = skorlar[gercek], skorlar[~gercek]
    if poz.size == 0 or neg.size == 0:
        raise ValueError("Hem anomali hem normal örnek gerekir.")
    siralar = np.argsort(np.argsort(np.concatenate([poz, neg]), kind="mergesort")) + 1.0
    # Beraberlik düzeltmesi: eşit değerlere ortalama sıra
    tum = np.concatenate([poz, neg])
    for deger in np.unique(tum):
        maske = tum == deger
        if maske.sum() > 1:
            siralar[maske] = siralar[maske].mean()
    u = siralar[:poz.size].sum() - poz.size * (poz.size + 1) / 2.0
    return float(u / (poz.size * neg.size))
