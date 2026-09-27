"""Dış (external) kümeleme metrikleri: bilinen etiketlerle karşılaştırma.

KAYNAK NOTU: ders notlarında (20-26) dış metrikler YOK; not yalnızca üç iç
metriği anlatır. Buradakiler standart literatürdendir ve scikit-learn'e karşı
doğrulanır. Gözetimsiz öğrenmede etiket normalde yoktur; bu metrikler şu
durumlarda gerekir:
  - Algoritmayı etiketli bir kıyas verisinde sınamak
  - İki kümelemenin (ör. iki farklı tohum) birbirine ne kadar benzediğini,
    yani KARARLILIĞI ölçmek
  - Küçük bir elle etiketlenmiş örneklemle doğrulama yapmak

Hepsi etiket ADLARINDAN bağımsızdır: [0,0,1,1] ile [1,1,0,0] aynı kümelemedir.
Accuracy bu yüzden kümelemede KULLANILMAZ (küme 0'ın sınıf 0'a denk geldiğinin
garantisi yoktur).
"""

from __future__ import annotations

import numpy as np

from ..ortak import etiketlere_cevir

__all__ = ["karsilik_tablosu", "rand_indeksi", "duzeltilmis_rand", "karsilikli_bilgi",
           "normalize_karsilikli_bilgi", "homojenlik_tamlik_v", "saflik",
           "fowlkes_mallows"]


def karsilik_tablosu(gercek, tahmin) -> np.ndarray:
    """Contingency tablosu: satır = gerçek sınıf, sütun = küme."""
    gercek = etiketlere_cevir(gercek)
    tahmin = etiketlere_cevir(tahmin, gercek.size)
    _, gi = np.unique(gercek, return_inverse=True)
    _, ti = np.unique(tahmin, return_inverse=True)
    tablo = np.zeros((gi.max() + 1, ti.max() + 1), dtype=np.int64)
    np.add.at(tablo, (gi, ti), 1)
    return tablo


def _cift(x):
    x = np.asarray(x, dtype=float)
    return x * (x - 1) / 2.0


def rand_indeksi(gercek, tahmin) -> float:
    """Nokta çiftlerinin ne kadarında iki etiketleme "aynı küme / farklı küme" diye uyuşuyor."""
    T = karsilik_tablosu(gercek, tahmin)
    n = T.sum()
    toplam_cift = _cift(n)
    if toplam_cift == 0:
        return 1.0
    ayni_ayni = _cift(T).sum()
    ayni_g = _cift(T.sum(axis=1)).sum()
    ayni_t = _cift(T.sum(axis=0)).sum()
    farkli_farkli = toplam_cift - ayni_g - ayni_t + ayni_ayni
    return float((ayni_ayni + farkli_farkli) / toplam_cift)


def duzeltilmis_rand(gercek, tahmin) -> float:
    """ARI: Rand indeksinin şansa göre düzeltilmiş hali. 0 = rastgele, 1 = aynı.

    Ham Rand indeksi rastgele etiketlemede bile yüksek çıkar (çoğu çift zaten
    "farklı küme"dedir); ARI bunu düzeltir ve negatif olabilir.
    """
    T = karsilik_tablosu(gercek, tahmin)
    n = T.sum()
    toplam = _cift(T).sum()
    a = _cift(T.sum(axis=1)).sum()
    b = _cift(T.sum(axis=0)).sum()
    beklenen = a * b / _cift(n) if n > 1 else 0.0
    maks = (a + b) / 2.0
    if maks == beklenen:
        return 1.0
    return float((toplam - beklenen) / (maks - beklenen))


def karsilikli_bilgi(gercek, tahmin) -> float:
    """MI (nat cinsinden)."""
    T = karsilik_tablosu(gercek, tahmin).astype(float)
    n = T.sum()
    P = T / n
    pg, pt = P.sum(axis=1, keepdims=True), P.sum(axis=0, keepdims=True)
    maske = P > 0
    return float(np.sum(P[maske] * np.log(P[maske] / (pg @ pt)[maske])))


def _entropi(etiketler) -> float:
    _, sayim = np.unique(etiketler, return_counts=True)
    p = sayim / sayim.sum()
    return float(-np.sum(p * np.log(p)))


def normalize_karsilikli_bilgi(gercek, tahmin) -> float:
    """NMI = MI / ortalama(H(gerçek), H(tahmin)) (scikit-learn varsayılanı: aritmetik ortalama)."""
    hg, ht = _entropi(etiketlere_cevir(gercek)), _entropi(etiketlere_cevir(tahmin))
    if hg == 0 and ht == 0:
        return 1.0
    payda = (hg + ht) / 2.0
    return float(karsilikli_bilgi(gercek, tahmin) / payda) if payda > 0 else 0.0


def homojenlik_tamlik_v(gercek, tahmin):
    """(homojenlik, tamlık, V-ölçüsü).

    homojenlik: her küme yalnızca tek bir sınıfın üyelerini mi içeriyor?
    tamlık: bir sınıfın tüm üyeleri aynı kümeye mi düşmüş?
    Her noktayı ayrı kümeye koymak homojenliği 1 yapar ama tamlığı çökertir;
    tek küme bunun tersidir. V-ölçüsü ikisinin harmonik ortalamasıdır.
    """
    gercek = etiketlere_cevir(gercek)
    tahmin = etiketlere_cevir(tahmin, gercek.size)
    hg, ht = _entropi(gercek), _entropi(tahmin)
    mi = karsilikli_bilgi(gercek, tahmin)
    hom = 1.0 if hg == 0 else mi / hg
    tam = 1.0 if ht == 0 else mi / ht
    v = 0.0 if hom + tam == 0 else 2 * hom * tam / (hom + tam)
    return float(hom), float(tam), float(v)


def saflik(gercek, tahmin) -> float:
    """Purity: her kümede çoğunluk sınıfının payı. Sezgisel ama k büyüdükçe şişer."""
    T = karsilik_tablosu(gercek, tahmin)
    return float(T.max(axis=0).sum() / T.sum())


def fowlkes_mallows(gercek, tahmin) -> float:
    """FMI = TP / √((TP+FP)(TP+FN)), nokta çiftleri üzerinden."""
    T = karsilik_tablosu(gercek, tahmin)
    tp = _cift(T).sum()
    tp_fp = _cift(T.sum(axis=0)).sum()
    tp_fn = _cift(T.sum(axis=1)).sum()
    if tp_fp == 0 or tp_fn == 0:
        return 0.0
    return float(tp / np.sqrt(tp_fp * tp_fn))
