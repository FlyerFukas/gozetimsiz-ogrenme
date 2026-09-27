"""Isolation Forest ile anomali tespiti.

Kaynak ders notu: 26-Isolation_Forest.pdf. Özgün makale: Liu, Ting & Zhou,
"Isolation Forest", ICDM 2008.

Temel fikir: rastgele eksen ve rastgele eşikle bölünen bir ağaçta, anomaliler
normal noktalardan DAHA SIĞ derinlikte yalnız kalır.

    s(x, ψ) = 2^( -E[h(x)] / c(ψ) )
    c(n)    = 2 H(n-1) - 2(n-1)/n,   H(i) ≈ ln(i) + γ,   c(2) = 1, c(1) = 0

Ders notuna eklenen/düzeltilen ayrıntılar:

1. c(·)'nin argümanı: not "n = veri setinin büyüklüğü" diyor. Makalede ve
   scikit-learn'de normalizasyon, her ağacı kurmak için çekilen ALT ÖRNEK
   boyutu ψ ile yapılır (varsayılan ψ = 256). 1 milyon satırlık veride
   c(1 000 000) ile normalize etmek skorları sistematik olarak aşağı çeker.

2. Ağaçlar noktalar "tamamen ayrılana kadar" büyütülmez: yükseklik sınırı
   ⌈log₂ ψ⌉'dir. Sınıra ulaşan ve içinde hâlâ `m` nokta bulunan yaprakta
   yol uzunluğuna c(m) eklenir: "bu noktaları ayırmaya devam etseydik
   ortalama bu kadar daha derine inerdik" tahmini.

3. Skor yorumu: s ≈ 1 güçlü anomali, s ≈ 0.5 belirgin bir ayrışma yok,
   s < 0.5 normal. Not "0 = normal" diyor; s pratikte 0'a inmez (bunun için
   E[h] → ∞ gerekir), normal noktalar tipik olarak 0.3-0.5 bandındadır.

4. scikit-learn işareti TERS çevirir: `score_samples` = -s, `decision_function`
   = score_samples - ofset (contamination="auto" ise ofset = -0.5), ve
   `predict` anomaliye -1 döndürür. Buradaki `anomali_skoru` makaledeki s'dir.
"""

from __future__ import annotations

import numpy as np

from .ortak import matrise_cevir, uretec_al

__all__ = ["ortalama_yol_uzunlugu", "anomali_skoru_hesapla", "IzolasyonOrmani"]

EULER_GAMMA = 0.5772156649015329


def ortalama_yol_uzunlugu(n) -> np.ndarray | float:
    """c(n): n noktalı ikili arama ağacında başarısız aramanın ortalama yol uzunluğu.

    scikit-learn `_average_path_length` ile aynı tanım (test edilir).
    """
    n_dizi = np.asarray(n, dtype=float)
    sonuc = np.zeros_like(n_dizi)
    iki = n_dizi == 2
    buyuk = n_dizi > 2
    sonuc[iki] = 1.0
    m = n_dizi[buyuk]
    sonuc[buyuk] = 2.0 * (np.log(m - 1.0) + EULER_GAMMA) - 2.0 * (m - 1.0) / m
    return float(sonuc) if sonuc.ndim == 0 else sonuc


def anomali_skoru_hesapla(ortalama_yol, psi) -> np.ndarray | float:
    """s = 2^(-E[h(x)] / c(ψ))."""
    c = ortalama_yol_uzunlugu(psi)
    if c == 0:
        raise ValueError("ψ en az 2 olmalı; c(ψ) = 0 ile skor tanımsız.")
    return np.power(2.0, -np.asarray(ortalama_yol, dtype=float) / c)


class _Dugum:
    __slots__ = ("ozellik", "esik", "sol", "sag", "boyut")

    def __init__(self, ozellik=None, esik=None, sol=None, sag=None, boyut=0):
        self.ozellik, self.esik, self.sol, self.sag, self.boyut = ozellik, esik, sol, sag, boyut


def _agac_kur(X, derinlik, sinir, uretec):
    n = X.shape[0]
    if derinlik >= sinir or n <= 1:
        return _Dugum(boyut=n)
    # Yalnızca değişkenliği olan özellikler bölünebilir
    aralik = X.max(axis=0) - X.min(axis=0)
    adaylar = np.where(aralik > 0)[0]
    if adaylar.size == 0:
        return _Dugum(boyut=n)
    q = int(uretec.choice(adaylar))
    alt, ust = X[:, q].min(), X[:, q].max()
    p = uretec.uniform(alt, ust)
    maske = X[:, q] < p
    return _Dugum(q, p, _agac_kur(X[maske], derinlik + 1, sinir, uretec),
                  _agac_kur(X[~maske], derinlik + 1, sinir, uretec), n)


def _yol_uzunlugu(x, dugum, derinlik=0):
    while dugum.sol is not None:
        dugum = dugum.sol if x[dugum.ozellik] < dugum.esik else dugum.sag
        derinlik += 1
    return derinlik + ortalama_yol_uzunlugu(dugum.boyut)


class IzolasyonOrmani:
    """Isolation Forest.

    n_agac: ağaç sayısı (makale: 100 yeterli, skorlar ~100'de yakınsar).
    alt_ornek: ψ, her ağaç için çekilen örnek sayısı (makale: 256).
        Küçük ψ, "swamping" (normali anomali sanma) ve "masking" (anomali
        kümesinin kendini gizlemesi) sorunlarını azaltır.
    kirlilik: tahmini anomali oranı. Verilirse eşik, eğitim skorlarının
        (1 - kirlilik) yüzdeliği olur; verilmezse makaledeki 0.5 eşiği.

    Öğrenilen: agaclar_, psi_, esik_.
    """

    def __init__(self, n_agac: int = 100, *, alt_ornek: int = 256,
                 kirlilik: float | None = None, tohum=None):
        if n_agac < 1:
            raise ValueError("n_agac en az 1 olmalı.")
        if kirlilik is not None and not 0 < kirlilik < 0.5:
            raise ValueError("kirlilik (0, 0.5) aralığında olmalı.")
        self.n_agac = int(n_agac)
        self.alt_ornek = int(alt_ornek)
        self.kirlilik = kirlilik
        self.tohum = tohum

    def fit(self, X, y=None):
        X = matrise_cevir(X)
        n = X.shape[0]
        self.psi_ = min(self.alt_ornek, n)
        if self.psi_ < 2:
            raise ValueError("En az 2 örnek gerekir.")
        sinir = int(np.ceil(np.log2(self.psi_)))
        uretec = uretec_al(self.tohum)
        self.agaclar_ = [
            _agac_kur(X[uretec.choice(n, self.psi_, replace=False)], 0, sinir, uretec)
            for _ in range(self.n_agac)
        ]
        if self.kirlilik is None:
            self.esik_ = 0.5
        else:
            self.esik_ = float(np.quantile(self.anomali_skoru(X), 1.0 - self.kirlilik))
        return self

    def ortalama_yol(self, X) -> np.ndarray:
        """E[h(x)]: tüm ağaçlardaki yol uzunluğunun ortalaması."""
        X = matrise_cevir(X)
        return np.array([np.mean([_yol_uzunlugu(x, a) for a in self.agaclar_]) for x in X])

    def anomali_skoru(self, X) -> np.ndarray:
        """Makaledeki s ∈ (0, 1]; büyük = daha anormal."""
        return anomali_skoru_hesapla(self.ortalama_yol(X), self.psi_)

    def predict(self, X) -> np.ndarray:
        """1 = anomali, 0 = normal. (scikit-learn'ün -1/+1 kodlamasından farklı!)"""
        return (self.anomali_skoru(X) > self.esik_).astype(int)

    def fit_predict(self, X, y=None):
        return self.fit(X).predict(X)
