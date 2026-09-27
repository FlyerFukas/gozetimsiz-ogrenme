"""Hiyerarşik (birleştirici / agglomerative) kümeleme.

Kaynak ders notu: 24-Hierarchical_Clustering.pdf.

Ders notunda EKSİK olan kritik bir kavram: "en yakın iki küme birleştirilir"
cümlesi, iki KÜME arasındaki mesafenin nasıl tanımlandığını söylemez. Bu
tanıma bağlantı (linkage) yöntemi denir ve sonucu kökten değiştirir:

    tekli    (single)   : en yakın iki üye arasındaki mesafe
                          -> zincirleme etkisi: uzun, ince kümeler üretir
    tam      (complete) : en uzak iki üye arasındaki mesafe
                          -> sıkı, benzer çaplı kümeler; aykırıya duyarlı
    ortalama (average)  : tüm üye çiftlerinin ortalama mesafesi (UPGMA)
    ward                : birleşmenin WCSS'e getirdiği artışı en aza indirir
                          -> K-Means'e en yakın sonuç; scikit-learn varsayılanı

Çıktı SciPy'nin bağlantı matrisi sözleşmesini izler: her satır
[küme_a, küme_b, mesafe, yeni_küme_boyutu]; yeni küme kimliği n + satır_no.
Bu sayede `scipy.cluster.hierarchy.dendrogram` doğrudan çizebilir ve
`testler/test_scipy_sklearn_uyumu.py` birleşme yüksekliklerini SciPy ile
karşılaştırır.

Mesafe güncellemesi Lance-Williams formülüyle yapılır; tek bir O(n²) matris
tutulur, her adımda O(n) güncellenir. Toplam maliyet O(n³) zaman / O(n²)
bellektir. Ders notunun "küçük veri setleri için daha uygun" ifadesinin
sayısal karşılığı budur: n = 10 000 için matris ~800 MB tutar.
"""

from __future__ import annotations

import numpy as np

from ..ortak import ikili_mesafeler, matrise_cevir

__all__ = ["baglanti_matrisi", "agaci_kes", "kofenetik_mesafeler", "HiyerarsikKumeleme"]

_YONTEMLER = ("tekli", "tam", "ortalama", "ward")


def baglanti_matrisi(X, *, yontem: str = "ward", olcu: str = "oklid") -> np.ndarray:
    """Birleştirici kümeleme; (n-1, 4) SciPy uyumlu bağlantı matrisi döndürür.

    ward yalnızca Öklid mesafesiyle anlamlıdır (WCSS artışı Öklid tanımlıdır).
    """
    if yontem not in _YONTEMLER:
        raise ValueError(f"yontem {_YONTEMLER} içinden olmalı; '{yontem}' geldi.")
    if yontem == "ward" and olcu != "oklid":
        raise ValueError("ward bağlantısı yalnızca Öklid mesafesiyle kullanılabilir.")
    X = matrise_cevir(X)
    n = X.shape[0]
    if n < 2:
        raise ValueError("Hiyerarşik kümeleme için en az 2 örnek gerekir.")

    D = ikili_mesafeler(X, olcu=olcu)
    np.fill_diagonal(D, np.inf)
    boyut = np.ones(n, dtype=int)
    kimlik = np.arange(n)            # matris satırının temsil ettiği küme kimliği
    aktif = np.ones(n, dtype=bool)
    Z = np.zeros((n - 1, 4))

    for adim in range(n - 1):
        alt = np.where(aktif[:, None] & aktif[None, :], D, np.inf)
        i, j = np.unravel_index(np.argmin(alt), alt.shape)
        if i > j:
            i, j = j, i
        d_ij = D[i, j]
        a, b = kimlik[i], kimlik[j]
        Z[adim] = [min(a, b), max(a, b), d_ij, boyut[i] + boyut[j]]

        # Lance-Williams: yeni küme i satırında tutulur, j pasifleşir
        ni, nj = boyut[i], boyut[j]
        digerleri = np.where(aktif)[0]
        digerleri = digerleri[(digerleri != i) & (digerleri != j)]
        for k in digerleri:
            dik, djk = D[i, k], D[j, k]
            if yontem == "tekli":
                yeni = min(dik, djk)
            elif yontem == "tam":
                yeni = max(dik, djk)
            elif yontem == "ortalama":
                yeni = (ni * dik + nj * djk) / (ni + nj)
            else:  # ward
                nk = boyut[k]
                toplam = ni + nj + nk
                yeni = np.sqrt(((ni + nk) * dik**2 + (nj + nk) * djk**2
                                - nk * d_ij**2) / toplam)
            D[i, k] = D[k, i] = yeni
        aktif[j] = False
        boyut[i] = ni + nj
        kimlik[i] = n + adim
    return Z


def agaci_kes(Z, *, k: int | None = None, esik: float | None = None) -> np.ndarray:
    """Dendrogramı keserek düz küme etiketleri (0..k-1) üretir.

    k verilirse tam k küme; esik verilirse birleşme mesafesi eşikten büyük
    olan bağlar kesilir (ders notundaki "yatay çizgi" yöntemi).
    """
    Z = np.asarray(Z, dtype=float)
    n = Z.shape[0] + 1
    if (k is None) == (esik is None):
        raise ValueError("k veya esik parametrelerinden tam olarak biri verilmelidir.")
    if k is not None:
        if not 1 <= k <= n:
            raise ValueError(f"k 1 ile {n} arasında olmalı.")
        birlesme_sayisi = n - k
    else:
        birlesme_sayisi = int(np.sum(Z[:, 2] <= esik))

    ebeveyn = np.arange(2 * n - 1)

    def kok(x):
        while ebeveyn[x] != x:
            ebeveyn[x] = ebeveyn[ebeveyn[x]]
            x = ebeveyn[x]
        return x

    for adim in range(birlesme_sayisi):
        a, b = int(Z[adim, 0]), int(Z[adim, 1])
        ebeveyn[kok(a)] = n + adim
        ebeveyn[kok(b)] = n + adim
    kokler = np.array([kok(i) for i in range(n)])
    _, etiketler = np.unique(kokler, return_inverse=True)
    return etiketler


def kofenetik_mesafeler(Z) -> np.ndarray:
    """Her nokta çifti için birleştikleri yükseklik, (n, n) matris.

    Orijinal mesafelerle korelasyonu (kofenetik korelasyon) dendrogramın
    veriyi ne kadar sadık temsil ettiğini ölçer; 1'e yakın iyidir.
    """
    Z = np.asarray(Z, dtype=float)
    n = Z.shape[0] + 1
    uyeler = {i: [i] for i in range(n)}
    C = np.zeros((n, n))
    for adim, (a, b, d, _) in enumerate(Z):
        sol, sag = uyeler.pop(int(a)), uyeler.pop(int(b))
        for p in sol:
            C[p, sag] = d
            C[sag, p] = d
        uyeler[n + adim] = sol + sag
    return C


class HiyerarsikKumeleme:
    """Birleştirici hiyerarşik kümeleme, sklearn tarzı arayüz.

    k veya esik'ten biri verilir. Öğrenilen: baglanti_ (Z), etiketler_.
    """

    def __init__(self, k: int | None = 2, *, esik: float | None = None,
                 yontem: str = "ward", olcu: str = "oklid"):
        self.k = None if esik is not None else k
        self.esik = esik
        self.yontem = yontem
        self.olcu = olcu

    def fit(self, X, y=None):
        self.baglanti_ = baglanti_matrisi(X, yontem=self.yontem, olcu=self.olcu)
        self.etiketler_ = agaci_kes(self.baglanti_, k=self.k, esik=self.esik)
        return self

    def fit_predict(self, X, y=None):
        return self.fit(X).etiketler_
