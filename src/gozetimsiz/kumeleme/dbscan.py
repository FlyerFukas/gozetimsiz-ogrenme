"""DBSCAN: yoğunluk tabanlı kümeleme ve gürültü tespiti.

Kaynak ders notu: 25-DBScan_Algorithm.pdf.

Tanımlar (notla aynı):
    N_ε(p) = {q : dist(p, q) <= ε}
    çekirdek (core)  : |N_ε(p)| >= minPts
    sınır (border)   : çekirdek değil ama bir çekirdeğin ε-komşuluğunda
    gürültü (noise)  : hiçbir çekirdeğin komşuluğunda değil -> etiket -1

Notta belirsiz kalan ayrıntı: |N_ε(p)| sayımına p'nin KENDİSİ dahil mi?
Orijinal makale (Ester vd., 1996) ve scikit-learn dahil eder. Burada da
dahildir; yani minPts = 1 her noktayı çekirdek yapar. Bu ayrıntı, başka bir
kaynaktaki minPts değerini kopyalarken sonucu bir birim kaydırabilir.

Sınır noktası belirsizliği: iki kümenin çekirdeklerine birden komşu olan bir
sınır noktası, hangi küme önce genişlerse ona atanır. Bu yüzden DBSCAN
yalnızca sınır noktalarında sıraya bağlıdır; çekirdek ve gürültü etiketleri
sıradan bağımsızdır.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from ..ortak import ikili_mesafeler, matrise_cevir

__all__ = ["DBSCAN", "k_mesafe_egrisi", "eps_oner", "GURULTU"]

GURULTU = -1


def k_mesafe_egrisi(X, k: int, *, olcu: str = "oklid") -> np.ndarray:
    """Her noktanın k. en yakın komşusuna mesafesi, büyükten küçüğe sıralı.

    ε seçiminin standart yolu: k = minPts alınır (nokta kendisi dahil
    sayıldığı için kendinden sonraki k-1. komşu), eğri çizilir ve keskin
    kırılım noktası ε olarak okunur. Ders notu ε seçiminin zor olduğunu
    söylüyor ama yöntem vermiyor; bu fonksiyon o boşluğu doldurur.
    """
    X = matrise_cevir(X)
    if not 1 <= k <= X.shape[0]:
        raise ValueError(f"k 1 ile {X.shape[0]} arasında olmalı.")
    D = ikili_mesafeler(X, olcu=olcu)
    D.sort(axis=1)                    # D[:, 0] = 0 (kendisi)
    return np.sort(D[:, k - 1])[::-1]


def eps_oner(X, min_nokta: int, *, olcu: str = "oklid") -> float:
    """k-mesafe eğrisinin dirseğini (doğruya en uzak nokta) ε önerisi olarak verir.

    Bir başlangıç noktasıdır, cevap değildir. Yoğunluğu farklı kümeler
    varsa tek bir ε hepsine uymaz; o durumda HDBSCAN düşünün.
    """
    egri = k_mesafe_egrisi(X, min_nokta, olcu=olcu)
    if egri.size < 3 or np.ptp(egri) == 0:
        return float(egri[0])
    x = np.linspace(0.0, 1.0, egri.size)
    y = (egri - egri.min()) / np.ptp(egri)
    uzaklik = np.abs(x + y - 1.0) / np.sqrt(2.0)
    return float(egri[np.argmax(uzaklik)])


class DBSCAN:
    """DBSCAN.

    eps: komşuluk yarıçapı (ε).
    min_nokta: çekirdek olmak için gereken en az komşu sayısı (minPts),
        noktanın kendisi dahil. Kural: minPts >= boyut + 1; gürültülü
        veride 2 × boyut iyi bir başlangıçtır.

    Öğrenilen:
        etiketler_         küme kimlikleri, gürültü = -1
        cekirdek_indeksleri_
        nokta_tipleri_     "cekirdek" / "sinir" / "gurultu"

    Ölçeğe duyarlıdır: ε tek bir mesafe eşiği olduğu için özellikler aynı
    ölçekte olmalı.
    """

    def __init__(self, eps: float = 0.5, min_nokta: int = 5, *, olcu: str = "oklid"):
        if eps <= 0:
            raise ValueError("eps pozitif olmalı.")
        if min_nokta < 1:
            raise ValueError("min_nokta en az 1 olmalı.")
        self.eps = float(eps)
        self.min_nokta = int(min_nokta)
        self.olcu = olcu

    def fit(self, X, y=None):
        X = matrise_cevir(X)
        n = X.shape[0]
        D = ikili_mesafeler(X, olcu=self.olcu)
        komsular = [np.where(D[i] <= self.eps)[0] for i in range(n)]
        cekirdek = np.array([len(k) >= self.min_nokta for k in komsular])

        etiketler = np.full(n, GURULTU, dtype=int)
        kume = 0
        for i in range(n):
            if etiketler[i] != GURULTU or not cekirdek[i]:
                continue
            # Yeni küme: i çekirdeğinden yoğunlukla erişilebilen her şey
            etiketler[i] = kume
            kuyruk = deque(komsular[i])
            while kuyruk:
                q = kuyruk.popleft()
                if etiketler[q] == GURULTU:
                    etiketler[q] = kume
                    if cekirdek[q]:            # yalnızca çekirdekler genişletir
                        kuyruk.extend(komsular[q])
            kume += 1

        tipler = np.where(cekirdek, "cekirdek",
                          np.where(etiketler == GURULTU, "gurultu", "sinir"))
        self.etiketler_ = etiketler
        self.cekirdek_indeksleri_ = np.where(cekirdek)[0]
        self.nokta_tipleri_ = tipler
        self.kume_sayisi_ = kume
        return self

    def fit_predict(self, X, y=None):
        return self.fit(X).etiketler_
