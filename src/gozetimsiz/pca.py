"""Temel Bileşenler Analizi (PCA).

Kaynak ders notu: 21-Principal_Component_Analysis.pdf. Notun adımları
birebir izlenir: (1) standartlaştır, (2) kovaryans matrisi (n-1 ile),
(3) özdeğer ayrışımı, (4) özdeğerleri büyükten küçüğe sırala ve ilk k
özvektörü seç, (5) Z = X · W ile izdüşüm.

Ders notunda eksik kalan kısım: notun son cümlesi ("toplam varyansın büyük bir
kısmını (örneğin ...") PDF'in kendisinde yarım kalıyor. Bileşen sayısı seçimi
ölçütleri (kümülatif açıklanan varyans eşiği, Kaiser, dirsek) bu yüzden
standart literatürden eklenmiştir: `bilesen_sayisi_sec`.

Bir düzeltme: not PCA için "bilgi kaybı olmadan boyut indirgeme" diyor. Bu
yalnızca atılan bileşenlerin özdeğeri tam sıfırsa doğrudur; genelde kayıp,
atılan özdeğerlerin toplamına eşittir ve `yeniden_yapilandirma_hatasi` bunu
ölçer.
"""

from __future__ import annotations

import numpy as np

from .ortak import matrise_cevir

__all__ = ["TBA", "bilesen_sayisi_sec", "kovaryans_matrisi"]


def kovaryans_matrisi(X) -> np.ndarray:
    """Örneklem kovaryans matrisi, (n - 1) paydalı (ders notundaki tanım)."""
    X = matrise_cevir(X)
    if X.shape[0] < 2:
        raise ValueError("Kovaryans için en az 2 örnek gerekir.")
    merkez = X - X.mean(axis=0)
    return merkez.T @ merkez / (X.shape[0] - 1)


def bilesen_sayisi_sec(aciklanan_varyans, *, yontem: str = "esik",
                       esik: float = 0.95) -> int:
    """Kaç bileşen tutulmalı?

    yontem:
        "esik"   kümülatif açıklanan varyans oranı `esik`i geçen ilk k
                 (tipik 0.90-0.99; görselleştirme için 2-3 bileşen ayrıca)
        "kaiser" özdeğeri 1'den büyük bileşenler. Yalnızca STANDARTLAŞTIRILMIŞ
                 veride anlamlıdır (bir değişkenin varyansı = 1 ölçütü).
        "dirsek" ardışık açıklanan varyans farkının en çok düştüğü nokta

    aciklanan_varyans: bileşen başına özdeğerler (büyükten küçüğe).
    """
    ozdeger = np.asarray(aciklanan_varyans, dtype=float)
    if ozdeger.ndim != 1 or ozdeger.size == 0:
        raise ValueError("aciklanan_varyans boş olmayan 1 boyutlu dizi olmalı.")
    oran = ozdeger / ozdeger.sum()
    if yontem == "esik":
        if not 0 < esik <= 1:
            raise ValueError("esik (0, 1] aralığında olmalı.")
        return int(np.searchsorted(np.cumsum(oran), esik - 1e-12) + 1)
    if yontem == "kaiser":
        return max(1, int(np.sum(ozdeger > 1.0)))
    if yontem == "dirsek":
        if ozdeger.size < 3:
            return 1
        ikinci_fark = np.diff(oran, 2)
        return int(np.argmax(ikinci_fark) + 2)
    raise ValueError(f"yontem 'esik', 'kaiser' veya 'dirsek' olmalı; '{yontem}' geldi.")


class TBA:
    """Temel Bileşenler Analizi (PCA), özdeğer ayrışımıyla.

    n_bilesen: int, (0, 1) aralığında oran (ör. 0.95 = varyansın %95'i),
               ya da None (hepsi).
    standartlastir: True ise ders notunun 1. adımı uygulanır (z-skoru).
               Özellikler farklı birimdeyse (TL ve yaş gibi) ZORUNLU; aksi
               halde büyük ölçekli özellik ilk bileşeni tek başına ele geçirir.

    Öğrenilen öznitelikler (scikit-learn adlarıyla eşlenik):
        bilesenler_              (k, d) özvektörler  ~ components_
        aciklanan_varyans_       (k,)   özdeğerler   ~ explained_variance_
        aciklanan_varyans_orani_ (k,)                ~ explained_variance_ratio_
        ortalama_, olcek_

    İşaret belirsizliği: bir özvektörün -1 katı da özvektördür. Sonuçların
    kararlı olması için her bileşenin mutlak değerce en büyük yükü pozitif
    yapılır. Başka bir kütüphaneyle karşılaştırırken işaretleri hizalayın.
    """

    def __init__(self, n_bilesen=None, *, standartlastir: bool = False):
        self.n_bilesen = n_bilesen
        self.standartlastir = standartlastir

    def fit(self, X, y=None):
        X = matrise_cevir(X)
        n, d = X.shape
        self.ortalama_ = X.mean(axis=0)
        self.olcek_ = X.std(axis=0, ddof=1) if self.standartlastir else np.ones(d)
        if np.any(self.olcek_ == 0):
            raise ValueError("Sabit sütun var; standartlaştırma sıfıra bölme olur. Önce çıkarın.")
        Xs = (X - self.ortalama_) / self.olcek_

        C = Xs.T @ Xs / (n - 1)
        ozdeger, ozvektor = np.linalg.eigh(C)          # simetrik matris: eigh
        sira = np.argsort(ozdeger)[::-1]
        ozdeger = np.clip(ozdeger[sira], 0.0, None)
        ozvektor = ozvektor[:, sira]
        # İşaret sabitleme
        isaret = np.sign(ozvektor[np.argmax(np.abs(ozvektor), axis=0), range(d)])
        isaret[isaret == 0] = 1.0
        ozvektor = ozvektor * isaret

        self.tum_ozdegerler_ = ozdeger
        k = self._k_belirle(ozdeger, n, d)
        self.bilesen_sayisi_ = k
        self.bilesenler_ = ozvektor[:, :k].T
        self.aciklanan_varyans_ = ozdeger[:k]
        toplam = ozdeger.sum()
        self.aciklanan_varyans_orani_ = (ozdeger[:k] / toplam if toplam > 0
                                         else np.zeros(k))
        return self

    def _k_belirle(self, ozdeger, n, d):
        ust = min(n, d)
        if self.n_bilesen is None:
            return ust
        if isinstance(self.n_bilesen, float) and 0 < self.n_bilesen < 1:
            return min(ust, bilesen_sayisi_sec(ozdeger, yontem="esik",
                                               esik=self.n_bilesen))
        k = int(self.n_bilesen)
        if not 1 <= k <= ust:
            raise ValueError(f"n_bilesen 1 ile {ust} arasında olmalı; {k} geldi.")
        return k

    def transform(self, X):
        """Z = X_s · Wᵀ (ders notundaki Z = X · W)."""
        X = matrise_cevir(X)
        return ((X - self.ortalama_) / self.olcek_) @ self.bilesenler_.T

    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X)

    def inverse_transform(self, Z):
        """İzdüşümden orijinal uzaya geri dönüş. k < d ise kayıplıdır."""
        Z = matrise_cevir(Z, ad="Z")
        return (Z @ self.bilesenler_) * self.olcek_ + self.ortalama_

    def yeniden_yapilandirma_hatasi(self, X) -> float:
        """Standartlaştırılmış uzayda ortalama kare yeniden yapılandırma hatası.

        Eğitim verisinde bu değer, atılan özdeğerlerin toplamı × (n-1)/n'ye
        eşittir: "bilgi kaybı" tam olarak budur. Aykırı değer tespiti için de
        kullanılır: normal örnekler iyi, anomaliler kötü yeniden yapılandırılır.
        """
        X = matrise_cevir(X)
        Xs = (X - self.ortalama_) / self.olcek_
        geri = Xs @ self.bilesenler_.T @ self.bilesenler_
        return float(np.mean(np.sum((Xs - geri) ** 2, axis=1)))

    @property
    def kumulatif_varyans_orani_(self):
        return np.cumsum(self.aciklanan_varyans_orani_)
