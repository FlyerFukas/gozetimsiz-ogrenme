"""K-Means (K-Ortalamalar) kümeleme, K-Means++ başlatma ve dirsek yöntemi.

Kaynak ders notu: 22-K_Means_Clustering.pdf.

Algoritma (Lloyd): (1) k merkez başlat, (2) her noktayı en yakın merkeze
ata, (3) merkezleri küme ortalamasına taşı, (2)-(3) değişim durana kadar.

Notla ilgili bir düzeltme: not atama adımında Manhattan mesafesinin de
kullanılabileceğini söylüyor. Güncelleme adımı ORTALAMA aldığı sürece bu
tutarsızdır: ortalama, kare Öklid mesafesini küçülten noktadır; Manhattan
mesafesini küçülten nokta medyandır (K-Medyanlar). Manhattan ile atayıp
ortalamayla güncellemek WCSS'nin monoton azalmasını garanti etmez. Bu yüzden
burada K-Means yalnızca Öklid mesafesiyle tanımlıdır.
"""

from __future__ import annotations

import numpy as np

from ..ortak import ikili_mesafeler, matrise_cevir, uretec_al

__all__ = ["KOrtalamalar", "kmeanspp_baslat", "wcss", "dirsek_noktasi", "dirsek_tarama"]


def wcss(X, etiketler, merkezler) -> float:
    """Küme içi kareler toplamı: Σ_k Σ_{x∈C_k} ||x - μ_k||² (scikit-learn inertia_)."""
    X = matrise_cevir(X)
    merkezler = np.asarray(merkezler, dtype=float)
    etiketler = np.asarray(etiketler)
    return float(np.sum((X - merkezler[etiketler]) ** 2))


def kmeanspp_baslat(X, k: int, *, tohum=None) -> np.ndarray:
    """K-Means++ başlatma (Arthur & Vassilvitskii, 2007).

    İlk merkez rastgele; sonraki her merkez, mevcut en yakın merkeze olan
    KARE mesafeyle orantılı olasılıkla seçilir. Böylece merkezler birbirinden
    uzak başlar ve ders notundaki "rastgele başlatma tuzağı" büyük ölçüde
    önlenir. Beklenen WCSS optimumun O(log k) katıyla sınırlıdır.
    """
    X = matrise_cevir(X)
    n = X.shape[0]
    if not 1 <= k <= n:
        raise ValueError(f"k 1 ile örnek sayısı ({n}) arasında olmalı; {k} geldi.")
    uretec = uretec_al(tohum)
    merkezler = [X[uretec.integers(n)]]
    en_yakin_kare = np.sum((X - merkezler[0]) ** 2, axis=1)
    for _ in range(1, k):
        toplam = en_yakin_kare.sum()
        if toplam == 0:          # tüm noktalar mevcut merkezlerle çakışık
            secilen = uretec.integers(n)
        else:
            secilen = uretec.choice(n, p=en_yakin_kare / toplam)
        merkezler.append(X[secilen])
        en_yakin_kare = np.minimum(en_yakin_kare,
                                   np.sum((X - X[secilen]) ** 2, axis=1))
    return np.array(merkezler)


class KOrtalamalar:
    """K-Means.

    k: küme sayısı.
    baslatma: "k-means++" (varsayılan) veya "rastgele" (veriden k nokta).
    n_baslatma: farklı başlatmalarla kaç kez çalıştırılacağı; en düşük WCSS
        seçilir. Tek çalıştırma yerel minimuma takılabilir.
    maks_iter, tolerans: merkez kayması toleransın altına inince durur.

    Öğrenilen: merkezler_, etiketler_, wcss_ (inertia), iterasyon_sayisi_.

    Varsayımlar ve sınırlar:
      - Kümeleri yaklaşık küresel ve benzer büyüklükte varsayar.
      - Ölçeğe duyarlıdır: önce standartlaştırın.
      - Her noktayı bir kümeye atar; aykırı değer kavramı yoktur ve aykırı
        değerler merkezleri kendine çeker.
    """

    def __init__(self, k: int = 8, *, baslatma: str = "k-means++", n_baslatma: int = 10,
                 maks_iter: int = 300, tolerans: float = 1e-6, tohum=None):
        if baslatma not in ("k-means++", "rastgele"):
            raise ValueError("baslatma 'k-means++' veya 'rastgele' olmalı.")
        if k < 1:
            raise ValueError("k en az 1 olmalı.")
        self.k = int(k)
        self.baslatma = baslatma
        self.n_baslatma = int(n_baslatma)
        self.maks_iter = int(maks_iter)
        self.tolerans = float(tolerans)
        self.tohum = tohum

    def _tek_calistirma(self, X, uretec):
        if self.baslatma == "k-means++":
            merkezler = kmeanspp_baslat(X, self.k, tohum=uretec)
        else:
            merkezler = X[uretec.choice(X.shape[0], self.k, replace=False)].copy()
        for iterasyon in range(1, self.maks_iter + 1):
            etiketler = np.argmin(ikili_mesafeler(X, merkezler), axis=1)
            yeni = merkezler.copy()
            for j in range(self.k):
                uye = X[etiketler == j]
                if len(uye):
                    yeni[j] = uye.mean(axis=0)
                else:
                    # Boş küme: merkezine en uzak noktayı yeni merkez yap
                    uzak = np.argmax(np.min(ikili_mesafeler(X, yeni), axis=1))
                    yeni[j] = X[uzak]
            kayma = np.max(np.linalg.norm(yeni - merkezler, axis=1))
            merkezler = yeni
            if kayma <= self.tolerans:
                break
        etiketler = np.argmin(ikili_mesafeler(X, merkezler), axis=1)
        return merkezler, etiketler, wcss(X, etiketler, merkezler), iterasyon

    def fit(self, X, y=None):
        X = matrise_cevir(X)
        if self.k > X.shape[0]:
            raise ValueError(f"k ({self.k}) örnek sayısından ({X.shape[0]}) büyük olamaz.")
        uretec = uretec_al(self.tohum)
        en_iyi = None
        for _ in range(max(1, self.n_baslatma)):
            sonuc = self._tek_calistirma(X, uretec)
            if en_iyi is None or sonuc[2] < en_iyi[2]:
                en_iyi = sonuc
        self.merkezler_, self.etiketler_, self.wcss_, self.iterasyon_sayisi_ = en_iyi
        return self

    def predict(self, X):
        return np.argmin(ikili_mesafeler(matrise_cevir(X), self.merkezler_), axis=1)

    def fit_predict(self, X, y=None):
        return self.fit(X).etiketler_


def dirsek_tarama(X, k_degerleri=range(1, 11), *, tohum=0, n_baslatma: int = 10) -> np.ndarray:
    """Her k için WCSS; dirsek grafiğinin verisi."""
    X = matrise_cevir(X)
    return np.array([KOrtalamalar(k, tohum=tohum, n_baslatma=n_baslatma).fit(X).wcss_
                     for k in k_degerleri])


def dirsek_noktasi(k_degerleri, wcss_degerleri) -> int:
    """Dirseği sayısal olarak bulur: eğrinin uçlarını birleştiren doğruya en uzak nokta.

    Ders notu dirseği "azalmanın yavaşladığı kırılım noktası" diye tarif eder
    ve gözle okunur. Göz kararı öznel olduğu için burada Kneedle benzeri
    geometrik bir ölçüt kullanılır: eksenler [0, 1]'e normalize edilir, ilk ve
    son noktayı birleştiren doğruya dik uzaklığı en büyük olan k seçilir.

    Dirsek yoksa (eğri düz ya da doğrusal) sonuç anlamsızdır; silhouette
    taramasıyla birlikte yorumlayın.
    """
    k = np.asarray(list(k_degerleri), dtype=float)
    w = np.asarray(wcss_degerleri, dtype=float)
    if k.size != w.size or k.size < 3:
        raise ValueError("En az 3 k değeri ve eşit uzunlukta WCSS gerekir.")
    kn = (k - k.min()) / (np.ptp(k) or 1.0)
    wn = (w - w.min()) / (np.ptp(w) or 1.0)
    # (0,1)-(1,0) çizgisine uzaklık, azalan eğri için: |kn + wn - 1| / √2
    uzaklik = np.abs(kn + wn - 1.0) / np.sqrt(2.0)
    return int(k[np.argmax(uzaklik)])
