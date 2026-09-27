"""İç (internal) kümeleme metrikleri: etiket gerektirmez.

Kaynak ders notu: 23-Clustering_Performance_Metrics.pdf. Notun üç metriği
burada; tanımlar scikit-learn ile birebir aynıdır ve
`testler/test_scipy_sklearn_uyumu.py` bunu doğrular.

    siluet_skoru         [-1, 1]  yüksek iyi
    davies_bouldin       [0, ∞)   DÜŞÜK iyi
    calinski_harabasz    [0, ∞)   yüksek iyi

HEPSİNİN ORTAK KÖR NOKTASI (notta yok, en önemli uyarı): bu üç metrik de
kümeleri dışbükey/küresel varsayar, çünkü merkeze veya ortalama mesafeye
dayanır. DBSCAN'in iç içe halkalar gibi doğru bulduğu küresel olmayan
kümeler bu metriklerde KÖTÜ puan alır; K-Means'in yanlış ama küresel
bölmesi İYİ puan alır. `testler/test_ic_metrikler.py::TestKuresellikYanliligi`
bunu ölçerek gösterir. Yani iç metrikler "hangi algoritma" sorusunu değil,
"aynı algoritmada hangi k" sorusunu yanıtlamak için güvenilirdir.
"""

from __future__ import annotations

import numpy as np

from ..ortak import etiketlere_cevir, ikili_mesafeler, matrise_cevir

__all__ = ["siluet_ornekleri", "siluet_skoru", "davies_bouldin", "calinski_harabasz",
           "gurultuyu_ayikla"]


def gurultuyu_ayikla(X, etiketler, gurultu=-1):
    """DBSCAN'in -1 etiketli gürültü noktalarını metrik hesabından çıkarır.

    Gürültüyü tek bir "küme" saymak metrikleri anlamsız biçimde bozar
    (dağınık noktalardan oluşan dev bir küme). Ama ayıklamanın da bir
    bedeli var: gürültü oranı yüksekse metrik iyimserleşir. Gürültü oranını
    her zaman metrikle birlikte raporlayın.
    """
    X = matrise_cevir(X)
    etiketler = etiketlere_cevir(etiketler, X.shape[0])
    maske = etiketler != gurultu
    return X[maske], etiketler[maske]


def _kontrol(X, etiketler):
    X = matrise_cevir(X)
    etiketler = etiketlere_cevir(etiketler, X.shape[0])
    siniflar, ters = np.unique(etiketler, return_inverse=True)
    k = siniflar.size
    if not 2 <= k <= X.shape[0] - 1:
        raise ValueError(
            f"Küme sayısı 2 ile n-1 = {X.shape[0] - 1} arasında olmalı; {k} küme var. "
            "Tek küme veya her noktanın ayrı küme olduğu durumda metrik tanımsızdır."
        )
    return X, ters, k


def siluet_ornekleri(X, etiketler, *, olcu: str = "oklid") -> np.ndarray:
    """Her nokta için s(i) = (b - a) / max(a, b).

    a(i): kendi kümesindeki diğer noktalara ortalama mesafe.
    b(i): diğer kümeler arasında ortalama mesafesi EN KÜÇÜK olan kümeye
          ortalama mesafe (en yakın komşu küme).
    Tek elemanlı kümedeki nokta için s(i) = 0 kabul edilir (Rousseeuw, 1987).
    """
    X, ters, k = _kontrol(X, etiketler)
    D = ikili_mesafeler(X, olcu=olcu)
    n = X.shape[0]
    boyutlar = np.bincount(ters, minlength=k)
    # Her nokta için her kümeye mesafe toplamı: (n, k)
    toplamlar = np.zeros((n, k))
    for j in range(k):
        toplamlar[:, j] = D[:, ters == j].sum(axis=1)
    kendi = boyutlar[ters]
    a = np.where(kendi > 1, toplamlar[np.arange(n), ters] / np.maximum(kendi - 1, 1), 0.0)
    ortalamalar = toplamlar / boyutlar[None, :]
    ortalamalar[np.arange(n), ters] = np.inf
    b = ortalamalar.min(axis=1)
    s = (b - a) / np.maximum(a, b)
    s[kendi == 1] = 0.0
    return np.nan_to_num(s)


def siluet_skoru(X, etiketler, *, olcu: str = "oklid") -> float:
    """Ortalama silhouette. Maliyet O(n²) bellek; büyük veride örnekleyin.

    Kaba yorum (Kaufman & Rousseeuw): > 0.70 güçlü, 0.50-0.70 makul,
    0.25-0.50 zayıf/yapay olabilir, < 0.25 anlamlı yapı yok.
    """
    return float(np.mean(siluet_ornekleri(X, etiketler, olcu=olcu)))


def davies_bouldin(X, etiketler) -> float:
    """DB = (1/k) Σ_i max_{j≠i} (S_i + S_j) / ||μ_i - μ_j||.

    S_i: kümedeki noktaların merkeze ortalama Öklid mesafesi (kare DEĞİL).
    Düşük iyi; 0 alt sınırdır. Ders notunun uyarısı doğru: k büyüdükçe DB
    genellikle düşer, bu yüzden tek başına k seçimi için kullanılmamalı.
    """
    X, ters, k = _kontrol(X, etiketler)
    merkezler = np.array([X[ters == j].mean(axis=0) for j in range(k)])
    S = np.array([np.mean(np.linalg.norm(X[ters == j] - merkezler[j], axis=1))
                  for j in range(k)])
    M = ikili_mesafeler(merkezler)
    with np.errstate(divide="ignore", invalid="ignore"):
        R = (S[:, None] + S[None, :]) / M
    np.fill_diagonal(R, -np.inf)
    R[~np.isfinite(R) & (R != -np.inf)] = 0.0   # çakışık merkez (0/0) -> 0
    return float(np.mean(R.max(axis=1)))


def calinski_harabasz(X, etiketler) -> float:
    """CH = [B / (k-1)] / [W / (n-k)]  (Variance Ratio Criterion).

    B = Σ_i |C_i| ||μ_i - μ||²  (kümeler arası dağılım)
    W = Σ_i Σ_{x∈C_i} ||x - μ_i||² = WCSS  (küme içi dağılım)
    Yüksek iyi. W = 0 (her küme tek noktalı / çakışık) ise 1.0 döner
    (scikit-learn sözleşmesi).
    """
    X, ters, k = _kontrol(X, etiketler)
    n = X.shape[0]
    genel = X.mean(axis=0)
    B = W = 0.0
    for j in range(k):
        uye = X[ters == j]
        mu = uye.mean(axis=0)
        B += len(uye) * np.sum((mu - genel) ** 2)
        W += np.sum((uye - mu) ** 2)
    if W == 0:
        return 1.0
    return float(B * (n - k) / (W * (k - 1)))
