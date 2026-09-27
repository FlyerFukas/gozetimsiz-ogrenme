"""Güç dönüşümleri: Box-Cox ve Yeo-Johnson.

Kaynak ders notu: 20-BoxCox_Transformation.pdf.

Amaç çarpık bir dağılımı simetriğe yaklaştırmaktır. λ parametresi,
dönüştürülmüş verinin normal dağılım log-olabilirliğini en büyük yapacak
şekilde seçilir (en çok olabilirlik, MLE). Bu modül λ aramasını SciPy'ye
bağımlı olmadan altın oran aramasıyla yapar; sonuçlar
`testler/test_scipy_sklearn_uyumu.py` içinde scipy.stats ile karşılaştırılır.

UYARI (ders notunda hata): notun Yeo-Johnson örneği λ=0 için negatif
değerlere -ln(-y+1) uygular. Bu yanlıştır: λ=0 iken negatif dalda λ≠2
formülü geçerlidir, yani y=-3 için sonuç -ln(4) değil -7.5'tir.
Ayrıntı: dokuman/KAYNAK-NOTLARI.md.
"""

from __future__ import annotations

import numpy as np

from .ortak import matrise_cevir

__all__ = [
    "box_cox",
    "box_cox_ters",
    "yeo_johnson",
    "yeo_johnson_ters",
    "box_cox_log_olabilirlik",
    "yeo_johnson_log_olabilirlik",
    "lambda_bul",
    "carpiklik",
    "GucDonusturucu",
]

_ESIK = 1e-12   # |λ| bu değerin altındaysa λ = 0 dalı kullanılır


def _dizi(y) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if y.ndim != 1:
        y = y.ravel()
    if y.size == 0:
        raise ValueError("y boş olamaz.")
    return y


def box_cox(y, lam: float) -> np.ndarray:
    """Box-Cox: (y^λ - 1)/λ, λ = 0 ise ln(y). Yalnızca y > 0 için tanımlıdır.

    λ = 1 kaydırma dışında hiçbir şey yapmaz (y - 1), λ = 0.5 karekök
    ailesidir, λ = 0 logaritmadır. Ders notu örneği: y = 4, λ = 0.5 -> 2.
    """
    y = _dizi(y)
    if np.any(y <= 0):
        raise ValueError(
            "Box-Cox yalnızca pozitif değerlerde tanımlıdır; veride "
            f"{int(np.sum(y <= 0))} adet sıfır/negatif değer var. "
            "Yeo-Johnson kullanın ya da bilinçli bir sabit ekleyin."
        )
    if abs(lam) < _ESIK:
        return np.log(y)
    return (np.power(y, lam) - 1.0) / lam


def box_cox_ters(z, lam: float) -> np.ndarray:
    """Box-Cox tersi: (λz + 1)^(1/λ), λ = 0 ise exp(z).

    Model dönüştürülmüş ölçekte tahmin yaptıysa, sonucu yorumlamadan önce
    bu fonksiyonla orijinal ölçeğe dönülür.
    """
    z = _dizi(z)
    if abs(lam) < _ESIK:
        return np.exp(z)
    taban = lam * z + 1.0
    if np.any(taban <= 0):
        raise ValueError("λz + 1 <= 0 olan değerler Box-Cox görüntüsünün dışında.")
    return np.power(taban, 1.0 / lam)


def yeo_johnson(y, lam: float) -> np.ndarray:
    """Yeo-Johnson: Box-Cox'un tüm reel sayılara genişletilmiş hali.

        y >= 0, λ ≠ 0 :  ((y + 1)^λ - 1) / λ
        y >= 0, λ = 0 :  ln(y + 1)
        y <  0, λ ≠ 2 : -((-y + 1)^(2-λ) - 1) / (2 - λ)
        y <  0, λ = 2 : -ln(-y + 1)

    Pozitif ve negatif dallar FARKLI λ koşullarına bağlıdır: pozitif dalda
    logaritma λ = 0'da, negatif dalda λ = 2'de devreye girer.
    """
    y = _dizi(y)
    sonuc = np.empty_like(y)
    poz = y >= 0
    if abs(lam) < _ESIK:
        sonuc[poz] = np.log1p(y[poz])
    else:
        sonuc[poz] = (np.power(y[poz] + 1.0, lam) - 1.0) / lam
    if abs(lam - 2.0) < _ESIK:
        sonuc[~poz] = -np.log1p(-y[~poz])
    else:
        sonuc[~poz] = -(np.power(-y[~poz] + 1.0, 2.0 - lam) - 1.0) / (2.0 - lam)
    return sonuc


def yeo_johnson_ters(z, lam: float) -> np.ndarray:
    """Yeo-Johnson tersi.

        z >= 0, λ ≠ 0 :  (λz + 1)^(1/λ) - 1
        z >= 0, λ = 0 :  exp(z) - 1
        z <  0, λ ≠ 2 :  1 - (1 - (2 - λ)z)^(1/(2-λ))
        z <  0, λ = 2 :  1 - exp(-z)

    Dönüşüm işareti koruduğu için (y >= 0 <=> z >= 0) dal seçimi z'ye göre
    yapılabilir. Ders notunun negatif dal için verdiği ters formülde işaret
    hatası vardır; bkz. KAYNAK-NOTLARI.md.
    """
    z = _dizi(z)
    sonuc = np.empty_like(z)
    poz = z >= 0
    if abs(lam) < _ESIK:
        sonuc[poz] = np.expm1(z[poz])
    else:
        sonuc[poz] = np.power(lam * z[poz] + 1.0, 1.0 / lam) - 1.0
    if abs(lam - 2.0) < _ESIK:
        sonuc[~poz] = -np.expm1(-z[~poz])
    else:
        sonuc[~poz] = 1.0 - np.power(1.0 - (2.0 - lam) * z[~poz], 1.0 / (2.0 - lam))
    return sonuc


def box_cox_log_olabilirlik(y, lam: float) -> float:
    """Box-Cox profil log-olabilirliği (scipy.stats.boxcox_llf ile aynı tanım).

    llf(λ) = (λ - 1) Σ ln y - (n/2) ln σ²(y_λ),  σ² ddof = 0.
    İlk terim dönüşümün Jacobian'ıdır; o olmasa λ = 0'a doğru sahte bir
    ödül oluşurdu.
    """
    y = _dizi(y)
    z = box_cox(y, lam)
    varyans = np.var(z)
    if varyans <= 0:
        return -np.inf
    return float((lam - 1.0) * np.sum(np.log(y)) - y.size / 2.0 * np.log(varyans))


def yeo_johnson_log_olabilirlik(y, lam: float) -> float:
    """Yeo-Johnson profil log-olabilirliği (scipy.stats.yeojohnson_llf ile aynı).

    llf(λ) = -(n/2) ln σ²(y_λ) + (λ - 1) Σ sign(y) ln(|y| + 1)
    """
    y = _dizi(y)
    z = yeo_johnson(y, lam)
    varyans = np.var(z)
    if varyans <= 0:
        return -np.inf
    return float(-y.size / 2.0 * np.log(varyans)
                 + (lam - 1.0) * np.sum(np.sign(y) * np.log1p(np.abs(y))))


def lambda_bul(y, *, yontem: str = "box-cox", aralik=(-5.0, 5.0),
               tolerans: float = 1e-8) -> float:
    """λ'yı en çok olabilirlikle seçer (altın oran araması).

    Log-olabilirlik λ'ya göre pratikte tek tepelidir; altın oran araması
    türev gerektirmeden ve SciPy'siz bu tepeyi bulur.
    """
    y = _dizi(y)
    if yontem == "box-cox":
        f = lambda l: box_cox_log_olabilirlik(y, l)          # noqa: E731
    elif yontem == "yeo-johnson":
        f = lambda l: yeo_johnson_log_olabilirlik(y, l)      # noqa: E731
    else:
        raise ValueError(f"yontem 'box-cox' veya 'yeo-johnson' olmalı; '{yontem}' geldi.")
    if np.ptp(y) == 0:
        raise ValueError("Sabit veride λ tanımsızdır (varyans sıfır).")

    a, b = map(float, aralik)
    oran = (np.sqrt(5.0) - 1.0) / 2.0
    c, d = b - oran * (b - a), a + oran * (b - a)
    fc, fd = f(c), f(d)
    while b - a > tolerans:
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - oran * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + oran * (b - a)
            fd = f(d)
    lam = (a + b) / 2.0
    if min(abs(lam - aralik[0]), abs(lam - aralik[1])) < 1e-3:
        raise ValueError(
            f"En iyi λ arama aralığının sınırına dayandı ({lam:.3f}). "
            "Aralığı genişletin; veri aşırı çarpık olabilir."
        )
    return float(lam)


def carpiklik(y) -> float:
    """Örneklem çarpıklığı (Fisher, yanlılık düzeltmesiz; scipy.stats.skew ile aynı).

    0 simetrik; > 0 sağa (uzun sağ kuyruk); < 0 sola çarpık. Kaba kural:
    |çarpıklık| > 1 belirgin çarpıklıktır ve dönüşüm düşünülmelidir.
    """
    y = _dizi(y)
    m = y - y.mean()
    m2 = np.mean(m**2)
    if m2 == 0:
        return 0.0
    return float(np.mean(m**3) / m2**1.5)


class GucDonusturucu:
    """Sütun bazlı güç dönüşümü (sklearn PowerTransformer karşılığı).

    Her sütun için λ ayrı öğrenilir. `standartlastir=True` ise dönüşüm sonrası
    sıfır ortalama / birim varyans uygulanır.

    ÖNEMLİ: λ bir öğrenilen parametredir. Çapraz doğrulamada tüm veriye
    `fit` edip sonra bölmek sızıntıdır; Pipeline içinde kullanın.
    """

    def __init__(self, yontem: str = "yeo-johnson", standartlastir: bool = True):
        if yontem not in ("box-cox", "yeo-johnson"):
            raise ValueError(f"yontem 'box-cox' veya 'yeo-johnson' olmalı; '{yontem}' geldi.")
        self.yontem = yontem
        self.standartlastir = standartlastir

    def _donustur_sutun(self, sutun, lam):
        return box_cox(sutun, lam) if self.yontem == "box-cox" else yeo_johnson(sutun, lam)

    def fit(self, X, y=None):
        X = matrise_cevir(X)
        self.lambdalar_ = np.array([lambda_bul(X[:, j], yontem=self.yontem)
                                    for j in range(X.shape[1])])
        Z = np.column_stack([self._donustur_sutun(X[:, j], l)
                             for j, l in enumerate(self.lambdalar_)])
        self.ortalama_ = Z.mean(axis=0)
        self.olcek_ = Z.std(axis=0)
        self.olcek_[self.olcek_ == 0] = 1.0
        return self

    def transform(self, X):
        X = matrise_cevir(X)
        Z = np.column_stack([self._donustur_sutun(X[:, j], l)
                             for j, l in enumerate(self.lambdalar_)])
        if self.standartlastir:
            Z = (Z - self.ortalama_) / self.olcek_
        return Z

    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X)

    def inverse_transform(self, Z):
        Z = matrise_cevir(Z, ad="Z")
        if self.standartlastir:
            Z = Z * self.olcek_ + self.ortalama_
        ters = box_cox_ters if self.yontem == "box-cox" else yeo_johnson_ters
        return np.column_stack([ters(Z[:, j], l) for j, l in enumerate(self.lambdalar_)])
