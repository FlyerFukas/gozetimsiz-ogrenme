"""Bu kütüphanenin sayılarının scikit-learn ve SciPy ile aynı olduğunu doğrular.

Rastgele üretilmiş onlarca senaryo (tohumlar sabit, yani tekrarlanabilir).
"""

from __future__ import annotations

import numpy as np
import pytest

sklearn = pytest.importorskip("sklearn")
scipy = pytest.importorskip("scipy")

from scipy import stats  # noqa: E402
from scipy.cluster.hierarchy import fcluster, linkage  # noqa: E402
from sklearn import metrics as sk  # noqa: E402
from sklearn.cluster import DBSCAN as SkDBSCAN  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.datasets import make_blobs  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.ensemble._iforest import _average_path_length  # noqa: E402
from sklearn.preprocessing import PowerTransformer  # noqa: E402

from gozetimsiz.anomali import ortalama_yol_uzunlugu  # noqa: E402
from gozetimsiz.donusum import (GucDonusturucu, box_cox, box_cox_log_olabilirlik,  # noqa: E402
                                carpiklik, lambda_bul, yeo_johnson,
                                yeo_johnson_log_olabilirlik)
from gozetimsiz.kumeleme import DBSCAN, KOrtalamalar, agaci_kes, baglanti_matrisi  # noqa: E402
from gozetimsiz.metrikler import dis, ic  # noqa: E402
from gozetimsiz.pca import TBA  # noqa: E402

pytestmark = pytest.mark.uyum


def _kume_senaryolari(adet=15):
    cikti = []
    for tohum in range(adet):
        u = np.random.default_rng(tohum)
        n = int(u.integers(40, 200))
        k = int(u.integers(2, 6))
        d = int(u.integers(2, 6))
        X, y = make_blobs(n_samples=n, centers=k, n_features=d,
                          cluster_std=float(u.uniform(0.5, 3.0)), random_state=tohum)
        tahmin = np.where(u.random(n) < 0.7, y, u.integers(0, k, n))
        if np.unique(tahmin).size < 2:
            continue
        cikti.append(pytest.param(X, y, tahmin, id=f"t{tohum}-n{n}-k{k}-d{d}"))
    return cikti


KUMELER = _kume_senaryolari()


# ---------------------------------------------------------------- iç metrikler
@pytest.mark.parametrize("X,y,tahmin", KUMELER)
def test_siluet(X, y, tahmin):
    # Öklid mesafesi ||a||²+||b||²-2ab açılımıyla hesaplanıyor; scikit-learn'le
    # fark kayan nokta düzeyinde (~1e-10) kalıyor. Tolerans bu yüzden 1e-8.
    assert ic.siluet_skoru(X, tahmin) == pytest.approx(sk.silhouette_score(X, tahmin), abs=1e-8)
    np.testing.assert_allclose(ic.siluet_ornekleri(X, tahmin),
                               sk.silhouette_samples(X, tahmin), atol=1e-8)


@pytest.mark.parametrize("X,y,tahmin", KUMELER)
def test_siluet_manhattan(X, y, tahmin):
    assert ic.siluet_skoru(X, tahmin, olcu="manhattan") == pytest.approx(
        sk.silhouette_score(X, tahmin, metric="manhattan"), abs=1e-10)


@pytest.mark.parametrize("X,y,tahmin", KUMELER)
def test_davies_bouldin(X, y, tahmin):
    assert ic.davies_bouldin(X, tahmin) == pytest.approx(
        sk.davies_bouldin_score(X, tahmin), rel=1e-10)


@pytest.mark.parametrize("X,y,tahmin", KUMELER)
def test_calinski_harabasz(X, y, tahmin):
    assert ic.calinski_harabasz(X, tahmin) == pytest.approx(
        sk.calinski_harabasz_score(X, tahmin), rel=1e-10)


def test_siluet_tek_elemanli_kume():
    X = np.array([[0.0, 0], [0.1, 0], [5, 5], [5.1, 5], [20, 20]])
    etiket = np.array([0, 0, 1, 1, 2])
    np.testing.assert_allclose(ic.siluet_ornekleri(X, etiket),
                               sk.silhouette_samples(X, etiket), atol=1e-12)


# ---------------------------------------------------------------- dış metrikler
@pytest.mark.parametrize("X,y,tahmin", KUMELER)
def test_dis_metrikler(X, y, tahmin):
    assert dis.duzeltilmis_rand(y, tahmin) == pytest.approx(sk.adjusted_rand_score(y, tahmin), abs=1e-12)
    assert dis.rand_indeksi(y, tahmin) == pytest.approx(sk.rand_score(y, tahmin), abs=1e-12)
    assert dis.karsilikli_bilgi(y, tahmin) == pytest.approx(sk.mutual_info_score(y, tahmin), abs=1e-12)
    assert dis.normalize_karsilikli_bilgi(y, tahmin) == pytest.approx(
        sk.normalized_mutual_info_score(y, tahmin), abs=1e-12)
    h, c, v = dis.homojenlik_tamlik_v(y, tahmin)
    sh, sc, sv = sk.homogeneity_completeness_v_measure(y, tahmin)
    assert (h, c, v) == pytest.approx((sh, sc, sv), abs=1e-12)
    assert dis.fowlkes_mallows(y, tahmin) == pytest.approx(sk.fowlkes_mallows_score(y, tahmin), abs=1e-12)
    np.testing.assert_array_equal(dis.karsilik_tablosu(y, tahmin),
                                  sk.cluster.contingency_matrix(y, tahmin))


# ---------------------------------------------------------------- K-Means
@pytest.mark.parametrize("X,y,tahmin", KUMELER[:8])
def test_kmeans_wcss_sklearn_ile_ayni_duzeyde(X, y, tahmin):
    """Rastgelelik farklı; en iyi-10 WCSS aynı düzeyde olmalı.

    Örtüşen kümelerde iki uygulama FARKLI ama neredeyse eşit yerel optimumlara
    inebilir (ölçülen: t3'te %0.04, t5'te %0.005 WCSS farkı, ARI 0.98 / 0.85).
    Bu K-Means'in yerel optimum sorununun kendisidir; etiket eşitliği yalnızca
    iyi ayrışmış kümelerde beklenir (bir sonraki test).
    """
    k = np.unique(y).size
    bizim = KOrtalamalar(k, n_baslatma=10, tohum=0).fit(X)
    onlar = KMeans(k, n_init=10, random_state=0).fit(X)
    assert bizim.wcss_ == pytest.approx(onlar.inertia_, rel=1e-3)


@pytest.mark.parametrize("tohum", range(8))
def test_kmeans_ayrik_kumelerde_etiketler_ayni(tohum):
    X, _ = make_blobs(200, centers=4, cluster_std=0.5, random_state=tohum,
                      center_box=(-20, 20))
    bizim = KOrtalamalar(4, n_baslatma=10, tohum=0).fit(X)
    onlar = KMeans(4, n_init=10, random_state=0).fit(X)
    assert bizim.wcss_ == pytest.approx(onlar.inertia_, rel=1e-9)
    assert dis.duzeltilmis_rand(bizim.etiketler_, onlar.labels_) == pytest.approx(1.0)


def test_kmeans_ayni_merkezden_ayni_sonuc():
    """Aynı başlangıç merkezleriyle Lloyd iterasyonları sklearn ile aynı noktaya yakınsar."""
    X, _ = make_blobs(300, centers=4, random_state=5)
    bizim = KOrtalamalar(4, n_baslatma=1, tohum=1).fit(X)
    onlar = KMeans(4, init=bizim.merkezler_, n_init=1).fit(X)
    np.testing.assert_allclose(np.sort(bizim.merkezler_, axis=0),
                               np.sort(onlar.cluster_centers_, axis=0), atol=1e-6)


# ---------------------------------------------------------------- hiyerarşik
@pytest.mark.parametrize("yontem,scipy_adi", [("tekli", "single"), ("tam", "complete"),
                                             ("ortalama", "average"), ("ward", "ward")])
@pytest.mark.parametrize("tohum", range(5))
def test_baglanti_yukseklikleri(yontem, scipy_adi, tohum):
    X = np.random.default_rng(tohum).normal(size=(30, 3))
    bizim = baglanti_matrisi(X, yontem=yontem)
    onlar = linkage(X, method=scipy_adi)
    np.testing.assert_allclose(bizim[:, 2], onlar[:, 2], atol=1e-9)
    np.testing.assert_array_equal(bizim[:, 3], onlar[:, 3])


@pytest.mark.parametrize("yontem,scipy_adi", [("tekli", "single"), ("ward", "ward"),
                                             ("ortalama", "average")])
@pytest.mark.parametrize("k", [2, 3, 5])
def test_agaci_kes_fcluster_ile_ayni(yontem, scipy_adi, k):
    X, _ = make_blobs(60, centers=4, random_state=3)
    bizim = agaci_kes(baglanti_matrisi(X, yontem=yontem), k=k)
    onlar = fcluster(linkage(X, method=scipy_adi), t=k, criterion="maxclust")
    assert dis.duzeltilmis_rand(bizim, onlar) == pytest.approx(1.0)


def test_manhattan_baglanti():
    X = np.random.default_rng(9).normal(size=(25, 4))
    np.testing.assert_allclose(baglanti_matrisi(X, yontem="ortalama", olcu="manhattan")[:, 2],
                               linkage(X, method="average", metric="cityblock")[:, 2], atol=1e-9)


# ---------------------------------------------------------------- DBSCAN
@pytest.mark.parametrize("eps,min_nokta", [(0.3, 5), (0.5, 4), (0.8, 10), (1.5, 3)])
@pytest.mark.parametrize("tohum", range(4))
def test_dbscan_sklearn_ile_ayni(eps, min_nokta, tohum):
    X, _ = make_blobs(200, centers=3, cluster_std=0.6, random_state=tohum)
    X = (X - X.mean(0)) / X.std(0)
    bizim = DBSCAN(eps, min_nokta).fit(X)
    onlar = SkDBSCAN(eps=eps, min_samples=min_nokta).fit(X)
    np.testing.assert_array_equal(bizim.cekirdek_indeksleri_, onlar.core_sample_indices_)
    np.testing.assert_array_equal(bizim.etiketler_ == -1, onlar.labels_ == -1)
    # Çekirdek noktaların kümelenmesi sıradan bağımsızdır, tam örtüşmeli
    c = bizim.cekirdek_indeksleri_
    if c.size:
        assert dis.duzeltilmis_rand(bizim.etiketler_[c], onlar.labels_[c]) == pytest.approx(1.0)


# ---------------------------------------------------------------- PCA
@pytest.mark.parametrize("tohum", range(6))
def test_pca_sklearn_ile_ayni(tohum):
    u = np.random.default_rng(tohum)
    X = u.normal(size=(80, 6)) @ u.normal(size=(6, 6))
    bizim = TBA(4).fit(X)
    onlar = PCA(4).fit(X)
    np.testing.assert_allclose(bizim.aciklanan_varyans_, onlar.explained_variance_, rtol=1e-8)
    np.testing.assert_allclose(bizim.aciklanan_varyans_orani_,
                               onlar.explained_variance_ratio_, rtol=1e-8)
    # İşaret belirsizliği: bileşenleri mutlak değerle karşılaştır
    np.testing.assert_allclose(np.abs(bizim.bilesenler_), np.abs(onlar.components_), atol=1e-7)
    np.testing.assert_allclose(np.abs(bizim.transform(X)), np.abs(onlar.transform(X)), atol=1e-7)


def test_pca_oranla_bilesen_secimi():
    u = np.random.default_rng(0)
    X = u.normal(size=(100, 8)) @ u.normal(size=(8, 8))
    assert TBA(0.9).fit(X).bilesen_sayisi_ == PCA(0.9).fit(X).n_components_


# ---------------------------------------------------------------- güç dönüşümleri
LAMBDALAR = [-1.5, -0.5, 0.0, 0.3, 1.0, 2.0, 2.7]


@pytest.mark.parametrize("lam", LAMBDALAR)
def test_box_cox_ve_llf(lam):
    y = np.random.default_rng(1).lognormal(size=100)
    np.testing.assert_allclose(box_cox(y, lam), stats.boxcox(y, lmbda=lam), rtol=1e-10)
    assert box_cox_log_olabilirlik(y, lam) == pytest.approx(stats.boxcox_llf(lam, y), rel=1e-10)


@pytest.mark.parametrize("lam", LAMBDALAR)
def test_yeo_johnson_ve_llf(lam):
    y = np.random.default_rng(2).normal(size=100) * 3
    np.testing.assert_allclose(yeo_johnson(y, lam), stats.yeojohnson(y, lmbda=lam), rtol=1e-10)
    assert yeo_johnson_log_olabilirlik(y, lam) == pytest.approx(
        stats.yeojohnson_llf(lam, y), rel=1e-10)


@pytest.mark.parametrize("tohum", range(6))
def test_lambda_mle_scipy_ile_ayni(tohum):
    u = np.random.default_rng(tohum)
    y = u.lognormal(sigma=float(u.uniform(0.3, 1.2)), size=200)
    assert lambda_bul(y, yontem="box-cox") == pytest.approx(stats.boxcox(y)[1], abs=1e-4)
    z = u.exponential(size=200) - 0.5
    assert lambda_bul(z, yontem="yeo-johnson") == pytest.approx(stats.yeojohnson(z)[1], abs=1e-4)


@pytest.mark.parametrize("yontem", ["box-cox", "yeo-johnson"])
def test_guc_donusturucu_powertransformer_ile_ayni(yontem):
    X = np.random.default_rng(4).lognormal(size=(150, 3))
    bizim = GucDonusturucu(yontem).fit(X)
    onlar = PowerTransformer(method=yontem).fit(X)
    np.testing.assert_allclose(bizim.lambdalar_, onlar.lambdas_, atol=1e-4)
    np.testing.assert_allclose(bizim.transform(X), onlar.transform(X), atol=1e-3)


def test_carpiklik_scipy_ile_ayni():
    y = np.random.default_rng(3).lognormal(size=300)
    assert carpiklik(y) == pytest.approx(stats.skew(y), rel=1e-10)


# ---------------------------------------------------------------- Isolation Forest
def test_ortalama_yol_uzunlugu_sklearn_ile_ayni():
    n = np.array([1, 2, 3, 5, 10, 256, 1000, 10**6])
    np.testing.assert_allclose(ortalama_yol_uzunlugu(n), _average_path_length(n), rtol=1e-12)
