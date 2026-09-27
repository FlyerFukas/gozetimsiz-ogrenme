"""Dönüşüm, PCA, kümeleme ve anomali algoritmalarının birim testleri."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.datasets import make_blobs

from gozetimsiz.anomali import IzolasyonOrmani
from gozetimsiz.donusum import (GucDonusturucu, box_cox, carpiklik, lambda_bul,
                                yeo_johnson, yeo_johnson_ters)
from gozetimsiz.kumeleme import (DBSCAN, HiyerarsikKumeleme, KOrtalamalar, agaci_kes,
                                 baglanti_matrisi, eps_oner, k_mesafe_egrisi,
                                 kmeanspp_baslat, kofenetik_mesafeler, wcss)
from gozetimsiz.metrikler.dis import duzeltilmis_rand
from gozetimsiz.pca import TBA, bilesen_sayisi_sec, kovaryans_matrisi


class TestDonusum:
    def test_carpik_veriyi_simetrik_yapar(self):
        y = np.random.default_rng(0).lognormal(sigma=1.0, size=2000)
        assert carpiklik(y) > 2
        lam = lambda_bul(y)
        assert abs(lam) < 0.1, "lognormal veride en iyi λ ≈ 0 (log)"
        assert abs(carpiklik(box_cox(y, lam))) < 0.1

    @pytest.mark.parametrize("lam", [-1.0, 0.0, 0.5, 1.0, 2.0, 3.0])
    def test_yeo_johnson_tersinir(self, lam):
        y = np.linspace(-5, 5, 41)
        np.testing.assert_allclose(yeo_johnson_ters(yeo_johnson(y, lam), lam), y, atol=1e-9)

    def test_yeo_johnson_monoton_ve_isaret_korur(self):
        y = np.linspace(-5, 5, 101)
        for lam in (-1, 0, 1, 2, 3):
            z = yeo_johnson(y, lam)
            assert np.all(np.diff(z) > 0)
            assert np.array_equal(np.sign(z), np.sign(y))

    def test_lambda_bir_kimlige_yakin(self):
        """λ = 1'de Yeo-Johnson pozitiflerde kimliktir: (y+1) - 1 = y."""
        y = np.array([0.0, 1, 2, 5])
        np.testing.assert_allclose(yeo_johnson(y, 1.0), y)

    def test_donusturucu_tersinir(self):
        X = np.random.default_rng(1).lognormal(size=(100, 2))
        d = GucDonusturucu("box-cox").fit(X)
        Z = d.transform(X)
        np.testing.assert_allclose(Z.mean(0), 0, atol=1e-10)
        np.testing.assert_allclose(Z.std(0), 1, atol=1e-10)
        np.testing.assert_allclose(d.inverse_transform(Z), X, rtol=1e-8)

    def test_sabit_veri_hata(self):
        with pytest.raises(ValueError, match="Sabit"):
            lambda_bul(np.ones(10))

    def test_gecersiz_yontem(self):
        with pytest.raises(ValueError):
            GucDonusturucu("log")


class TestPCA:
    def test_kovaryans_numpy_ile_ayni(self):
        X = np.random.default_rng(0).normal(size=(30, 4))
        np.testing.assert_allclose(kovaryans_matrisi(X), np.cov(X, rowvar=False))

    def test_standartlastirma_olcek_etkisi(self):
        """Ölçeklemeden, büyük birimli özellik ilk bileşeni ele geçirir."""
        u = np.random.default_rng(0)
        X = np.column_stack([u.normal(0, 1000, 200), u.normal(0, 1, 200)])
        ham = TBA().fit(X)
        std = TBA(standartlastir=True).fit(X)
        assert abs(ham.bilesenler_[0, 0]) > 0.999
        assert std.aciklanan_varyans_orani_[0] < 0.7

    def test_tam_bilesen_kayipsiz(self):
        X = np.random.default_rng(1).normal(size=(40, 3))
        t = TBA().fit(X)
        np.testing.assert_allclose(t.inverse_transform(t.transform(X)), X, atol=1e-10)
        assert t.kumulatif_varyans_orani_[-1] == pytest.approx(1.0)

    def test_bilesen_sayisi_sec(self):
        oz = np.array([5.0, 3.0, 1.5, 0.3, 0.2])
        assert bilesen_sayisi_sec(oz, esik=0.8) == 2        # 5+3 = 8/10
        assert bilesen_sayisi_sec(oz, esik=0.95) == 3
        assert bilesen_sayisi_sec(oz, yontem="kaiser") == 3
        with pytest.raises(ValueError):
            bilesen_sayisi_sec(oz, yontem="bilinmeyen")

    def test_gecersiz_bilesen_sayisi(self):
        with pytest.raises(ValueError, match="n_bilesen"):
            TBA(10).fit(np.random.default_rng(0).normal(size=(20, 3)))

    def test_anomali_yeniden_yapilandirma(self):
        """Düzleme yakın veride, düzlem dışı nokta daha kötü yeniden yapılandırılır."""
        u = np.random.default_rng(2)
        t = u.normal(size=(200, 2))
        X = np.column_stack([t, t @ [1.0, -1.0] + u.normal(0, 0.01, 200)])
        model = TBA(2).fit(X)
        normal = model.yeniden_yapilandirma_hatasi(X[:1])
        aykiri = model.yeniden_yapilandirma_hatasi(np.array([[0.0, 0.0, 5.0]]))
        assert aykiri > 100 * normal


class TestKMeans:
    def test_wcss_elle(self):
        X = np.array([[0.0], [2.0], [10.0]])
        assert wcss(X, [0, 0, 1], [[1.0], [10.0]]) == pytest.approx(2.0)

    def test_kmeanspp_benzersiz_uzak_merkezler(self):
        X, _ = make_blobs(300, centers=5, cluster_std=0.3, random_state=0)
        M = kmeanspp_baslat(X, 5, tohum=0)
        assert M.shape == (5, 2)
        assert len({tuple(m) for m in M}) == 5

    def test_tohum_tekrarlanabilir(self):
        X, _ = make_blobs(100, centers=3, random_state=0)
        a = KOrtalamalar(3, tohum=7).fit_predict(X)
        b = KOrtalamalar(3, tohum=7).fit_predict(X)
        assert np.array_equal(a, b)

    def test_predict_en_yakin_merkez(self):
        X, _ = make_blobs(100, centers=3, random_state=0)
        m = KOrtalamalar(3, tohum=0).fit(X)
        assert np.array_equal(m.predict(m.merkezler_), [0, 1, 2])

    def test_aykiri_deger_merkezi_ceker(self):
        """K-Means'te gürültü kavramı yok: tek aykırı değer bir merkezi kendine çeker."""
        X = np.vstack([np.random.default_rng(0).normal(0, 0.1, (50, 2)),
                       np.random.default_rng(1).normal(5, 0.1, (50, 2)), [[100, 100]]])
        m = KOrtalamalar(2, tohum=0).fit(X)
        assert np.max(np.linalg.norm(m.merkezler_, axis=1)) > 7

    def test_k_ornekten_buyuk(self):
        with pytest.raises(ValueError):
            KOrtalamalar(10).fit(np.zeros((5, 2)))


class TestHiyerarsik:
    def test_kucuk_ornek_elle(self):
        """1B: [0, 1, 5] -> önce (0,1) d=1, sonra tekli: 4, tam: 5."""
        X = np.array([[0.0], [1.0], [5.0]])
        assert baglanti_matrisi(X, yontem="tekli")[:, 2].tolist() == [1.0, 4.0]
        assert baglanti_matrisi(X, yontem="tam")[:, 2].tolist() == [1.0, 5.0]
        assert baglanti_matrisi(X, yontem="ortalama")[:, 2].tolist() == [1.0, 4.5]

    def test_yukseklikler_monoton(self):
        X = np.random.default_rng(0).normal(size=(25, 2))
        for yontem in ("tekli", "tam", "ortalama", "ward"):
            assert np.all(np.diff(baglanti_matrisi(X, yontem=yontem)[:, 2]) >= -1e-12)

    def test_esikle_kesme(self):
        X = np.array([[0.0], [1.0], [10.0], [11.0]])
        Z = baglanti_matrisi(X, yontem="tekli")
        assert len(set(agaci_kes(Z, esik=2.0))) == 2
        assert len(set(agaci_kes(Z, esik=100.0))) == 1

    def test_kofenetik(self):
        X = np.array([[0.0], [1.0], [5.0]])
        C = kofenetik_mesafeler(baglanti_matrisi(X, yontem="tekli"))
        assert C[0, 1] == 1.0 and C[0, 2] == 4.0 and C[1, 2] == 4.0

    def test_sinif_arayuzu(self):
        """Bu veride iki blob hafif örtüşüyor; gerçek etiketle ARI 0.966.

        scikit-learn AgglomerativeClustering de tam olarak aynı kümelemeyi bulur.
        """
        from sklearn.cluster import AgglomerativeClustering
        X, y = make_blobs(90, centers=3, cluster_std=0.5, random_state=0)
        bizim = HiyerarsikKumeleme(3).fit_predict(X)
        assert duzeltilmis_rand(bizim, AgglomerativeClustering(3).fit_predict(X)) == pytest.approx(1.0)
        assert duzeltilmis_rand(y, bizim) == pytest.approx(0.9665, abs=1e-4)

    def test_ward_oklid_disi_reddedilir(self):
        with pytest.raises(ValueError, match="Öklid"):
            baglanti_matrisi(np.zeros((3, 2)) + np.arange(3)[:, None], yontem="ward", olcu="manhattan")

    def test_kes_parametre_kontrolu(self):
        Z = baglanti_matrisi(np.arange(4.0).reshape(-1, 1))
        with pytest.raises(ValueError, match="tam olarak biri"):
            agaci_kes(Z)


class TestDBSCAN:
    def test_min_nokta_kendisi_dahil(self):
        """minPts = 1 her noktayı çekirdek yapar (nokta kendisini sayar)."""
        X = np.array([[0.0], [10.0], [20.0]])
        m = DBSCAN(eps=0.5, min_nokta=1).fit(X)
        assert m.kume_sayisi_ == 3 and np.all(m.etiketler_ >= 0)

    def test_hepsi_gurultu(self):
        X = np.array([[0.0], [10.0], [20.0]])
        m = DBSCAN(eps=0.5, min_nokta=2).fit(X)
        assert np.all(m.etiketler_ == -1) and m.kume_sayisi_ == 0

    def test_k_mesafe_egrisi_azalan(self):
        X, _ = make_blobs(100, random_state=0)
        e = k_mesafe_egrisi(X, 5)
        assert np.all(np.diff(e) <= 0) and len(e) == 100

    def test_eps_oner_makul(self):
        X, y = make_blobs(300, centers=3, cluster_std=0.5, random_state=0)
        eps = eps_oner(X, 5)
        m = DBSCAN(eps, 5).fit(X)
        assert m.kume_sayisi_ == 3
        assert np.mean(m.etiketler_ == -1) < 0.1

    def test_gecersiz_parametre(self):
        with pytest.raises(ValueError):
            DBSCAN(eps=0)


class TestIzolasyonOrmani:
    @pytest.fixture
    def veri(self):
        u = np.random.default_rng(0)
        normal = u.normal(0, 1, (500, 2))
        anomali = u.uniform(5, 8, (10, 2)) * u.choice([-1, 1], (10, 2))
        return np.vstack([normal, anomali]), np.r_[np.zeros(500), np.ones(10)]

    def test_anomalileri_yuksek_skorlar(self, veri):
        X, y = veri
        skor = IzolasyonOrmani(100, tohum=0).fit(X).anomali_skoru(X)
        assert skor[y == 1].min() > np.quantile(skor[y == 0], 0.95)

    def test_kirlilik_esigi(self, veri):
        X, _ = veri
        m = IzolasyonOrmani(100, kirlilik=0.02, tohum=0).fit(X)
        assert np.mean(m.predict(X)) == pytest.approx(0.02, abs=0.005)

    def test_yukseklik_siniri(self, veri):
        X, _ = veri
        m = IzolasyonOrmani(5, alt_ornek=64, tohum=0).fit(X)
        assert m.psi_ == 64
        assert m.ortalama_yol(X).max() <= np.ceil(np.log2(64)) + 10  # sınır + c(m) payı

    def test_tekrarlanabilir(self, veri):
        X, _ = veri
        a = IzolasyonOrmani(20, tohum=3).fit(X).anomali_skoru(X)
        b = IzolasyonOrmani(20, tohum=3).fit(X).anomali_skoru(X)
        np.testing.assert_array_equal(a, b)

    def test_sklearn_ile_siralama_uyumu(self, veri):
        """Farklı rastgelelik, ama anomali sıralaması güçlü biçimde örtüşmeli."""
        from scipy.stats import spearmanr
        from sklearn.ensemble import IsolationForest
        X, _ = veri
        bizim = IzolasyonOrmani(200, tohum=0).fit(X).anomali_skoru(X)
        onlar = -IsolationForest(n_estimators=200, random_state=0).fit(X).score_samples(X)
        assert spearmanr(bizim, onlar).correlation > 0.9
        np.testing.assert_allclose(np.mean(bizim), np.mean(onlar), atol=0.02)

    def test_gecersiz_kirlilik(self):
        with pytest.raises(ValueError):
            IzolasyonOrmani(kirlilik=0.7)
