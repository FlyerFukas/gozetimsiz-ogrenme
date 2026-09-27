"""İç ve dış kümeleme metriklerinin birim testleri."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.datasets import make_blobs, make_circles, make_moons

from gozetimsiz.kumeleme import DBSCAN, KOrtalamalar
from gozetimsiz.metrikler import dis, ic


@pytest.fixture
def iki_kume():
    X = np.array([[0.0, 0], [0, 1], [1, 0], [10, 10], [10, 11], [11, 10]])
    return X, np.array([0, 0, 0, 1, 1, 1])


class TestSiluet:
    def test_elle_hesap(self):
        """1B: [0, 1] ve [10]. Nokta 0: a = 1, b = 10 -> s = 0.9."""
        X = np.array([[0.0], [1.0], [10.0], [11.0]])
        s = ic.siluet_ornekleri(X, [0, 0, 1, 1])
        assert s[0] == pytest.approx((10.5 - 1) / 10.5)
        assert s[1] == pytest.approx((9.5 - 1) / 9.5)

    def test_ayrik_kumeler_bire_yakin(self, iki_kume):
        X, y = iki_kume
        assert ic.siluet_skoru(X, y) > 0.9

    def test_yanlis_atama_negatif(self, iki_kume):
        X, y = iki_kume
        bozuk = y.copy()
        bozuk[0] = 1
        assert ic.siluet_ornekleri(X, bozuk)[0] < 0

    def test_etiket_adindan_bagimsiz(self, iki_kume):
        X, y = iki_kume
        assert ic.siluet_skoru(X, y) == pytest.approx(ic.siluet_skoru(X, 1 - y))
        assert ic.siluet_skoru(X, y) == pytest.approx(ic.siluet_skoru(X, np.where(y, "b", "a")))

    def test_aralik(self):
        X = np.random.default_rng(0).normal(size=(50, 3))
        y = np.random.default_rng(1).integers(0, 3, 50)
        s = ic.siluet_ornekleri(X, y)
        assert np.all((s >= -1) & (s <= 1))

    @pytest.mark.parametrize("etiket", [[0] * 6, list(range(6))])
    def test_tanimsiz_durumlar(self, iki_kume, etiket):
        X, _ = iki_kume
        with pytest.raises(ValueError, match="Küme sayısı"):
            ic.siluet_skoru(X, etiket)


class TestDaviesBouldinCH:
    def test_ayrisma_artinca_db_duser_ch_artar(self):
        sonuc = []
        for uzaklik in (2, 5, 20):
            X = np.vstack([np.random.default_rng(0).normal(0, 1, (50, 2)),
                           np.random.default_rng(1).normal(uzaklik, 1, (50, 2))])
            y = np.repeat([0, 1], 50)
            sonuc.append((ic.davies_bouldin(X, y), ic.calinski_harabasz(X, y)))
        db, ch = zip(*sonuc)
        assert db[0] > db[1] > db[2]
        assert ch[0] < ch[1] < ch[2]

    def test_ch_elle_hesap(self):
        """[0,2] ve [10,12]: B = 2·2·5² = 100... genel ortalama 6; W = 4."""
        X = np.array([[0.0], [2.0], [10.0], [12.0]])
        y = [0, 0, 1, 1]
        B = 2 * (1 - 6) ** 2 + 2 * (11 - 6) ** 2
        W = 1 + 1 + 1 + 1
        assert ic.calinski_harabasz(X, y) == pytest.approx((B / 1) / (W / 2))

    def test_db_elle_hesap(self):
        """S = [1, 1], merkezler arası 10 -> R = 0.2 -> DB = 0.2."""
        X = np.array([[0.0], [2.0], [10.0], [12.0]])
        assert ic.davies_bouldin(X, [0, 0, 1, 1]) == pytest.approx(0.2)

    def test_db_k_arttikca_egilimi(self):
        """Not: DB küme sayısı arttıkça genellikle azalır; tek başına k seçmek için tehlikeli."""
        X = np.random.default_rng(0).uniform(size=(300, 2))   # yapısız veri
        db = [ic.davies_bouldin(X, KOrtalamalar(k, tohum=0).fit_predict(X)) for k in (2, 10, 30)]
        assert db[-1] < db[0]


class TestKuresellikYanliligi:
    """Notta olmayan en önemli uyarı: iç metrikler küresel kümeleri ödüllendirir."""

    @pytest.mark.parametrize("veri", ["halkalar", "hilaller"])
    def test_dogru_kumeleme_kotu_puan_alir(self, veri):
        if veri == "halkalar":
            X, y = make_circles(400, factor=0.4, noise=0.04, random_state=0)
            db = DBSCAN(eps=0.2, min_nokta=5).fit(X)
        else:
            X, y = make_moons(400, noise=0.05, random_state=0)
            db = DBSCAN(eps=0.2, min_nokta=5).fit(X)
        km = KOrtalamalar(2, tohum=0).fit(X)
        # DBSCAN gerçeği buluyor, K-Means bulamıyor
        assert dis.duzeltilmis_rand(y, db.etiketler_) > 0.95
        assert dis.duzeltilmis_rand(y, km.etiketler_) < 0.5
        # ...ama iç metrikler K-Means'i ödüllendiriyor
        Xd, yd = ic.gurultuyu_ayikla(X, db.etiketler_)
        assert ic.siluet_skoru(X, km.etiketler_) > ic.siluet_skoru(Xd, yd)
        assert ic.calinski_harabasz(X, km.etiketler_) > ic.calinski_harabasz(Xd, yd)

    def test_gurultu_ayiklama(self):
        X = np.arange(10, dtype=float).reshape(-1, 1)
        etiket = np.array([0, 0, 0, -1, 1, 1, 1, -1, 2, 2])
        Xa, ya = ic.gurultuyu_ayikla(X, etiket)
        assert len(Xa) == 8 and -1 not in ya


class TestDisMetrikler:
    def test_ayni_kumeleme_farkli_ad(self):
        a, b = [0, 0, 1, 1, 2, 2], [5, 5, 3, 3, 9, 9]
        assert dis.duzeltilmis_rand(a, b) == pytest.approx(1.0)
        assert dis.normalize_karsilikli_bilgi(a, b) == pytest.approx(1.0)
        assert dis.homojenlik_tamlik_v(a, b) == pytest.approx((1, 1, 1))

    def test_rastgele_etiket_ari_sifira_yakin_rand_degil(self):
        """Ham Rand rastgele etiketlemede bile yüksektir; ARI şansı düzeltir."""
        u = np.random.default_rng(0)
        a, b = u.integers(0, 10, 2000), u.integers(0, 10, 2000)
        assert abs(dis.duzeltilmis_rand(a, b)) < 0.01
        assert dis.rand_indeksi(a, b) > 0.8

    def test_homojenlik_tamlik_ucuz_hileler(self):
        y = np.repeat([0, 1, 2], 10)
        her_biri_ayri = np.arange(30)
        tek_kume = np.zeros(30)
        h, t, _ = dis.homojenlik_tamlik_v(y, her_biri_ayri)
        assert h == pytest.approx(1.0) and t < 0.5
        h, t, _ = dis.homojenlik_tamlik_v(y, tek_kume)
        assert h == pytest.approx(0.0, abs=1e-12) and t == pytest.approx(1.0)

    def test_saflik_k_ile_sisir(self):
        """Saflık, her noktayı ayrı kümeye koyunca 1 olur: tek başına güvenilmez."""
        y = np.random.default_rng(0).integers(0, 3, 50)
        assert dis.saflik(y, np.arange(50)) == 1.0
        assert dis.duzeltilmis_rand(y, np.arange(50)) == pytest.approx(0.0, abs=1e-12)

    def test_karsilik_tablosu(self):
        T = dis.karsilik_tablosu([0, 0, 1, 1], [1, 1, 1, 0])
        assert T.tolist() == [[0, 2], [1, 1]]

    def test_uzunluk_kontrolu(self):
        with pytest.raises(ValueError, match="örnek sayısına"):
            dis.duzeltilmis_rand([0, 1, 1], [0, 1])
