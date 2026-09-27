"""Ders notlarındaki (20-26) el hesaplarını ve iddiaları doğrular.

Bir değer tutmuyorsa tolerans büyütülmez: doğru değer testte yazılır ve
KAYNAK_NOTLARI içinde belgelenir.
"""

from __future__ import annotations

import numpy as np
import pytest

from gozetimsiz.anomali import IzolasyonOrmani, anomali_skoru_hesapla, ortalama_yol_uzunlugu
from gozetimsiz.donusum import box_cox, box_cox_ters, yeo_johnson, yeo_johnson_ters
from gozetimsiz.kumeleme import DBSCAN, KOrtalamalar, baglanti_matrisi, dirsek_noktasi, dirsek_tarama
from gozetimsiz.pca import TBA
from gozetimsiz.veri.ders_verileri import (BOX_COX_ORNEGI, IF_AGAC_ORNEGI, IF_TEK_BOYUT,
                                           KAYNAK_NOTLARI, YEO_JOHNSON_ORNEGI)

pytestmark = pytest.mark.ders


class TestBoxCox:
    """20-BoxCox_Transformation.pdf"""

    def test_lambda_sifir_log(self):
        """λ = 0 -> log: [0, 0.693, 1.386, 2.079, 2.773]. Not doğru."""
        np.testing.assert_allclose(box_cox(BOX_COX_ORNEGI, 0.0),
                                   [0, 0.693, 1.386, 2.079, 2.773], atol=5e-4)

    def test_lambda_yarim_y4(self):
        """λ = 0.5, y = 4: 2·(√4 - 1) = 2. Not doğru."""
        assert box_cox([4.0], 0.5)[0] == pytest.approx(2.0)
        assert box_cox(BOX_COX_ORNEGI, 0.5) == pytest.approx(2 * (np.sqrt(BOX_COX_ORNEGI) - 1))

    def test_ters_donusum_formulu_dogru(self):
        """Notun ters formülü (λz + 1)^(1/λ) ve exp(z) doğru."""
        for lam in (0.0, 0.5, -0.7, 2.0):
            np.testing.assert_allclose(box_cox_ters(box_cox(BOX_COX_ORNEGI, lam), lam),
                                       BOX_COX_ORNEGI, rtol=1e-12)

    def test_pozitif_olmayan_deger_reddedilir(self):
        """Not: 'Box-Cox sadece y > 0 olan durumlarda kullanılabilir.'"""
        with pytest.raises(ValueError, match="pozitif"):
            box_cox([0.0, 1.0], 0.5)


class TestYeoJohnson:
    """20-BoxCox_Transformation.pdf, Yeo-Johnson bölümü. NOTTA İKİ HATA VAR."""

    def test_ornek_pozitif_taraf_dogru(self):
        """y = 0, 1, 3 için ln(y+1): 0, ln2, ln4. Not doğru."""
        np.testing.assert_allclose(yeo_johnson(YEO_JOHNSON_ORNEGI, 0.0)[2:],
                                   [0, np.log(2), np.log(4)], rtol=1e-12)

    def test_ornek_negatif_taraf_notta_hatali(self):
        """NOTTA HATA: λ = 0 iken y = -3 -> -ln4 değil -7.5; y = -1 -> -ln2 değil -1.5.

        Negatif dalda log yalnızca λ = 2'de devreye girer; λ = 0'da formül
        -[(-y+1)^2 - 1]/2'dir.
        """
        sonuc = yeo_johnson(YEO_JOHNSON_ORNEGI, 0.0)
        np.testing.assert_allclose(sonuc[:2], [-7.5, -1.5], rtol=1e-12)
        NOTTAKI = [-np.log(4), -np.log(2)]
        assert not np.allclose(sonuc[:2], NOTTAKI, atol=0.1)
        assert "yeo_johnson_ornegi" in KAYNAK_NOTLARI

    def test_notun_ornegi_lambda_iki_icin_dogru_olurdu(self):
        """-ln(-y+1) dalı λ = 2'ye aittir: notun negatif değerleri λ = 2'de çıkıyor."""
        np.testing.assert_allclose(yeo_johnson(YEO_JOHNSON_ORNEGI, 2.0)[:2],
                                   [-np.log(4), -np.log(2)], rtol=1e-12)

    def test_negatif_ters_formul_notta_hatali(self):
        """NOTTA HATA: y<0 ters formülü 1 - [-(z(2-λ)+1)]^(1/(2-λ)) veriliyor.

        Doğrusu 1 - [1 - (2-λ)z]^(1/(2-λ)). Notun formülü λ = 0.5'te
        -3'ü -2.302'ye, -1'i +0.118'e geri çeviriyor.
        """
        lam, y = 0.5, np.array([-3.0, -1.0])
        z = yeo_johnson(y, lam)
        np.testing.assert_allclose(yeo_johnson_ters(z, lam), y, rtol=1e-12)
        notun = 1.0 - np.power(-(z * (2 - lam) + 1.0), 1.0 / (2 - lam))
        np.testing.assert_allclose(notun, [-2.3019, 0.1179], atol=1e-4)
        assert "yeo_johnson_ters_formulu" in KAYNAK_NOTLARI

    def test_pozitif_ters_formul_dogru(self):
        """y >= 0 için notun ters formülü (zλ + 1)^(1/λ) - 1 doğru."""
        y = np.array([0.0, 1.0, 3.0])
        z = yeo_johnson(y, 0.5)
        np.testing.assert_allclose(np.power(z * 0.5 + 1, 1 / 0.5) - 1, y, rtol=1e-12)


class TestPCA:
    """21-Principal_Component_Analysis.pdf"""

    def test_ev_ornegi_tek_bilesen(self):
        """Not: oda büyüklüğü ve oda sayısı yüksek korelasyonlu -> tek bileşen yeterli."""
        u = np.random.default_rng(0)
        buyukluk = u.normal(100, 20, 200)
        oda = buyukluk / 25 + u.normal(0, 0.3, 200)
        tba = TBA(standartlastir=True).fit(np.column_stack([buyukluk, oda]))
        assert tba.aciklanan_varyans_orani_[0] > 0.95

    def test_adimlar_notla_ayni(self):
        """Notun 5 adımı: standartlaştır, kovaryans (n-1), özdeğer, sırala, Z = X·W."""
        u = np.random.default_rng(1)
        X = u.normal(size=(50, 3)) @ u.normal(size=(3, 3))
        Xs = (X - X.mean(0)) / X.std(0, ddof=1)
        C = Xs.T @ Xs / (len(X) - 1)
        ozdeger, ozvektor = np.linalg.eigh(C)
        sira = np.argsort(ozdeger)[::-1]
        W = ozvektor[:, sira[:2]]
        tba = TBA(2, standartlastir=True).fit(X)
        np.testing.assert_allclose(tba.aciklanan_varyans_, ozdeger[sira[:2]], rtol=1e-10)
        np.testing.assert_allclose(np.abs(tba.transform(X)), np.abs(Xs @ W), atol=1e-10)

    def test_bilesenler_dik(self):
        """Not: bileşenler birbirine diktir."""
        X = np.random.default_rng(2).normal(size=(60, 5))
        B = TBA().fit(X).bilesenler_
        np.testing.assert_allclose(B @ B.T, np.eye(5), atol=1e-10)

    def test_bilgi_kaybi_sifir_degil(self):
        """NOTTA DÜZELTİLEN İFADE: 'bilgi kaybı olmadan' değil; kayıp = atılan özdeğerler."""
        X = np.random.default_rng(3).normal(size=(100, 4))
        tba = TBA(2).fit(X)
        atilan = tba.tum_ozdegerler_[2:].sum()
        kayip = tba.yeniden_yapilandirma_hatasi(X)
        assert kayip > 0
        assert kayip == pytest.approx(atilan * (len(X) - 1) / len(X), rel=1e-10)
        assert "pca_bilgi_kaybi_iddiasi" in KAYNAK_NOTLARI

    def test_yarim_kalan_metin_belgelendi(self):
        assert "pca_yarim_kalan_metin" in KAYNAK_NOTLARI


class TestKMeans:
    """22-K_Means_Clustering.pdf"""

    @pytest.fixture
    def uc_kume(self):
        u = np.random.default_rng(0)
        merkez = np.array([[0, 0], [8, 0], [4, 7]])
        return np.vstack([m + u.normal(0, 0.8, (60, 2)) for m in merkez])

    def test_wcss_k_arttikca_azalir(self, uc_kume):
        """Not: 'centroid sayısını arttırdıkça düşecektir.'"""
        w = dirsek_tarama(uc_kume, range(1, 8))
        assert np.all(np.diff(w) < 0)

    def test_dirsek_dogru_k(self, uc_kume):
        """Not: azalmanın yavaşladığı kırılım noktası optimal k'dır -> 3."""
        k = range(1, 9)
        assert dirsek_noktasi(k, dirsek_tarama(uc_kume, k)) == 3

    def test_kmeanspp_rastgele_baslatma_tuzagini_azaltir(self):
        """Not: rastgele başlatma kötü kümelere yol açabilir, K-Means++ bunu azaltır.

        Tek başlatmalı 200 denemede, K-Means++'ın kötü yerel minimuma düşme
        oranı rastgele başlatmadan düşük olmalı.
        """
        u = np.random.default_rng(1)
        merkez = np.array([[0, 0], [10, 0], [0, 10], [10, 10], [5, 20], [20, 5]])
        X = np.vstack([m + u.normal(0, 0.5, (30, 2)) for m in merkez])
        en_iyi = KOrtalamalar(6, n_baslatma=20, tohum=0).fit(X).wcss_
        kotu = {}
        for baslatma in ("rastgele", "k-means++"):
            w = [KOrtalamalar(6, baslatma=baslatma, n_baslatma=1, tohum=t).fit(X).wcss_
                 for t in range(200)]
            kotu[baslatma] = np.mean(np.array(w) > en_iyi * 1.05)
        assert kotu["k-means++"] < kotu["rastgele"]

    def test_manhattan_tutarsizligi_belgelendi(self):
        assert "kmeans_manhattan" in KAYNAK_NOTLARI


class TestHiyerarsik:
    """24-Hierarchical_Clustering.pdf"""

    def test_n_eksi_bir_birlesme(self):
        """Not: 7 nokta tek kümede toplanana kadar birleştirilir -> 6 birleşme."""
        X = np.random.default_rng(0).normal(size=(7, 2))
        Z = baglanti_matrisi(X)
        assert Z.shape == (6, 4)
        assert Z[-1, 3] == 7

    def test_baglanti_yontemi_sonucu_degistirir(self):
        """NOTTA EKSİK: bağlantı yöntemi. Aynı veride tekli ve Ward farklı kümeler verir."""
        from gozetimsiz.kumeleme import agaci_kes
        from gozetimsiz.metrikler.dis import duzeltilmis_rand
        u = np.random.default_rng(0)
        # İki yoğun küme ve aralarında ince bir köprü: tekli bağlantı zincirleme yapar
        a = u.normal([0, 0], 0.3, (40, 2))
        b = u.normal([6, 0], 0.3, (40, 2))
        kopru = np.column_stack([np.linspace(0.5, 5.5, 12), np.zeros(12)])
        uzak = u.normal([3, 6], 0.3, (40, 2))
        X = np.vstack([a, b, kopru, uzak])
        tekli = agaci_kes(baglanti_matrisi(X, yontem="tekli"), k=3)
        ward = agaci_kes(baglanti_matrisi(X, yontem="ward"), k=3)
        assert duzeltilmis_rand(tekli, ward) < 0.9
        assert "hiyerarsik_baglanti_eksik" in KAYNAK_NOTLARI


class TestDBSCAN:
    """25-DBScan_Algorithm.pdf"""

    def test_uc_nokta_tipi(self):
        """Not: çekirdek, sınır, gürültü."""
        X = np.array([[0, 0], [0.1, 0], [0, 0.1], [0.1, 0.1],   # yoğun çekirdek grubu
                      [0.35, 0.0],                             # sınır: yalnızca bir çekirdeğe yakın
                      [5.0, 5.0]])                             # gürültü
        m = DBSCAN(eps=0.3, min_nokta=4).fit(X)
        assert list(m.nokta_tipleri_[:4]) == ["cekirdek"] * 4
        assert m.nokta_tipleri_[4] == "sinir"
        assert m.nokta_tipleri_[5] == "gurultu"
        assert m.etiketler_[5] == -1
        assert m.etiketler_[4] == m.etiketler_[0]

    def test_kume_sayisi_otomatik_ve_dogrusal_olmayan_sekil(self):
        """Not: küme sayısı önceden verilmez; doğrusal olmayan şekilleri ayırır."""
        from sklearn.datasets import make_moons
        from gozetimsiz.metrikler.dis import duzeltilmis_rand
        X, y = make_moons(300, noise=0.05, random_state=0)
        db = DBSCAN(eps=0.2, min_nokta=5).fit(X)
        km = KOrtalamalar(2, tohum=0).fit(X)
        assert db.kume_sayisi_ == 2
        assert duzeltilmis_rand(y, db.etiketler_) > 0.95
        assert duzeltilmis_rand(y, km.etiketler_) < 0.6

    def test_farkli_yogunlukta_basarisiz_olabilir(self):
        """Not: yoğunluğu değişken veri setlerinde başarısız olabilir."""
        u = np.random.default_rng(0)
        yogun = u.normal([0, 0], 0.2, (100, 2))
        seyrek = u.normal([4, 0], 1.5, (100, 2))
        X = np.vstack([yogun, seyrek])
        m = DBSCAN(eps=0.3, min_nokta=5).fit(X)
        seyrek_gurultu = np.mean(m.etiketler_[100:] == -1)
        assert seyrek_gurultu > 0.5, "tek ε seyrek kümeyi gürültü sanıyor"

    def test_hdbscan_isaret_hatasi_belgelendi(self):
        assert "hdbscan_stabilite_isareti" in KAYNAK_NOTLARI


class TestIsolationForest:
    """26-Isolation_Forest.pdf"""

    def test_agac_ornegi_derinlik_bir(self):
        """Not: x < 50 bölmesi 100'ü tek adımda izole eder (derinlik 1)."""
        sol = IF_AGAC_ORNEGI[IF_AGAC_ORNEGI < 50]
        sag = IF_AGAC_ORNEGI[IF_AGAC_ORNEGI >= 50]
        assert sag.tolist() == [100.0] and len(sol) == 4

    def test_c_n_formulu(self):
        """c(n) = 2H(n-1) - 2(n-1)/n, H(i) = ln(i) + γ."""
        gamma = 0.5772156649
        for n in (5, 10, 256):
            beklenen = 2 * (np.log(n - 1) + gamma) - 2 * (n - 1) / n
            assert ortalama_yol_uzunlugu(n) == pytest.approx(beklenen, rel=1e-9)
        assert ortalama_yol_uzunlugu(5) == pytest.approx(2.3270, abs=1e-4)

    def test_derinlik_bir_skoru(self):
        """Tek ağaçta derinlik 1'de izole edilen nokta (ψ = 5): s = 2^(-1/c(5)) ≈ 0.742."""
        assert anomali_skoru_hesapla(1.0, 5) == pytest.approx(0.7424, abs=1e-4)

    def test_skor_sinirlari(self):
        """E[h] = c(ψ) -> s = 0.5; E[h] -> 0 -> s -> 1."""
        c = ortalama_yol_uzunlugu(256)
        assert anomali_skoru_hesapla(c, 256) == pytest.approx(0.5)
        assert anomali_skoru_hesapla(1e-9, 256) == pytest.approx(1.0, abs=1e-8)

    def test_tek_boyut_ornegi_200_en_anormal(self):
        """Not tablosu: [10, 12, 11, 13, 200] içinde 200 en yüksek skoru almalı."""
        m = IzolasyonOrmani(200, tohum=0).fit(IF_TEK_BOYUT)
        skor = m.anomali_skoru(IF_TEK_BOYUT)
        assert int(np.argmax(skor)) == 4
        assert skor[4] > 0.6

    def test_normal_noktalar_sifira_inmez(self):
        """NOTTA DÜZELTİLEN YORUM: '0 = normal' değil; normal noktalar ~0.3-0.5 bandında."""
        X = np.random.default_rng(0).normal(size=(1000, 2))
        skor = IzolasyonOrmani(100, tohum=0).fit(X).anomali_skoru(X)
        assert np.median(skor) == pytest.approx(0.45, abs=0.06)
        assert skor.min() > 0.3
        assert "isolation_forest_skor_yorumu" in KAYNAK_NOTLARI

    def test_normalizasyon_psi_ile_yapilir(self):
        """NOTTA DÜZELTİLEN: c'nin argümanı veri boyutu değil alt örnek ψ.

        1 milyon satırlık veride c(n) ile normalize etmek skorları büyütür.
        """
        yol = 8.0
        dogru = anomali_skoru_hesapla(yol, 256)
        yanlis = anomali_skoru_hesapla(yol, 1_000_000)
        assert dogru == pytest.approx(0.582, abs=1e-3)
        assert yanlis == pytest.approx(0.813, abs=1e-3)
        assert "isolation_forest_normalizasyon" in KAYNAK_NOTLARI


def test_kaynak_notlari_eksiksiz():
    beklenen = {"yeo_johnson_ornegi", "yeo_johnson_ters_formulu", "pca_yarim_kalan_metin",
                "pca_bilgi_kaybi_iddiasi", "kmeans_manhattan", "hiyerarsik_baglanti_eksik",
                "hdbscan_stabilite_isareti", "isolation_forest_normalizasyon",
                "isolation_forest_skor_yorumu", "dis_metrikler_eksik"}
    assert beklenen == set(KAYNAK_NOTLARI)
    assert all(len(v) > 150 for v in KAYNAK_NOTLARI.values())
