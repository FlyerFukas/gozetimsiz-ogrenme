"""Model seçimi araçları: k seçimi, gap, kararlılık, anomali değerlendirme."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.datasets import make_blobs
from sklearn.metrics import roc_auc_score

from gozetimsiz.kumeleme import KOrtalamalar
from gozetimsiz.secim import (anomali_ilk_k_kesinlik, anomali_roc_auc, gap_istatistigi,
                              kararlilik_skoru, siluet_tarama)


@pytest.fixture
def dort_kume():
    X, _ = make_blobs(200, centers=4, cluster_std=0.6, random_state=1, center_box=(-10, 10))
    return X


def test_siluet_tarama_dogru_k(dort_kume):
    skorlar = siluet_tarama(dort_kume, range(2, 8))
    assert max(skorlar, key=skorlar.get) == 4


def test_gap_dogru_k(dort_kume):
    k, gap, s = gap_istatistigi(dort_kume, range(1, 8), referans_sayisi=5)
    assert k == 4
    assert len(gap) == len(s) == 7


def test_gap_yapisiz_veride_bir_secer():
    """Dirsekten farkı: yapı yoksa k = 1 diyebilir."""
    X = np.random.default_rng(0).uniform(size=(150, 2))
    k, _, _ = gap_istatistigi(X, range(1, 6), referans_sayisi=5)
    assert k == 1


def test_kararlilik_dogru_k_yuksek(dort_kume):
    dogru, _ = kararlilik_skoru(dort_kume, lambda: KOrtalamalar(4, tohum=0), tekrar=6)
    yanlis, _ = kararlilik_skoru(dort_kume, lambda: KOrtalamalar(7, tohum=0), tekrar=6)
    assert dogru > 0.95
    assert dogru > yanlis


def test_ilk_k_kesinlik():
    gercek = np.array([1, 0, 1, 0, 0, 0])
    skor = np.array([0.9, 0.8, 0.7, 0.1, 0.2, 0.3])
    assert anomali_ilk_k_kesinlik(gercek, skor, 1) == 1.0
    assert anomali_ilk_k_kesinlik(gercek, skor, 3) == pytest.approx(2 / 3)


@pytest.mark.parametrize("tohum", range(5))
def test_roc_auc_sklearn_ile_ayni(tohum):
    u = np.random.default_rng(tohum)
    y = u.random(200) < 0.1
    skor = np.round(u.random(200) + y * 0.5, 1)     # yuvarlama beraberlik üretir
    assert anomali_roc_auc(y, skor) == pytest.approx(roc_auc_score(y, skor))


def test_roc_auc_tek_sinif_hata():
    with pytest.raises(ValueError):
        anomali_roc_auc(np.zeros(5), np.arange(5))
