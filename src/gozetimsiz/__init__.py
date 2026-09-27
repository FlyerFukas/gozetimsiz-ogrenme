"""Gözetimsiz öğrenme referans kütüphanesi.

    gozetimsiz.donusum     Box-Cox, Yeo-Johnson, GucDonusturucu
    gozetimsiz.pca         TBA (PCA), bileşen sayısı seçimi
    gozetimsiz.kumeleme    KOrtalamalar (K-Means), HiyerarsikKumeleme, DBSCAN
    gozetimsiz.anomali     IzolasyonOrmani (Isolation Forest)
    gozetimsiz.metrikler   iç (silhouette, DB, CH) ve dış (ARI, NMI, ...) metrikler
    gozetimsiz.secim       k seçimi, gap istatistiği, kararlılık, anomali değerlendirme
    gozetimsiz.veri        ders notlarındaki örnekler ve tespit edilen hatalar
"""

__version__ = "0.1.0"

from . import anomali, donusum, kumeleme, metrikler, pca, secim, veri  # noqa: F401,E402
