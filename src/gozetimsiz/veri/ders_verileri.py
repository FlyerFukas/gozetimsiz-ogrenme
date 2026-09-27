"""Ders notlarındaki (20-26) örnek veriler ve tespit edilen tutarsızlıklar.

Örnekler birkaç satırlık öğretici dizilerdir; bir formülü elle takip etmek
içindir, model eğitmek için değil. Doğrulamalar:
`testler/test_ders_ornekleri.py` (pytest -m ders).
"""

from __future__ import annotations

import numpy as np

__all__ = ["BOX_COX_ORNEGI", "YEO_JOHNSON_ORNEGI", "IF_TEK_BOYUT", "IF_AGAC_ORNEGI",
           "KAYNAK_NOTLARI"]

#: 20-BoxCox: y = [1, 2, 4, 8, 16]; λ = 0 -> log; λ = 0.5, y = 4 -> 2
BOX_COX_ORNEGI = np.array([1.0, 2.0, 4.0, 8.0, 16.0])

#: 20-BoxCox, Yeo-Johnson örneği: y = [-3, -1, 0, 1, 3], λ = 0
YEO_JOHNSON_ORNEGI = np.array([-3.0, -1.0, 0.0, 1.0, 3.0])

#: 26-Isolation_Forest, "Algoritmanın temel fikri" tablosu: 200 aykırı
IF_TEK_BOYUT = np.array([10.0, 12.0, 11.0, 13.0, 200.0])

#: 26-Isolation_Forest, "Basit bir örnek": x < 50 bölmesi 100'ü tek adımda izole eder
IF_AGAC_ORNEGI = np.array([2.0, 3.0, 4.0, 5.0, 100.0])


KAYNAK_NOTLARI = {
    "yeo_johnson_ornegi": (
        "20-BoxCox_Transformation.pdf, Yeo-Johnson örneği: y = [-3, -1, 0, 1, 3] ve "
        "λ = 0 için sonuç [-ln4, -ln2, 0, ln2, ln4] ≈ [-1.386, -0.693, 0, 0.693, 1.386] "
        "verilmiş. Negatif iki değer yanlış. Notun kendi formülünde negatif dal "
        "λ ≠ 2 iken -[(-y+1)^(2-λ) - 1]/(2-λ) biçimindedir ve λ = 0 için "
        "-[(-y+1)² - 1]/2 olur: y = -3 -> -7.5, y = -1 -> -1.5. Doğru sonuç "
        "[-7.5, -1.5, 0, 0.693, 1.386]. -ln(-y+1) yalnızca λ = 2 iken geçerlidir; "
        "not pozitif dalın λ = 0 koşulunu negatif dala da uygulamış. "
        "scipy.stats.yeojohnson aynı sonucu verir."
    ),
    "yeo_johnson_ters_formulu": (
        "20-BoxCox_Transformation.pdf, ters Yeo-Johnson, y < 0, λ ≠ 2 dalı: "
        "y = 1 - [-(z(2-λ) + 1)]^(1/(2-λ)) verilmiş. Doğrusu "
        "y = 1 - [1 - (2-λ)z]^(1/(2-λ)). Köşeli parantez içindeki işaret hatalı: "
        "notun formülü λ = 0.5'te y = -3'ün dönüşümünü -3 yerine -2.302'ye, "
        "y = -1'inkini 0.118'e (pozitif!) geri çeviriyor. Pozitif dal (λ ≠ 0) "
        "için verilen ters formül doğrudur."
    ),
    "pca_yarim_kalan_metin": (
        "21-Principal_Component_Analysis.pdf 5 sayfa ve son cümle PDF'in kendisinde "
        "yarım kalıyor: 'İdeal olarak veri setinizdeki toplam varyansın büyük bir "
        "kısmını (örneğin' ile bitiyor. Bu metin çıkarma hatası değil (PyMuPDF ve "
        "pdftotext aynı sonucu veriyor). Muhtemelen tamamlanacak kısım bileşen "
        "sayısı seçimiydi (ör. %90-95 kümülatif varyans). Bu depo o kısmı "
        "standart literatürden tamamladı: gozetimsiz.pca.bilesen_sayisi_sec."
    ),
    "pca_bilgi_kaybi_iddiasi": (
        "21-Principal_Component_Analysis.pdf 'PCA'nın avantajları' listesinde "
        "'Bilgi kaybı olmadan boyut indirgeme' yazıyor. k < d bileşen tutulduğunda "
        "kayıp, atılan özdeğerlerin toplamı kadardır; sıfır değildir. Doğru ifade "
        "'belirli bir k için kaybı en aza indiren doğrusal izdüşüm'dür. Kayıp "
        "TBA.yeniden_yapilandirma_hatasi ile ölçülür ve testlerde eğitim verisinde "
        "atılan özdeğerler toplamı × (n-1)/n'ye eşit olduğu doğrulanır."
    ),
    "kmeans_manhattan": (
        "22-K_Means_Clustering.pdf atama adımında Manhattan mesafesinin de "
        "kullanılabileceğini söylüyor. Güncelleme adımı ortalama aldığı sürece bu "
        "tutarsızdır: ortalama kare Öklid mesafesini, medyan ise Manhattan "
        "mesafesini küçülten noktadır. Manhattan ile atayıp ortalamayla güncellemek "
        "amaç fonksiyonunun monoton azalmasını garanti etmez; doğru karşılığı "
        "K-Medyanlar'dır. Bu depoda KOrtalamalar yalnızca Öklid kullanır."
    ),
    "hiyerarsik_baglanti_eksik": (
        "24-Hierarchical_Clustering.pdf 'en yakın iki küme birleştirilir' diyor ama "
        "iki KÜME arasındaki mesafenin tanımını (bağlantı yöntemi: tekli, tam, "
        "ortalama, Ward) hiç vermiyor. Bu seçim sonucu kökten değiştirir: aynı "
        "veride tekli bağlantı zincirleme ile uzun kümeler, Ward küresel kümeler "
        "üretir. Hata değil, kritik bir eksik. gozetimsiz.kumeleme.baglanti_matrisi "
        "dört yöntemi de sunar ve SciPy ile karşılaştırılır."
    ),
    "hdbscan_stabilite_isareti": (
        "25-DBScan_Algorithm.pdf HDBSCAN stabilitesini Σ(λ_birth(x) - λ_death(x)) "
        "olarak veriyor, λ = 1/mesafe. Hiyerarşide mesafe azaldıkça λ artar; bir "
        "küme λ_birth'te doğar, noktaları daha büyük λ değerlerinde ayrılır. "
        "Dolayısıyla verilen fark negatiftir. Campello vd. (2013) ve hdbscan "
        "kütüphanesindeki tanım Σ_{x∈C}(λ_x - λ_birth(C))'dir (λ_x: noktanın "
        "kümeden ayrıldığı değer), yani işaret ters. Kavramsal açıklama "
        "('uzun ömürlü kümeler tercih edilir') doğrudur."
    ),
    "isolation_forest_normalizasyon": (
        "26-Isolation_Forest.pdf c(n) içindeki n'yi 'veri setinin büyüklüğü' diye "
        "tanımlıyor. Makalede (Liu vd. 2008) ve scikit-learn'de normalizasyon her "
        "ağacı kurmak için çekilen alt örnek boyutu ψ ile yapılır (varsayılan 256). "
        "Fark büyük: c(256) = 10.24, c(1 000 000) = 26.79. Tüm veri boyutuyla "
        "normalize edilirse skorlar sistematik olarak 1'e doğru kayar ve 0.5 "
        "eşiği anlamını yitirir. Ayrıca not ağaçların 'noktalar tamamen ayrılana "
        "kadar' büyüdüğünü söylüyor; gerçekte yükseklik ⌈log₂ ψ⌉ ile sınırlıdır "
        "ve yaprakta kalan m nokta için yola c(m) eklenir."
    ),
    "isolation_forest_skor_yorumu": (
        "26-Isolation_Forest.pdf skor tablosunda '0 -> normal veri' yazıyor. s = 0 "
        "için E[h] sonsuz olmalı; pratikte normal noktalar 0.3-0.5 bandındadır. "
        "Makalenin yorumu: s belirgin biçimde 0.5'ten küçükse normal, 1'e yakınsa "
        "anomali, tüm skorlar ≈ 0.5 ise belirgin bir anomali yok. Ayrıca notun "
        "Python örneğindeki decision_function scikit-learn'de işareti ters "
        "çevrilmiş ve ofsetlenmiş bir skordur (negatif = anomali); bu not "
        "belgede yok."
    ),
    "dis_metrikler_eksik": (
        "23-Clustering_Performance_Metrics.pdf yalnızca üç iç metriği (Silhouette, "
        "Davies-Bouldin, Calinski-Harabasz) anlatıyor. Etiketli bir kıyasla "
        "karşılaştırma veya kararlılık ölçümü için gereken dış metrikler (ARI, "
        "NMI, homojenlik/tamlık) ve iç metriklerin küresellik yanlılığı notlarda "
        "yok. gozetimsiz.metrikler.dis standart literatürden eklendi ve "
        "scikit-learn'e karşı doğrulandı."
    ),
}
