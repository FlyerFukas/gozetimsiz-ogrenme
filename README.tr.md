# Gözetimsiz Öğrenme

<p align="center">
  <img src=".github/kapak.gif" alt="K-Means iki halkayı ortadan kesiyor, DBSCAN ikisini de buluyor, yaygın bir puan yine de K-Means diyor" width="100%">
</p>

**Bulduğun müşteri segmentleri gerçek mi? Etiketsiz veride bunu ölçmek için yazdığım Türkçe Python kütüphanesi: kümeleme, PCA, anomali tespiti ve kümeleme metrikleri. Sonuçları scikit-learn ve SciPy ile karşılaştırılıyor, 275 testi var.** · [English](README.md)

![İç içe halkalarda DBSCAN ve K-Means](docs/ic-metrikler-yaniltir.png)

**Sonuç:** iç içe halkalarda DBSCAN gerçek kümelerin hepsini buluyor (ARI 1.000),
K-Means bulamıyor (ARI -0.002). Silhouette ise K-Means'e iki kat puan veriyor
(0.327'ye 0.158). Bu veride silhouette'e bakarak algoritma seçseydin yanlış olanı alırdın.

```bash
python ornekler/01-musteri-segmentasyonu.py   # anomaliler ayıklanmadan k seçimi yanılıyor: 3/5/5, ayıklanınca 4/4/4
pytest                                        # 275 passed
```

> Source-available: free for noncommercial use (PolyForm Noncommercial 1.0.0);
> commercial use requires a licence, see [COMMERCIAL.md](COMMERCIAL.md).

---

Kardeş depo: [supervised-learning](https://github.com/FlyerFukas/supervised-learning) (metrikler, çapraz doğrulama, ağaç/boosting).

Elinde doğru cevaplar yokken kümelemenin iyi olduğunu nasıl anlarsın?
Depodaki her şey bu soruya bağlanıyor:

1. **Algoritmaları çalıştırılabilir kod olarak verir:** K-Means (K-Means++),
   hiyerarşik kümeleme (4 bağlantı yöntemi), DBSCAN, Isolation Forest, PCA,
   Box-Cox ve Yeo-Johnson. Saf NumPy, Türkçe adlandırılmış.
2. **Değerlendirmeyi üç ayakta ele alır:** iç metrikler, kararlılık, dış
   doğrulama. k seçimi için dirsek, silhouette, gap istatistiği.
3. **Kaynak materyaldeki hataları bulur:** her örnek yeniden hesaplandı;
   üç formül hatası, altı yanlış ya da eksik iddia ve yarım kalan bir metin
   belgelendi.

---

## İç metrikler yanlış algoritmayı seçebilir

| Veri | Algoritma | Gerçeğe göre ARI | Silhouette | Calinski-Harabasz | Davies-Bouldin |
|---|---|---|---|---|---|
| İç içe halkalar | DBSCAN | **1.000** | 0.158 | 0.0 | 558.2 |
| İç içe halkalar | K-Means | -0.002 | **0.327** | **209.4** | **1.227** |
| İki hilal | DBSCAN | **1.000** | 0.331 | 261.7 | 1.160 |
| İki hilal | K-Means | 0.274 | **0.490** | **588.3** | **0.780** |

Doğru kümeleme üç metrikte de kaybediyor, çünkü üçü de kümelerin küresel
olduğunu varsayıyor. İç metrikleri aynı algoritmada k seçerken kullan,
algoritmaları birbiriyle kıyaslarken onlara güvenme. Ayrıntı:
[dokuman/degerlendirme.md](dokuman/degerlendirme.md).

---

## Kurulum

```bash
git clone https://github.com/FlyerFukas/unsupervised-learning.git
cd unsupervised-learning
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -e ".[test]"
pytest
```

Kütüphane yalnızca **NumPy** ister. scikit-learn ve SciPy testler ve örnekler için.

## Beş dakikada

```python
from gozetimsiz.donusum import GucDonusturucu
from gozetimsiz.pca import TBA
from gozetimsiz.kumeleme import KOrtalamalar, DBSCAN, eps_oner, dirsek_tarama, dirsek_noktasi
from gozetimsiz.metrikler import ic
from gozetimsiz.secim import siluet_tarama, gap_istatistigi, kararlilik_skoru
from gozetimsiz.anomali import IzolasyonOrmani

X_d = GucDonusturucu("yeo-johnson").fit_transform(X)      # çarpıklığı gider + standartlaştır
Z = TBA(0.95).fit_transform(X_d)                           # varyansın %95'i

k = dirsek_noktasi(range(1, 11), dirsek_tarama(Z, range(1, 11)))
k_gap, _, _ = gap_istatistigi(Z, range(1, 11))             # "yapı yok" da diyebilir
ari, _ = kararlilik_skoru(Z, lambda: KOrtalamalar(k, tohum=0))

etiket = KOrtalamalar(k, tohum=0).fit_predict(Z)
ic.siluet_skoru(Z, etiket), ic.davies_bouldin(Z, etiket), ic.calinski_harabasz(Z, etiket)

skor = IzolasyonOrmani(kirlilik=0.02, tohum=0).fit(X).anomali_skoru(X)
```

---

## İçerik

### Kod: [`src/gozetimsiz/`](src/gozetimsiz/)

| Modül | İçerik |
|---|---|
| [`donusum.py`](src/gozetimsiz/donusum.py) | Box-Cox, Yeo-Johnson, tersleri, MLE ile λ, `GucDonusturucu` |
| [`pca.py`](src/gozetimsiz/pca.py) | `TBA` (PCA), bileşen sayısı seçimi, yeniden yapılandırma hatası |
| [`kumeleme/kortalamalar.py`](src/gozetimsiz/kumeleme/kortalamalar.py) | `KOrtalamalar`, K-Means++, WCSS, dirsek noktası |
| [`kumeleme/hiyerarsik.py`](src/gozetimsiz/kumeleme/hiyerarsik.py) | Bağlantı matrisi (tekli/tam/ortalama/Ward), ağaç kesme, kofenetik |
| [`kumeleme/dbscan.py`](src/gozetimsiz/kumeleme/dbscan.py) | `DBSCAN`, nokta tipleri, k-mesafe eğrisi, ε önerisi |
| [`anomali.py`](src/gozetimsiz/anomali.py) | `IzolasyonOrmani`, c(n), anomali skoru |
| [`metrikler/ic.py`](src/gozetimsiz/metrikler/ic.py) | Silhouette, Davies-Bouldin, Calinski-Harabasz |
| [`metrikler/dis.py`](src/gozetimsiz/metrikler/dis.py) | ARI, NMI, homojenlik/tamlık/V, saflık, Fowlkes-Mallows |
| [`secim.py`](src/gozetimsiz/secim.py) | Silhouette taraması, gap istatistiği, kararlılık, ilk-k kesinlik, ROC-AUC |

### Belgeler: [`dokuman/`](dokuman/)

- **[Değerlendirme](dokuman/degerlendirme.md):** cevap anahtarı yokken nasıl test edilir? Metrikler, kıstaslar, k seçimi, kararlılık.
- [Dönüşümler ve PCA](dokuman/donusum-ve-pca.md)
- [Kümeleme](dokuman/kumeleme.md): K-Means, hiyerarşik, DBSCAN, HDBSCAN
- [Anomali tespiti](dokuman/anomali.md): Isolation Forest
- **[Kaynak notları](dokuman/KAYNAK-NOTLARI.md):** ders materyalinde bulunan hatalar

---

## Testler

275 test, dört katman:

| Katman | Dosya | Test |
|---|---|---|
| **Ders notları** | [`test_ders_ornekleri.py`](testler/test_ders_ornekleri.py) | 32: her örnek ve iddia |
| **scikit-learn / SciPy uyumu** | [`test_scipy_sklearn_uyumu.py`](testler/test_scipy_sklearn_uyumu.py) | 170: metrikler, linkage, DBSCAN, PCA, Box-Cox/YJ, λ MLE |
| **Algoritmalar** | [`test_algoritmalar.py`](testler/test_algoritmalar.py) | Kenar durumlar, özellikler, tersinirlik |
| **Metrikler ve seçim** | [`test_metrikler.py`](testler/test_metrikler.py), [`test_secim.py`](testler/test_secim.py) | Elle hesaplar, küresellik yanlılığı, gap, kararlılık |

```bash
pytest -m ders -v     # ders el hesapları
pytest -m uyum        # sklearn / SciPy uyumu
```

Uyum testlerinden örnekler: dört bağlantı yönteminin birleşme yükseklikleri
`scipy.cluster.hierarchy.linkage` ile 1e-9 içinde; DBSCAN çekirdek indeksleri ve
gürültü kümesi 16 parametre kombinasyonunda sklearn ile birebir; λ MLE
`scipy.stats.boxcox` ile 1e-4 içinde; PCA özdeğerleri 1e-8 göreli hassasiyette.

Örtüşen kümelerde bu K-Means ile sklearn, farklı ama neredeyse
eşit WCSS'li yerel optimumlara inebiliyor (ölçülen fark %0.04). Bu yüzden WCSS
uyumu her veride, etiket eşitliği yalnızca iyi ayrışmış kümelerde test edilir.

---

## Ders materyalinde bulunan hatalar

| # | Konu | Notta | Doğrusu |
|---|---|---|---|
| 1 | Yeo-Johnson örneği, y = -3, λ = 0 | -1.386 | **-7.5** |
| 2 | Yeo-Johnson negatif ters formülü | 1 - [-(z(2-λ)+1)]^... | **1 - [1 - (2-λ)z]^...** |
| 3 | HDBSCAN kararlılığı | Σ(λ_birth - λ_death) | **Σ(λ_x - λ_birth)** |
| 4 | PCA | "bilgi kaybı olmadan" | kayıp = atılan özdeğerler |
| 5 | Isolation Forest c(n) | n = veri boyutu | **n = alt örnek ψ** |
| 6 | Isolation Forest skoru | 0 = normal | 0.5 altı normal, 0'a inmez |
| 7 | K-Means | Manhattan kullanılabilir | ortalama güncelleme ile tutarsız |
| 8 | Hiyerarşik | (bağlantı yöntemi yok) | 4 yöntem, sonucu değiştirir |
| 9 | Metrikler | (dış metrik, küresellik uyarısı yok) | eklendi, ölçüldü |
| 10 | PCA notu | cümle ortasında bitiyor | PDF'in kendisi yarım |

Ayrıntı: [dokuman/KAYNAK-NOTLARI.md](dokuman/KAYNAK-NOTLARI.md) · `pytest -m ders -v`

---

## Lisans

**PolyForm Noncommercial 1.0.0 + ayrı ticari lisans.** Kişisel kullanım, öğrenme,
araştırma, eğitim, kamu ve hayır kurumları için ücretsiz; ticari kullanım ayrı
lisans gerektirir. [LICENSE](LICENSE) · [COMMERCIAL.md](COMMERCIAL.md)

## Kaynak ve atıf

Bu deponun içeriği **Atıl Samancıoğlu**'nun makine öğrenmesi kursundaki gözetimsiz
öğrenme ders notları (20-26) çalışılarak yazılmıştır. Ders notlarının kendisi bu
depoda **yer almaz**; telif hakları kendi sahibine aittir. Depodaki tüm metin ve
kod özgündür.
