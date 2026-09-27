# Gözetimsiz öğrenmede değerlendirme: cevap anahtarı yokken nasıl test edilir?

Bu belge deponun çekirdeği. Gözetimli öğrenmede test basittir: modeli görmediği
verinin gerçek etiketiyle karşılaştırırsın. Gözetimsiz öğrenmede **gerçek etiket
yoktur**, dolayısıyla "doğruluk" ölçülemez. Değerlendirme üç ayağa dayanır:

| Ayak | Soru | Araç |
|---|---|---|
| **1. İç tutarlılık** | Kümeler kendi içinde sıkı, birbirinden ayrık mı? | silhouette, Davies-Bouldin, Calinski-Harabasz, WCSS |
| **2. Kararlılık** | Veriyi biraz değiştirince aynı yapı tekrar çıkıyor mu? | alt örneklem ARI'si, farklı tohumlar |
| **3. Dış doğrulama** | Az sayıda bilinen örnekle uyuşuyor mu? İşe yarıyor mu? | ARI, NMI, ilk-k kesinlik, iş metriği |

Ders notu (23-Clustering_Performance_Metrics) yalnızca birinci ayağı anlatır.
Diğer ikisi standart literatürden eklenmiştir ve aşağıda neden gerekli olduklarını
gösteren ölçümler var.

---

## 1. İç metrikler (ders notunun üç metriği)

Kod: [`gozetimsiz/metrikler/ic.py`](../src/gozetimsiz/metrikler/ic.py). Üçü de
scikit-learn ile sayısal olarak aynıdır (15 senaryoda test edilir).

### Silhouette

Her nokta için:

```
a(i) = kendi kümesindeki diğer noktalara ortalama mesafe
b(i) = en yakın DİĞER kümeye ortalama mesafe
s(i) = (b - a) / max(a, b)          aralık [-1, 1]
```

| s(i) | Anlamı |
|---|---|
| ≈ 1 | Nokta doğru kümede, komşu kümeden uzak |
| ≈ 0 | İki kümenin sınırında |
| < 0 | Muhtemelen yanlış kümede |

Ortalama skorun kaba yorumu (Kaufman ve Rousseeuw): 0.70 üstü güçlü, 0.50-0.70
makul, 0.25-0.50 zayıf ya da yapay olabilir, 0.25 altı anlamlı yapı yok.

Tek elemanlı kümedeki nokta için s = 0 kabul edilir. Maliyet O(n²) bellektir;
on binlerce noktada rastgele bir alt örneklemle hesaplayın.

**Ortalamaya değil dağılıma bakın.** `siluet_ornekleri` nokta başına değer
verir. Ortalaması iyi görünen bir kümelemede bir küme tamamen negatif
değerlerden oluşuyor olabilir.

### Davies-Bouldin

```
S_i   = kümedeki noktaların merkeze ortalama mesafesi
R_ij  = (S_i + S_j) / ||μ_i - μ_j||
DB    = (1/k) Σ_i max_{j≠i} R_ij          DÜŞÜK iyi, alt sınır 0
```

Her küme için "en çok karıştığı" komşuya bakar. Ders notunun uyarısı doğru ve
önemli: **k büyüdükçe DB genellikle düşer**. Yapısız (düzgün dağılmış) veride
bile k = 30, k = 2'den iyi puan alır (test edilir). Tek başına k seçmek için
kullanmayın.

### Calinski-Harabasz (Variance Ratio Criterion)

```
B  = Σ_i |C_i| ||μ_i - μ||²       kümeler arası dağılım
W  = Σ_i Σ_{x∈C_i} ||x - μ_i||²    küme içi dağılım (= WCSS)
CH = [B / (k-1)] / [W / (n-k)]     yüksek iyi
```

Hızlıdır (O(n)) ve büyük veride tercih edilir. ANOVA'nın F istatistiğiyle aynı
yapıdadır.

### Karşılaştırma

| Metrik | Aralık | İyi | Maliyet | Zayıf yanı |
|---|---|---|---|---|
| Silhouette | [-1, 1] | yüksek | O(n²) | Yavaş; küresellik yanlılığı |
| Davies-Bouldin | [0, ∞) | **düşük** | O(n·k) | k ile düşme eğilimi |
| Calinski-Harabasz | [0, ∞) | yüksek | O(n) | Ölçeği yok, yalnızca karşılaştırmalı |

---

## 2. İç metriklerin kör noktası: küresellik yanlılığı

**Bu notta olmayan, deponun en önemli uyarısı.** Üç iç metrik de merkez ya da
ortalama mesafe üzerine kuruludur. Dolayısıyla kümelerin **dışbükey ve yaklaşık
küresel** olduğunu varsayarlar.

Ölçüm ([`test_metrikler.py::TestKuresellikYanliligi`](../testler/test_metrikler.py)):

| Veri | Algoritma | ARI (gerçeğe göre) | Silhouette | CH | DB |
|---|---|---|---|---|---|
| İç içe halkalar | **DBSCAN** | **1.000** (kusursuz) | 0.158 | 0.0 | 558.2 |
| İç içe halkalar | K-Means | -0.002 (rastgele) | **0.327** | **209.4** | **1.227** |
| İki hilal | **DBSCAN** | **1.000** (kusursuz) | 0.331 | 261.7 | 1.160 |
| İki hilal | K-Means | 0.274 | **0.490** | **588.3** | **0.780** |

Dört satırın dördünde de **üç metrik birden yanlış algoritmayı seçiyor.** İç
içe halkalarda iki kümenin merkezi aynı nokta olduğu için CH sıfıra, DB sonsuza
gidiyor; oysa kümeleme mükemmel.

**Sonuç:** iç metrikler şu soruya güvenle cevap verir: *"aynı algoritmada hangi
k daha iyi?"* Şu soruya veremez: *"hangi algoritma daha iyi?"* Algoritma
karşılaştırması için kararlılık ve dış doğrulama gerekir.

---

## 3. k nasıl seçilir?

| Yöntem | Kod | Güçlü yanı | Zayıf yanı |
|---|---|---|---|
| Dirsek (WCSS) | `dirsek_tarama`, `dirsek_noktasi` | Ders notunun yöntemi, sezgisel | Dirsek çoğu zaman belirsiz; k = 1'i asla seçmez |
| Silhouette taraması | `siluet_tarama` | Tek sayı, yorumlanabilir | O(n²); küresellik yanlılığı |
| Gap istatistiği | `gap_istatistigi` | **"Hiç yapı yok" (k = 1) diyebilir** | Yavaş (referans veriler) |
| Kararlılık | `kararlilik_skoru` | Algoritmadan bağımsız | Yavaş; tek başına yetmez |
| Dendrogram kesimi | `agaci_kes(esik=...)` | Hiyerarşik yapıyı gösterir | Eşik gözle seçilir |

Dirseği göz kararı yerine sayısal bulmak için `dirsek_noktasi`, normalize edilmiş
eğrinin uçlarını birleştiren doğruya en uzak noktayı seçer (Kneedle yaklaşımı).

**Gap istatistiği neden önemli?** Dirsek ve silhouette, veride yapı olduğunu
varsayar ve her zaman bir k önerir. Düzgün dağılmış rastgele veride bile
"k = 3 iyi görünüyor" dersiniz. Gap istatistiği gerçek verinin WCSS'ini yapısız
referans verilerinkiyle karşılaştırır; fark yoksa k = 1 seçer
(`test_gap_yapisiz_veride_bir_secer`).

### Ölçülmüş bir örnek: anomaliler k seçimini bozar

[`ornekler/01-musteri-segmentasyonu.py`](../ornekler/01-musteri-segmentasyonu.py):
4 gerçek segment (her biri 250 müşteri) ve 15 olağandışı müşteri.

| Durum | Dirsek | Silhouette | Gap |
|---|---|---|---|
| Anomaliler verideyken | 3 | 5 | 5 |
| Isolation Forest ile ayıklandıktan sonra | **4** | **4** | **4** |

k = 5 seçildiğinde küme boyutları `[250, 250, 250, 250, 15]` çıkıyor: beşinci
"segment" anomalilerin kendisi. Sıra önemli: **önce anomalileri ayıklayın, sonra
k seçin.**

Aynı örnekte kararlılık k = 3'te de 1.000 çıkıyor (iki segmenti her seferinde
aynı şekilde birleştiriyor). Yani kararlılık "bu yapı gerçek mi?" sorusunu
yanıtlar, "doğru k bu mu?" sorusunu tek başına yanıtlamaz.

**Pratik kural:** en az iki yöntem kullanın ve iş anlamıyla birleştirin. Sekiz
müşteri segmenti istatistiksel olarak en iyiyse ama pazarlama ekibi yalnızca
dördünü yönetebiliyorsa, doğru k dörttür.

---

## 4. Kararlılık: bulunan yapı gerçek mi?

```python
from gozetimsiz.secim import kararlilik_skoru
from gozetimsiz.kumeleme import KOrtalamalar

ortalama_ari, tum_skorlar = kararlilik_skoru(
    X, lambda: KOrtalamalar(4, tohum=0), tekrar=20, oran=0.8)
```

Veriden iki farklı %80'lik alt örneklem çekilir, ikisi ayrı ayrı kümelenir ve
ortak noktalarda iki etiketlemenin ne kadar uyuştuğu ARI ile ölçülür.

| Ortalama ARI | Yorum |
|---|---|
| > 0.90 | Yapı kararlı, muhtemelen gerçek |
| 0.60-0.90 | Kısmen kararlı; bazı kümeler bölünüp birleşiyor |
| < 0.60 | Bulunan yapı büyük ölçüde şans eseri |

Yanlış k seçildiğinde kümeler alt örneklemden alt örnekleme farklı yerlerden
bölündüğü için ARI düşer; test dosyasında doğru k = 4 için ARI > 0.95 ve k = 7
için belirgin şekilde daha düşüktür.

Ucuz bir kararlılık kontrolü: aynı algoritmayı **farklı tohumlarla** çalıştırıp
etiketlemeleri ARI ile karşılaştırın. K-Means'te düşük ARI, yerel optimum
sorununun işaretidir; `n_baslatma`'yı artırın.

---

## 5. Dış metrikler (etiket varsa)

Kod: [`gozetimsiz/metrikler/dis.py`](../src/gozetimsiz/metrikler/dis.py). Ders
notlarında yok; scikit-learn'e karşı doğrulanır.

Ne zaman gerekir: bir algoritmayı etiketli bir kıyas verisinde sınarken, iki
kümelemeyi karşılaştırırken (kararlılık), ya da küçük bir elle etiketlenmiş
örneklemle doğrularken.

| Metrik | Aralık | Şansa düzeltilmiş | Not |
|---|---|---|---|
| **ARI** (düzeltilmiş Rand) | [-0.5, 1] | **evet** | Varsayılan tercih |
| Rand indeksi | [0, 1] | hayır | Rastgele etiketlemede bile 0.8+ çıkar |
| **NMI** | [0, 1] | hayır | Küme sayıları farklıysa ARI'ye göre daha kararlı |
| Homojenlik / Tamlık / V | [0, 1] | hayır | Hangi yönde hata olduğunu söyler |
| Saflık (purity) | [0, 1] | hayır | Her noktayı ayrı kümeye koyunca 1 olur |
| Fowlkes-Mallows | [0, 1] | hayır | Çift tabanlı kesinlik/duyarlılık |

**Accuracy kullanılmaz.** Küme numaraları keyfîdir: `[0,0,1,1]` ile `[1,1,0,0]`
aynı kümelemedir. Tüm dış metrikler etiket adlarından bağımsızdır.

**Homojenlik ve tamlık birlikte okunur.** Her noktayı ayrı kümeye koymak
homojenliği 1 yapar (her küme tek sınıflı) ama tamlığı çökertir. Tek küme bunun
tersidir. V-ölçüsü ikisinin harmonik ortalamasıdır.

---

## 6. Anomali tespitini değerlendirmek

Anomali tespitinde de etiket normalde yoktur, ama çoğu zaman **geçmişte
doğrulanmış birkaç vaka** vardır (onaylanmış dolandırıcılık, bilinen arıza).
Bunlarla:

```python
from gozetimsiz.secim import anomali_ilk_k_kesinlik, anomali_roc_auc

anomali_ilk_k_kesinlik(bilinen, skorlar, k=50)   # ilk 50 vakanın kaçı gerçek?
anomali_roc_auc(bilinen, skorlar)                # eşikten bağımsız sıralama kalitesi
```

**İlk-k kesinlik** en pratik soruya cevap verir: *"analist günde 50 vaka
inceleyebiliyor, bunların kaçı gerçek?"* Anomaliler nadir olduğunda (%1 gibi)
ROC-AUC iyimserdir; ilk-k kesinlik ile birlikte raporlayın.

**Eşik seçimi.** Isolation Forest'ta `kirlilik` parametresi eşiği eğitim
skorlarının yüzdeliğine göre koyar: `kirlilik=0.02` her zaman verinin %2'sini
anomali ilan eder, veride gerçekten anomali olsun ya da olmasın. Bu bir iş
kararıdır (inceleme kapasitesi), istatistiksel bir bulgu değildir.

---

## 7. Gözetimsiz öğrenmede de sızıntı olur

"Etiket yok, sızıntı olmaz" yanılgısı yaygındır. Olur:

- **Ölçekleyici, PCA, güç dönüşümü tüm veriye fit edilip** sonra
  değerlendirme yapılırsa, kümeleme test verisinin istatistiklerini görmüş olur.
  Yeni gelen verinin dağılımı farklıysa üretimde çöker.
- **Anomali dedektörü, tespit etmesi gereken anomalilerle eğitilir** ve
  sonra aynı veride değerlendirilirse, skorlar gerçekte olmayacak kadar iyi çıkar.
- **k aynı veride seçilip aynı veride raporlanırsa** silhouette iyimserdir.

Kural gözetimli öğrenmeyle aynı: öğrenen her adım Pipeline içinde, değerlendirme
görülmemiş veride.

---

## 8. Minimum rapor seti

Bir kümeleme sonucunu teslim etmeden önce:

1. Ön işleme: ölçekleme var mı, hangi dönüşüm, PCA ile kaç bileşen?
2. Algoritma ve parametreler (k, ε, minPts, bağlantı yöntemi, tohum)
3. **k seçiminin gerekçesi:** en az iki yöntem
4. Silhouette (nokta başına dağılımıyla), DB, CH
5. **Kararlılık:** alt örneklem ARI'si
6. Küme boyutları (bir küme verinin %90'ını mı yutmuş?)
7. DBSCAN kullanıldıysa gürültü oranı
8. Her kümenin iş dilinde tarifi: kümeler yorumlanamıyorsa işe yaramaz

---

## İlgili belgeler

- [Dönüşümler ve PCA](donusum-ve-pca.md)
- [Kümeleme algoritmaları](kumeleme.md)
- [Anomali tespiti](anomali.md)
- [Kaynak notları: ders materyalinde tespit edilen hatalar](KAYNAK-NOTLARI.md)
