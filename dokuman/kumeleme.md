# Kümeleme: K-Means, Hiyerarşik, DBSCAN (ve HDBSCAN)

Kaynak ders notları: `22-K_Means_Clustering.pdf`, `24-Hierarchical_Clustering.pdf`,
`25-DBScan_Algorithm.pdf`
Kod: [`gozetimsiz/kumeleme/`](../src/gozetimsiz/kumeleme/)

---

## Hangi algoritma? Önce bu tablo

| | K-Means | Hiyerarşik | DBSCAN |
|---|---|---|---|
| k önceden gerekir mi | **evet** | hayır (sonradan kesilir) | hayır |
| Küme şekli | küresel | bağlantıya göre | **serbest** |
| Gürültü / aykırı | yok, merkezi kendine çeker | yok | **ayrı etiket (-1)** |
| Ölçek | büyük veri, O(n·k·iter) | küçük veri, O(n²) bellek | orta, O(n²) (indekssiz) |
| Farklı yoğunluklar | dayanıklı | bağlantıya göre | **zayıf** |
| Belirleyici mi | başlatmaya bağlı | evet | sınır noktaları hariç evet |
| Ana parametre | k | bağlantı yöntemi, kesim | ε, minPts |

**Pratik başlangıç:** K-Means ile başlayın (hızlı baz çizgisi), veri küresel
değilse veya gürültü varsa DBSCAN deneyin, yapıyı anlamak için küçük bir örneklemde
dendrogram çizin.

---

## 1. K-Means

### Algoritma (Lloyd)

1. k merkez başlat
2. Her noktayı en yakın merkeze ata
3. Merkezleri küme ortalamasına taşı
4. Değişim durana kadar 2-3

Amaç fonksiyonu WCSS'dir (`wcss_`, sklearn'de `inertia_`). Her iterasyon WCSS'i
küçültür, dolayısıyla algoritma **her zaman yakınsar, ama yalnızca yerel bir
minimuma.**

### Yerel minimum ve K-Means++

Ders notunun "rastgele başlatma tuzağı" dediği şey budur. İki önlem birlikte
kullanılır:

- **K-Means++:** ilk merkez rastgele, sonrakiler mevcut merkezlere olan **kare
  mesafeyle orantılı** olasılıkla seçilir. Merkezler birbirinden uzak başlar.
- **Birden çok başlatma:** `n_baslatma=10` ile on kez çalışır, en düşük WCSS
  seçilir.

Test dosyasında 6 kümeli veride, tek başlatmalı 200 denemede K-Means++'ın kötü
minimuma düşme oranı rastgele başlatmadan belirgin şekilde düşüktür.

Örtüşen kümelerde farklı başlatmalar **farklı ama neredeyse eşit WCSS'li**
çözümlere inebilir. Uyum testlerinde bu uygulama ile sklearn aynı veride %0.04
WCSS farkıyla farklı etiketlemeler bulabiliyor. Bu bir hata değil, problemin
doğası: kümeler gerçekten belirsizse, "doğru" etiketleme de belirsizdir.
Kararlılık analizi tam olarak bunu ölçer.

### Manhattan mesafesi hakkında

Not atamada Manhattan'ın da kullanılabileceğini söylüyor. Güncelleme adımı
**ortalama** aldığı sürece bu tutarsızdır: ortalama kare Öklid mesafesini
küçülten noktadır. Manhattan için doğru karşılık **K-Medyanlar**'dır (merkez =
koordinat bazlı medyan). Bu yüzden `KOrtalamalar` yalnızca Öklid kullanır.

### Varsayımlar ve tuzaklar

- **Ölçekleme zorunlu.** Gelir (TL) ve yaş aynı mesafede kullanılırsa gelir
  tek başına belirler.
- **Küresel, benzer büyüklükte kümeler varsayar.** Uzun, ince veya iç içe
  kümeleri yanlış böler (hilal verisinde ARI 0.27).
- **Aykırı değer merkezi çeker.** Tek bir (100, 100) noktası bir merkezi
  kendine doğru sürükler (test edilir). Önce aykırıları ayıklayın veya DBSCAN
  kullanın.
- **Boş küme:** bir merkeze hiç nokta düşmezse, en uzak nokta yeni merkez yapılır.

### k seçimi

Dirsek, silhouette, gap istatistiği ve kararlılık: [degerlendirme.md § 3](degerlendirme.md).

---

## 2. Hiyerarşik kümeleme

### Birleştirici (agglomerative)

1. Her nokta ayrı bir küme
2. En yakın iki kümeyi birleştir
3. Tek küme kalana kadar tekrarla

Sonuç bir **dendrogram**: n - 1 birleşme ve her birinin yüksekliği.

### Notta eksik olan: bağlantı yöntemi

"En yakın iki küme" cümlesi, iki **küme** arasındaki mesafenin nasıl ölçüldüğünü
söylemez. Bu seçim sonucu kökten değiştirir:

| Yöntem | İki küme arası mesafe | Davranış |
|---|---|---|
| `tekli` (single) | En yakın iki üye | **Zincirleme:** ince bir köprü iki kümeyi birleştirir |
| `tam` (complete) | En uzak iki üye | Sıkı, benzer çaplı kümeler; aykırıya duyarlı |
| `ortalama` (average) | Tüm çiftlerin ortalaması | Arada bir uzlaşı |
| `ward` | Birleşmenin WCSS'e getirdiği artış | K-Means'e en yakın; **varsayılan** |

Test dosyasında iki kümeyi ince bir nokta köprüsüyle bağlayan veride tekli ve
Ward bağlantısı farklı kümeler üretir (ARI < 0.9).

```python
from gozetimsiz.kumeleme import baglanti_matrisi, agaci_kes, HiyerarsikKumeleme

Z = baglanti_matrisi(X, yontem="ward")     # SciPy uyumlu (n-1, 4) matris
etiket = agaci_kes(Z, k=4)                 # tam 4 küme
etiket = agaci_kes(Z, esik=10.0)           # "yatay çizgi": 10'dan yüksek bağları kes
```

Birleşme yükseklikleri dört yöntemin dördünde de `scipy.cluster.hierarchy.linkage`
ile 1e-9 içinde aynıdır. Z matrisi doğrudan `scipy.cluster.hierarchy.dendrogram`
ile çizilebilir.

### Dendrogramı kesmek

Notun önerisi: en uzun dikey çizgileri kesen yatay bir çizgi. Sezgi: bazı
kümeler diğerlerine göre çok daha yüksekte birleşir; o sıçrama doğal sınırdır.

**Kofenetik korelasyon** dendrogramın veriyi ne kadar sadık temsil ettiğini
ölçer: `kofenetik_mesafeler(Z)` ile orijinal mesafeler arasındaki korelasyon.
0.75'in altı, dendrogramın yapıyı çarpıttığına işaret eder.

### Maliyet

O(n²) bellek, O(n³) zaman (bu basit uygulamada). n = 10 000 için mesafe matrisi
tek başına ~800 MB'tır. Büyük veride önce K-Means ile yüzlerce küçük kümeye
indirip merkezleri hiyerarşik kümelemek yaygın bir yoldur.

### Bölücü (divisive)

Tüm veriyi tek küme olarak başlatıp böler. Not doğru söylüyor: daha pahalıdır
ve pratikte nadiren kullanılır. Bu depoda uygulanmadı.

---

## 3. DBSCAN

### Tanımlar

```
N_ε(p) = {q : dist(p, q) <= ε}          ε-komşuluk (p kendisi dahil)
çekirdek : |N_ε(p)| >= minPts
sınır    : çekirdek değil, ama bir çekirdeğin komşusu
gürültü  : hiçbiri; etiket -1
```

Bir küme, birbirine yoğunlukla erişilebilen çekirdek noktalar ve onların sınır
noktalarından oluşur.

**Notta belirsiz kalan:** komşu sayımına noktanın kendisi dahil mi? Orijinal
makale ve sklearn **dahil eder**; burada da öyle. `min_nokta=1` her noktayı
çekirdek yapar. Başka bir kaynaktan minPts kopyalarken bu farkı kontrol edin.

### Parametre seçimi

Not "ε seçimi zordur" diyor ama yöntem vermiyor. Standart yol **k-mesafe eğrisi:**

```python
from gozetimsiz.kumeleme import k_mesafe_egrisi, eps_oner, DBSCAN

egri = k_mesafe_egrisi(X, k=5)      # her noktanın 5. komşusuna mesafe, azalan sırada
eps = eps_oner(X, min_nokta=5)      # eğrinin dirseği
model = DBSCAN(eps, 5).fit(X)
model.nokta_tipleri_, model.kume_sayisi_
```

`minPts` için kural: en az boyut + 1; gürültülü veride 2 × boyut.

Sonuçlar sklearn `DBSCAN` ile 16 parametre kombinasyonunda aynıdır (çekirdek
indeksleri ve gürültü kümesi birebir).

### Güçlü ve zayıf yanlar

**Güçlü:** k gerekmez, gürültüyü ayırır, doğrusal olmayan şekilleri bulur. Hilal
ve iç içe halka verilerinde ARI 1.000 (K-Means: 0.27 ve 0.00).

**Zayıf (notla aynı, ölçüldü):** tek bir ε tüm veriye uygulanır. Yoğun bir küme ile
seyrek bir kümenin bulunduğu veride, yoğun kümeye uyan ε seyrek kümenin
yarısından fazlasını gürültü ilan eder (test edilir). Çözüm HDBSCAN.

**Sıra bağımlılığı:** iki kümenin çekirdeklerine birden komşu olan bir sınır
noktası, önce genişleyen kümeye atanır. Yalnızca sınır noktaları etkilenir.

---

## 4. HDBSCAN (yalnızca kavram, uygulanmadı)

Ders notu HDBSCAN'i DBSCAN'in hiyerarşik genellemesi olarak anlatıyor; bu depoda
uygulanmadı (scikit-learn 1.3+ `sklearn.cluster.HDBSCAN` sunuyor).

Temel fikir: sabit ε yerine tüm ε değerlerini birden dener.

1. **Karşılıklı erişilebilirlik mesafesi:**
   `d_mreach(a, b) = max(çekirdek_k(a), çekirdek_k(b), d(a, b))`. Seyrek bölgedeki
   noktaları birbirinden uzak gösterir.
2. Bu mesafelerle **minimum yayılan ağaç** kurulur.
3. Kenarlar uzundan kısaya kesilerek bir küme hiyerarşisi elde edilir.
4. **En kararlı** kümeler seçilir.

> **Notta işaret hatası:** kararlılık `Σ(λ_birth - λ_death)` olarak verilmiş
> (λ = 1/mesafe). Mesafe azaldıkça λ büyüdüğü için noktalar kümeden
> λ_birth'ten daha BÜYÜK λ değerlerinde ayrılır; verilen fark negatiftir.
> Doğrusu `Σ_{x∈C} (λ_x - λ_birth(C))` (Campello vd. 2013). Kavram doğru:
> uzun ömürlü kümeler tercih edilir.

Tek zorunlu parametre `min_cluster_size`; farklı yoğunluktaki kümeleri DBSCAN'den
çok daha iyi ayırır.
