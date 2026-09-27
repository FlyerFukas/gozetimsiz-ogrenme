# Anomali tespiti: Isolation Forest

Kaynak ders notu: `26-Isolation_Forest.pdf`. Özgün makale: Liu, Ting ve Zhou,
*Isolation Forest*, ICDM 2008.
Kod: [`gozetimsiz/anomali.py`](../src/gozetimsiz/anomali.py)

> Notta **iki düzeltilmesi gereken ayrıntı** var (normalizasyon sabiti ve skor
> yorumu). Ayrıntı: [KAYNAK-NOTLARI.md](KAYNAK-NOTLARI.md).

---

## 1. Fikir

Anomalileri modellemeye çalışmak yerine onları **izole etmeye** çalışır. Rastgele
bir özellik ve o özellikte rastgele bir eşikle veriyi tekrar tekrar bölersen:

- Normal noktalar yoğun bölgededir; onları tek başına bırakmak çok bölme ister.
- Anomaliler kenardadır; birkaç bölmede yalnız kalırlar.

Notun örneği: `{2, 3, 4, 5, 100}` içinde tek bir `x < 50` bölmesi 100'ü
izole eder (derinlik 1).

## 2. Skor

```
s(x, ψ) = 2^( -E[h(x)] / c(ψ) )
c(n)    = 2 H(n-1) - 2(n-1)/n,   H(i) ≈ ln(i) + γ
```

- `h(x)`: bir ağaçtaki yol uzunluğu; `E[h(x)]` tüm ağaçların ortalaması
- `c(n)`: n noktalı rastgele bir ikili ağaçta ortalama yol uzunluğu; skoru
  veri boyutundan bağımsız yapar

| E[h] | s | Anlamı |
|---|---|---|
| → 0 | → 1 | Hemen izole ediliyor: güçlü anomali |
| = c(ψ) | 0.5 | Ortalama bir nokta kadar derin |
| > c(ψ) | < 0.5 | Normal |

`c` değerleri: c(5) = 2.327, c(256) = 10.245. Tek ağaçta derinlik 1'de izole
edilen nokta (ψ = 5) için s = 2^(-1/2.327) = **0.742**.

### Düzeltme 1: c'nin argümanı ψ'dir, n değil

Not c(n)'deki n'yi "veri setinin büyüklüğü" diye tanımlıyor. Makalede ve
sklearn'de normalizasyon **her ağaç için çekilen alt örnek boyutu ψ** ile yapılır
(varsayılan 256). Fark küçük değil:

| Yol uzunluğu 8 olan bir nokta | c | s |
|---|---|---|
| Doğru: ψ = 256 | 10.24 | **0.582** |
| Notun tanımı: n = 1 000 000 | 26.79 | 0.813 |

Tüm veri boyutuyla normalize edilirse sıradan noktalar bile anomali eşiğini aşar.

### Düzeltme 2: "0 = normal" değil

Not skor tablosunda 0'ı "normal" diye veriyor. s = 0 için E[h] sonsuz olmalı.
Ölçülen: 1000 normal noktada medyan skor ≈ 0.45, en küçük skor > 0.3. Doğru okuma:
**0.5'in belirgin altı normal, 1'e yakın anomali, her şey ≈ 0.5 ise belirgin
anomali yok.**

## 3. Algoritma ayrıntıları (notta kısa geçilen)

- **Alt örnekleme:** her ağaç ψ = 256 noktayla kurulur. Küçük ψ bir avantajdır:
  anomali kümesinin kendini gizlemesini (masking) ve normalin anomali sanılmasını
  (swamping) azaltır.
- **Yükseklik sınırı:** ağaçlar noktalar "tamamen ayrılana kadar" büyütülmez;
  sınır ⌈log₂ ψ⌉ = 8'dir. Sınıra ulaşan ve hâlâ m nokta içeren yaprakta yola
  c(m) eklenir: "bölmeye devam etseydik ortalama bu kadar daha inerdik."
- **Ağaç sayısı:** skorlar ~100 ağaçta yakınsar.

```python
from gozetimsiz.anomali import IzolasyonOrmani

model = IzolasyonOrmani(n_agac=100, alt_ornek=256, kirlilik=0.02, tohum=0).fit(X)
skor = model.anomali_skoru(X)     # makaledeki s, büyük = anormal
etiket = model.predict(X)         # 1 = anomali, 0 = normal
```

## 4. scikit-learn ile farklar (notun Python örneği)

Notun örneğindeki `decision_function` ve `predict` şu anlamdadır:

| sklearn | Anlamı |
|---|---|
| `score_samples(X)` | **-s** (işaret ters: küçük = anormal) |
| `decision_function(X)` | `score_samples - ofset`; **negatif = anomali** |
| `predict(X)` | **-1 = anomali**, +1 = normal |
| `contamination` | ofseti eğitim skorlarının yüzdeliğine göre koyar |

Bu depodaki `IzolasyonOrmani` makalenin işaretini kullanır (büyük = anormal) ve
`predict` 1/0 döndürür. Rastgelelik farklı olduğu için tek tek skorlar sklearn'le
aynı değildir, ama sıralama Spearman korelasyonu > 0.9 ve ortalama skor 0.02
içinde aynıdır (test edilir). c(n) fonksiyonu sklearn'in `_average_path_length`
fonksiyonuyla birebir aynıdır.

## 5. Değerlendirme

`kirlilik=0.02` her zaman verinin %2'sini anomali ilan eder; veride gerçekten o
kadar anomali olup olmadığını bilmez. Bu, inceleme kapasitesine göre verilen bir
iş kararıdır.

Doğrulanmış birkaç vaka varsa: `anomali_ilk_k_kesinlik` ve `anomali_roc_auc`.
Ayrıntı: [degerlendirme.md § 6](degerlendirme.md).

## 6. Güçlü ve zayıf yanlar

**Güçlü:** dağılım varsayımı yok, hızlı (O(t·ψ·log ψ) eğitim), bellek dostu,
yüksek boyutta çalışır.

**Zayıf (notta yok):**
- **Eksen hizalı bölmeler:** yalnızca özellik eksenlerine paralel keser. İki
  özelliğin *birlikte* olağandışı olduğu (ama tek tek normal olan) anomalileri
  kaçırabilir. Extended Isolation Forest bunu eğik kesimlerle çözer.
- **Yerel anomaliler:** yoğun bir kümenin hemen yanındaki, küresel olarak normal
  görünen noktaları zor bulur; LOF (Local Outlier Factor) daha uygundur.
- **Kategorik veri:** doğrudan desteklenmez; kodlama gerekir.

## 7. Diğer yaklaşımlar

| Yöntem | Fikir | Bu depoda |
|---|---|---|
| Isolation Forest | Kolay izole edilen = anormal | `IzolasyonOrmani` |
| DBSCAN gürültüsü | Yoğun bölgeye ait olmayan = anormal | `DBSCAN` etiket -1 |
| PCA yeniden yapılandırma | Düşük boyutlu yapıya uymayan = anormal | `TBA.yeniden_yapilandirma_hatasi` |
| K-Means mesafesi | Merkezine uzak = anormal | `KOrtalamalar` + mesafe |
