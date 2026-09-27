# Kaynak notları: ders materyalinde tespit edilen tutarsızlıklar

Bu deponun içeriği **Atıl Samancıoğlu**'nun makine öğrenmesi kursundaki gözetimsiz
öğrenme bölümü ders notları (20-26 numaralı 7 PDF) çalışılarak yazıldı. Notlardaki
her sayısal örnek ve her formül kodla yeniden üretildi; iddialar ölçüldü.

Aşağıdaki bulguların hepsi şu komutla yeniden üretilebilir:

```bash
pytest -m ders -v
python ornekler/02-ders-hesaplari.py
```

Makine tarafından okunabilir kopya: `gozetimsiz.veri.ders_verileri.KAYNAK_NOTLARI`.

---

## Hesap ve formül hataları

### 1. Yeo-Johnson örneği yanlış (20-BoxCox)

**Notta:** y = [-3, -1, 0, 1, 3], λ = 0 → [-ln4, -ln2, 0, ln2, ln4] ≈ [-1.386, -0.693, 0, 0.693, 1.386]
**Doğrusu:** [**-7.5, -1.5**, 0, 0.693, 1.386]

Notun kendi formülünde negatif dal λ ≠ 2 iken `-[(-y+1)^(2-λ) - 1]/(2-λ)`'dır. λ = 0
için `-[(-y+1)² - 1]/2`: y = -3 → -(16-1)/2 = -7.5. Logaritma dalı (-ln(-y+1))
negatif tarafta yalnızca **λ = 2**'de geçerlidir. Not, pozitif dalın λ = 0 koşulunu
negatif dala da uygulamış. Notun negatif değerleri λ = 2'de çıkıyor (test edilir).
`scipy.stats.yeojohnson` doğru değeri verir.

Test: `TestYeoJohnson::test_ornek_negatif_taraf_notta_hatali`

### 2. Yeo-Johnson ters formülünde işaret hatası (20-BoxCox)

**Notta (y < 0, λ ≠ 2):** `y = 1 - [-(z(2-λ) + 1)]^(1/(2-λ))`
**Doğrusu:** `y = 1 - [1 - (2-λ)z]^(1/(2-λ))`

Notun formülüyle λ = 0.5'te geri dönüşüm: -3 → **-2.302**, -1 → **+0.118** (işaret
bile değişiyor). Pozitif dal için verilen ters formül doğrudur.

Test: `TestYeoJohnson::test_negatif_ters_formul_notta_hatali`

### 3. HDBSCAN kararlılık formülünde işaret hatası (25-DBScan)

**Notta:** `Stabilite = Σ(λ_birth(x) - λ_death(x))`, λ = 1/mesafe
**Doğrusu:** `Σ_{x∈C} (λ_x - λ_birth(C))` (Campello, Moulavi, Sander 2013)

Hiyerarşide mesafe küçüldükçe λ büyür. Bir küme λ_birth'te doğar, noktaları daha
büyük λ değerlerinde ayrılır; notun farkı bu yüzden negatiftir. Kavramsal
açıklama ("uzun ömürlü kümeler tercih edilir") doğrudur. HDBSCAN bu depoda
uygulanmadığı için belgeleme testi vardır, sayısal test yoktur.

---

## Yanlış veya eksik iddialar

### 4. PCA "bilgi kaybı olmadan" boyut indirmez (21-PCA)

Not "PCA'nın avantajları" listesinde "Bilgi kaybı olmadan boyut indirgeme" diyor.
k < d bileşen tutulduğunda kayıp **atılan özdeğerlerin toplamıdır**. Testte
eğitim verisinde yeniden yapılandırma hatasının tam olarak
`Σ atılan özdeğerler × (n-1)/n`'ye eşit olduğu doğrulanır. Doğru ifade: "verilen
k için kaybı en aza indiren doğrusal izdüşüm."

### 5. Isolation Forest normalizasyon sabiti (26-IF)

Not c(n)'deki n'yi "veri setinin büyüklüğü" diye tanımlıyor. Makalede (Liu vd.
2008) ve sklearn'de normalizasyon **ağaç başına alt örnek boyutu ψ** ile yapılır
(varsayılan 256). c(256) = 10.24, c(1 000 000) = 26.79. Yol uzunluğu 8 olan bir
nokta doğru tanımla s = 0.582, notun tanımıyla s = 0.813 alır.

Ek olarak not ağaçların "noktalar tamamen ayrılana kadar" büyüdüğünü söylüyor;
gerçekte yükseklik ⌈log₂ ψ⌉ ile sınırlıdır ve yaprakta kalan m nokta için yola
c(m) eklenir.

Test: `TestIsolationForest::test_normalizasyon_psi_ile_yapilir`

### 6. Isolation Forest "0 = normal" yorumu (26-IF)

s = 0 için E[h] sonsuz olmalı. Ölçülen: 1000 standart normal noktada medyan
skor ≈ 0.45, en küçük > 0.3. Makalenin yorumu: 0.5'in belirgin altı normal, 1'e
yakın anomali. Notun Python örneğindeki `decision_function`'ın sklearn'de ters
işaretli ve ofsetli olduğu (negatif = anomali) da notta yok.

Test: `TestIsolationForest::test_normal_noktalar_sifira_inmez`

### 7. K-Means ile Manhattan mesafesi (22-K-Means)

Not atamada Manhattan'ın da kullanılabileceğini söylüyor. Güncelleme adımı
ortalama aldığı sürece tutarsızdır: ortalama kare Öklid'i, medyan Manhattan'ı
küçültür. Karşılığı K-Medyanlar'dır. Manhattan ile atayıp ortalamayla güncellemek
amaç fonksiyonunun monoton azalmasını garanti etmez.

### 8. Hiyerarşik kümelemede bağlantı yöntemi hiç yok (24-Hierarchical)

"En yakın iki küme birleştirilir" diyor ama iki **küme** arasındaki mesafeyi
(tekli, tam, ortalama, Ward) tanımlamıyor. Sonucu en çok etkileyen parametre bu.
Test verisinde tekli ve Ward bağlantısı aynı veride farklı kümeler üretir.

Test: `TestHiyerarsik::test_baglanti_yontemi_sonucu_degistirir`

### 9. Dış metrikler ve küresellik yanlılığı yok (23-Metrics)

Not yalnızca üç iç metriği anlatıyor. Etiketli karşılaştırma ve kararlılık için
gereken dış metrikler (ARI, NMI, homojenlik/tamlık) yok. Daha önemlisi, iç
metriklerin **küresel kümeleri ödüllendirdiği** söylenmiyor: iç içe halkalarda
kusursuz DBSCAN kümelemesi (ARI 1.000) silhouette, CH ve DB'nin üçünde de yanlış
K-Means kümelemesinden (ARI -0.002) kötü puan alıyor.

Test: `TestKuresellikYanliligi`

---

## Kaynağın kendisi eksik

### 10. PCA notu cümlenin ortasında bitiyor (21-PCA)

PDF 5 sayfa ve son cümle PDF'in kendisinde yarım: "İdeal olarak veri setinizdeki
toplam varyansın büyük bir kısmını (örneğin". PyMuPDF ve pdftotext aynı metni
veriyor; çıkarma hatası değil. Muhtemelen devamı bileşen sayısı seçimiydi. Bu depo
o kısmı standart literatürden tamamladı (`bilesen_sayisi_sec`: kümülatif varyans
eşiği, Kaiser, dirsek).

---

## Doğrulanan hesaplar (tutanlar)

| Konu | Notta | Hesaplanan |
|---|---|---|
| Box-Cox λ = 0, y = [1,2,4,8,16] | [0, 0.693, 1.386, 2.079, 2.773] | aynı |
| Box-Cox λ = 0.5, y = 4 | 2 | 2 |
| Box-Cox ters formülü | (λz+1)^(1/λ), exp(z) | doğru |
| Yeo-Johnson pozitif taraf (λ = 0) | 0, ln2, ln4 | aynı |
| Yeo-Johnson pozitif ters formülü | (λz+1)^(1/λ) - 1 | doğru |
| PCA adımları (n-1'li kovaryans, eigh, Z = XW) | | sklearn PCA ile aynı |
| K-Means WCSS k ile monoton azalır | | doğrulandı |
| K-Means++ rastgele başlatmadan iyi | | doğrulandı (200 deneme) |
| Hiyerarşik: 7 nokta → 6 birleşme | | doğrulandı |
| DBSCAN çekirdek / sınır / gürültü tanımı | | sklearn ile aynı |
| DBSCAN farklı yoğunlukta başarısız olabilir | | doğrulandı |
| Silhouette, DB, CH formülleri | | sklearn ile aynı (15 senaryo) |
| IF c(n) formülü | | sklearn `_average_path_length` ile aynı |
| IF `{2,3,4,5,100}`, x < 50 → derinlik 1 | | doğrulandı; s = 0.742 (ψ = 5) |
| IF `[10,12,11,13,200]` → 200 en anormal | | doğrulandı |

---

## Telif notu

Ders notu PDF'leri bu depoya **dahil edilmemiştir** ve eklenmemelidir; telif
hakları kendi sahibine aittir. Depodaki tüm metin ve kod özgün olarak yazılmıştır.
Notlardaki birkaç satırlık öğretici diziler, formülün takip edilebilmesi için
kaynak gösterilerek `src/gozetimsiz/veri/ders_verileri.py` içinde yeniden
üretilmiştir.
