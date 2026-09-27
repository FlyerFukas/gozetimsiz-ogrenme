# Güç dönüşümleri (Box-Cox, Yeo-Johnson) ve PCA

Kaynak ders notları: `20-BoxCox_Transformation.pdf`, `21-Principal_Component_Analysis.pdf`
Kod: [`donusum.py`](../src/gozetimsiz/donusum.py), [`pca.py`](../src/gozetimsiz/pca.py)

> Bu iki notta **iki hesap hatası, bir yanlış iddia ve yarım kalan bir metin**
> tespit edildi. Ayrıntı: [KAYNAK-NOTLARI.md](KAYNAK-NOTLARI.md).

Bu iki konunun gözetimsiz öğrenmede yeri ön işlemedir: mesafe tabanlı kümeleme
(K-Means, DBSCAN, hiyerarşik) çarpık ve ilişkili özelliklerde kötü çalışır.

---

## 1. Neden dönüşüm?

Gelir, fiyat, ziyaret sayısı gibi değişkenler genellikle sağa çarpıktır: çoğu
değer küçük, birkaç değer çok büyük. Mesafe tabanlı bir algoritmada bu birkaç
büyük değer tüm mesafeleri domine eder.

```python
from gozetimsiz.donusum import carpiklik
carpiklik(y)     # 0 simetrik; |değer| > 1 belirgin çarpıklık
```

## 2. Box-Cox

```
y(λ) = (y^λ - 1) / λ     λ ≠ 0
y(λ) = ln(y)             λ = 0
```

| λ | Etkisi |
|---|---|
| 1 | Hiçbir şey (yalnızca 1 kaydırır) |
| 0.5 | Karekök ailesi |
| 0 | Logaritma |
| -1 | Ters (1/y) ailesi |

**Yalnızca y > 0.** Veride sıfır varsa sabit eklemek mümkün ama keyfîdir: +1 mi,
+0.001 mi? Sonuç eklenen sabite duyarlıdır. Yeo-Johnson bu sorunu ortadan kaldırır.

### λ nasıl seçilir?

Not "maksimum log-likelihood ile" diyor ama nasıl yapıldığını anlatmıyor. Profil
log-olabilirlik:

```
llf(λ) = (λ - 1) Σ ln y  -  (n/2) ln σ²(y_λ)
```

İlk terim dönüşümün Jacobian'ıdır: o olmasa her zaman ölçeği küçülten λ
kazanırdı. `lambda_bul` bu fonksiyonu altın oran aramasıyla en büyük yapar;
sonuç `scipy.stats.boxcox` ile 1e-4 içinde aynıdır.

```python
from gozetimsiz.donusum import lambda_bul, box_cox, box_cox_ters
lam = lambda_bul(y, yontem="box-cox")
z = box_cox(y, lam)
geri = box_cox_ters(z, lam)       # tahminleri orijinal ölçeğe döndürmek için
```

## 3. Yeo-Johnson

```
y >= 0, λ ≠ 0 :   ((y+1)^λ - 1) / λ
y >= 0, λ = 0 :   ln(y + 1)
y <  0, λ ≠ 2 :  -((-y+1)^(2-λ) - 1) / (2-λ)
y <  0, λ = 2 :  -ln(-y + 1)
```

**Dikkat edilmesi gereken nokta** (ve ders notunun örnekte yaptığı hata):
pozitif ve negatif dallar **farklı λ değerlerinde** logaritmaya geçer. Pozitif
dalda λ = 0, negatif dalda λ = 2. λ = 0 için y = -3'ün dönüşümü -ln 4 değil
**-7.5**'tir.

| y | Notta (λ = 0) | Doğrusu |
|---|---|---|
| -3 | -1.386 | **-7.5** |
| -1 | -0.693 | **-1.5** |
| 0 | 0 | 0 |
| 1 | 0.693 | 0.693 |
| 3 | 1.386 | 1.386 |

Notun negatif dal için verdiği **ters formülde** de işaret hatası var; doğrusu
`y = 1 - [1 - (2-λ)z]^(1/(2-λ))`.

## 4. Hangisi?

| Veri | Seçim |
|---|---|
| Tamamen pozitif | Box-Cox (ya da Yeo-Johnson, sonuçlar yakındır) |
| Sıfır veya negatif içeriyor | Yeo-Johnson |
| Sayım verisi, çok sıfır | Önce iş anlamına bakın; sıfırlar ayrı bir grup olabilir |

`GucDonusturucu` her sütun için ayrı λ öğrenir ve isteğe bağlı olarak
standartlaştırır (sklearn `PowerTransformer` ile aynı sonucu verir). **λ bir
öğrenilen parametredir;** yeni veriye uygularken eğitim λ'sı kullanılır, yeniden
öğrenilmez.

---

## 5. PCA

### Ne işe yarar?

- **Boyutun laneti:** boyut arttıkça tüm noktalar birbirine eşit uzaklıkta
  görünmeye başlar ve mesafe tabanlı kümeleme anlamını yitirir. PCA ile önce
  boyut indirmek, K-Means ve DBSCAN'i çoğu zaman belirgin şekilde iyileştirir.
- **Görselleştirme:** 2 veya 3 bileşene indirip kümeleri görmek.
- **İlişkili özellikleri birleştirmek:** notun "oda büyüklüğü + oda sayısı =
  ev büyüklüğü" örneği.

### Adımlar (notla aynı)

1. **Standartlaştır:** z = (x - μ) / σ
2. **Kovaryans matrisi:** C = XᵀX / (n - 1)
3. **Özdeğer ayrışımı:** Cv = λv
4. **Sırala, ilk k'yı seç:** büyük özdeğer = çok varyans
5. **İzdüşüm:** Z = X · W

```python
from gozetimsiz.pca import TBA
tba = TBA(0.95, standartlastir=True).fit(X)    # varyansın %95'ini tutacak kadar bileşen
Z = tba.transform(X)
tba.bilesen_sayisi_, tba.aciklanan_varyans_orani_
```

Sonuçlar sklearn `PCA` ile aynıdır (özdeğerler 1e-8 göreli hassasiyette).

### Standartlaştırma ne zaman zorunlu?

Özellikler farklı birimdeyse (TL ile yaş). Test dosyasında standart sapması 1000
olan bir özellik, ölçeklenmemiş PCA'da ilk bileşenin %99.9'unu tek başına
oluşturur. Tüm özellikler aynı birimdeyse (piksel değerleri gibi) ve
varyans farkı anlamlıysa standartlaştırmayabilirsiniz.

### Kaç bileşen?

Notun bu kısmı PDF'te yarım kalıyor. Standart ölçütler:

| Yöntem | Kural | `bilesen_sayisi_sec(yontem=...)` |
|---|---|---|
| Kümülatif varyans | Toplam varyansın %90-95'i | `"esik"` |
| Kaiser | Özdeğer > 1 (yalnızca standartlaştırılmış veride) | `"kaiser"` |
| Dirsek (scree) | Açıklanan varyans eğrisindeki kırılım | `"dirsek"` |
| Görselleştirme | 2 veya 3 | doğrudan `TBA(2)` |

### "Bilgi kaybı olmadan" değil

Not bunu PCA'nın avantajı olarak sayıyor. Doğru değil: k < d bileşen tutulduğunda
kayıp, atılan özdeğerlerin toplamıdır. `yeniden_yapilandirma_hatasi` bunu
ölçer ve testte eğitim verisinde atılan özdeğer toplamına eşit çıktığı
doğrulanır. Doğru ifade: *"verilen k için kaybı en aza indiren doğrusal izdüşüm."*

Bu kayıp aynı zamanda bir **anomali skorudur**: normal veri düşük boyutlu
yapıya uyar ve iyi yeniden yapılandırılır; anomaliler uymaz.

### Sınırlar

- **Doğrusaldır.** Veri eğri bir yüzey üzerindeyse (ör. İsviçre rulosu) PCA onu
  açamaz; t-SNE, UMAP veya kernel PCA gerekir.
- **Yorumlanabilirliği düşürür.** "Bileşen 1" bir özellik değil, özelliklerin
  ağırlıklı toplamıdır. `bilesenler_` (yükler) matrisine bakarak yorumlayın.
- **Varyans = önem varsayımı.** Sınıfları ayıran bilgi düşük varyanslı bir
  yönde olabilir; PCA onu atar.
- **İşaret belirsizliği:** bir özvektörün -1 katı da özvektördür. Bu
  implementasyon her bileşenin en büyük yükünü pozitif yapar; başka bir
  kütüphaneyle karşılaştırırken mutlak değere bakın.
