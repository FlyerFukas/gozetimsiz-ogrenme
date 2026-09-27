# Claude Code için repo rehberi

Bu depo bir **referans kütüphanesi**dir: kümeleme, boyut indirgeme, anomali
tespiti ve bunların değerlendirilmesi için kullanılır. Kardeş depo
[gozetimli-ogrenme](https://github.com/FlyerFukas/gozetimli-ogrenme) metrik ve
çapraz doğrulama tarafını kapsar.

## Başka bir projede kullanmak

```bash
pip install "gozetimsiz-ogrenme @ git+https://github.com/FlyerFukas/gozetimsiz-ogrenme.git"
# ya da yerel: pip install -e <yerel-klon-yolu>/gozetimsiz-ogrenme
```

## Bir kümeleme/anomali işi yaparken izlenecek sıra

1. **Ölçekle ve çarpıklığı gider.** `GucDonusturucu("yeo-johnson")`. Mesafe tabanlı
   her algoritma (K-Means, DBSCAN, hiyerarşik, silhouette) ölçeğe duyarlıdır.
2. **Boyut yüksekse PCA.** `TBA(0.9)` ya da `TBA(0.95)`. Boyutun laneti mesafeleri
   anlamsızlaştırır.
3. **Önce anomalileri ayıkla.** `IzolasyonOrmani`. Ayıklanmazsa k seçim yöntemleri
   anomali grubunu bir segment sayar (ölçüldü: `ornekler/01-musteri-segmentasyonu.py`).
4. **k'yı en az iki yöntemle seç.** `dirsek_noktasi`, `siluet_tarama`,
   `gap_istatistigi`. Gap, "hiç yapı yok" (k = 1) diyebilen tek yöntemdir.
5. **Kararlılığı ölç.** `kararlilik_skoru`. ARI < 0.6 ise bulunan yapı şans eseri.
6. **Algoritma seçimi için iç metriklere güvenme.** Silhouette, DB ve CH küresel
   kümeleri ödüllendirir; iç içe halkalarda kusursuz DBSCAN'i yanlış K-Means'ten
   kötü puanlar. İç metrikler yalnızca "aynı algoritmada hangi k?" için güvenilir.
7. **Rapor:** k gerekçesi, nokta başına silhouette dağılımı, kararlılık, küme
   boyutları, gürültü oranı, her kümenin iş dilinde tarifi. Tam liste:
   `dokuman/degerlendirme.md` § 8.

Öğrenen her adım (dönüştürücü λ'sı, PCA, ölçekleyici) eğitim verisinde fit edilir,
yeni veriye yalnızca `transform` uygulanır.

## Kod yazma kuralları

- **Dil:** kod, yorum, docstring, hata mesajı, test adı Türkçe (`kume_sayisi_`,
  `etiketler_`, `siluet_skoru`). Tutarlılığı bozma.
- **Bağımlılık:** `src/gozetimsiz/` yalnızca NumPy kullanır. scikit-learn ve SciPy
  yalnızca `testler/` ve `ornekler/` içinde.
- **Öğrenilen öznitelikler** sklearn geleneğiyle sonda alt çizgi alır (`merkezler_`).
- **Hata mesajı** sorunu ve çözümü birlikte söyler.
- **Uzun tire (em dash) kullanma.** Nokta, virgül veya iki nokta kullan.

## Test kuralları

- sklearn/SciPy karşılığı olan her fonksiyon için `test_scipy_sklearn_uyumu.py`
  içine karşılaştırma ekle.
- Bir test tutmuyorsa toleransı büyütmeden önce **nedenini ölç.** Bu depoda iki
  örnek var: K-Means örtüşen kümelerde farklı ama eşit WCSS'li yerel optimuma
  iniyor (test ikiye bölündü, nedeni docstring'de); bir hiyerarşik test beklentisi
  yanlıştı ve sklearn karşılaştırmasıyla düzeltildi.
- Ders notunda **olmayan** bir değeri "notta" diye gösterme.

```bash
pytest               # 275 test
pytest -m ders -v    # ders notu doğrulamaları
pytest -m uyum       # sklearn / SciPy uyumu
```

## Kaynak materyal ve telif

İçerik Atıl Samancıoğlu'nun ML kursundaki gözetimsiz öğrenme ders notları (20-26)
çalışılarak yazıldı. **PDF'ler depoya asla eklenmez** (`.gitignore`'da `*.pdf`).
Notlarda bulunan 10 tutarsızlık `dokuman/KAYNAK-NOTLARI.md` ve
`gozetimsiz.veri.ders_verileri.KAYNAK_NOTLARI` içinde.

## Git

```bash
git config user.name "FlyerFukas"
git config user.email "250136320+FlyerFukas@users.noreply.github.com"
```

`https://www.linkedin.com/in/furkanakduman/` ile commit atma.
