# Örnekler

```bash
pip install -e ".[ornek]"
python ornekler/01-musteri-segmentasyonu.py
python ornekler/02-ders-hesaplari.py
python ornekler/03-readme-gorseli.py
```

| Betik | Ne gösteriyor |
|---|---|
| **01-musteri-segmentasyonu.py** | Sentetik müşteri verisinde uçtan uca akış: Yeo-Johnson, PCA, k seçimi (dirsek, silhouette, gap, kararlılık), K-Means, Isolation Forest |
| **02-ders-hesaplari.py** | Ders notlarındaki örnekleri yeniden hesaplar; tutmayanları işaretler |
| **03-readme-gorseli.py** | İç içe halkalarda DBSCAN ve K-Means'i karşılaştırıp `docs/ic-metrikler-yaniltir.png` görselini üretir |

## 01: ölçülen ders

4 gerçek segment ve 15 olağandışı müşteri:

| Durum | Dirsek | Silhouette | Gap |
|---|---|---|---|
| Anomaliler verideyken | 3 | 5 | 5 |
| Anomaliler ayıklandıktan sonra | 4 | 4 | 4 |

k = 5'te küme boyutları `[250, 250, 250, 250, 15]`: beşinci "segment" anomalilerin
kendisi. Isolation Forest 15 anomalinin 15'ini yakalıyor (ilk 15 vakanın %100'ü
gerçek). Temiz veride k = 4 ile gerçek segmentlerle ARI 1.000.

Veri sentetiktir; gerçek müşteri verisi değildir.
