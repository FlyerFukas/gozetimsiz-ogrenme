# gozetimsiz-ogrenme

**Are the clusters you found real? A Python library, written from scratch in NumPy with Turkish naming, for clustering, PCA, anomaly detection and cluster evaluation. Checked against scikit-learn and SciPy with 275 tests.** · [Türkçe](README.md)

![DBSCAN and K-Means on nested rings](docs/ic-metrikler-yaniltir.png)

On two nested rings, DBSCAN recovers the true clusters (ARI 1.000) and K-Means misses them (ARI -0.002). The silhouette score still gives K-Means twice the points, 0.327 against 0.158. If you had picked the algorithm by silhouette, you would have picked the wrong one.

```bash
git clone https://github.com/FlyerFukas/gozetimsiz-ogrenme.git
cd gozetimsiz-ogrenme
pip install -e ".[test]"
python ornekler/01-musteri-segmentasyonu.py   # customer segmentation example
pytest                                        # 275 passed
```

## What is inside

- K-Means with K-Means++, hierarchical clustering with four linkage methods, DBSCAN and Isolation Forest.
- PCA, Box-Cox and Yeo-Johnson transforms.
- Internal metrics (silhouette, Davies-Bouldin, Calinski-Harabasz) and external ones (ARI, NMI, V-measure, Fowlkes-Mallows).
- Choosing the number of clusters with the elbow, silhouette and gap statistic, plus a stability score.

The library needs only NumPy. scikit-learn and SciPy are used by the tests and examples. Names and docs are in Turkish.

## Background

I worked through the unsupervised learning notes of Atıl Samancıoğlu's machine learning course and recomputed the examples. Ten points were wrong, incomplete or unfinished, and they are [documented with corrections](dokuman/KAYNAK-NOTLARI.md). The course material itself is not in this repo.

Companion library: [gozetimli-ogrenme](https://github.com/FlyerFukas/gozetimli-ogrenme) for metrics, cross-validation and data leakage.

## Licence

Source-available. Free for noncommercial use under [PolyForm Noncommercial 1.0.0](LICENSE); commercial use needs a licence, see [COMMERCIAL.md](COMMERCIAL.md).
