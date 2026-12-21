# Unsupervised Learning

<p align="center">
  <img src=".github/kapak.gif" alt="K-Means cuts two rings in half, DBSCAN finds both, yet a popular score still prefers K-Means" width="100%">
</p>

<p align="center"><b>Are the clusters you found real? Clustering, PCA, anomaly detection and evaluation in plain NumPy.</b></p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-PolyForm%20Noncommercial-0b2545" alt="license: PolyForm Noncommercial"></a>
  <a href="https://github.com/FlyerFukas/unsupervised-learning/actions/workflows/testler.yml"><img src="https://github.com/FlyerFukas/unsupervised-learning/actions/workflows/testler.yml/badge.svg" alt="tests"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/needs-NumPy%20only-013243" alt="needs: NumPy only"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> · <a href="#what-is-inside">What is inside</a> · <a href="dokuman/">Docs</a> · <a href="README.tr.md">Türkçe</a>
</p>

On two nested rings, DBSCAN recovers the true clusters (ARI 1.000) and K-Means misses them (ARI -0.002). The silhouette score still gives K-Means twice the points, 0.327 against 0.158. If you had picked the algorithm by silhouette, you would have picked the wrong one.

## Quick start

```bash
git clone https://github.com/FlyerFukas/unsupervised-learning.git
cd unsupervised-learning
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

Companion library: [supervised-learning](https://github.com/FlyerFukas/supervised-learning) for metrics, cross-validation and data leakage.

## Licence

Source-available. Free for noncommercial use under [PolyForm Noncommercial 1.0.0](LICENSE); commercial use needs a licence, see [COMMERCIAL.md](COMMERCIAL.md).
