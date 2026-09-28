"""README görseli: iç metrikler yanlış algoritmayı ödüllendirir.

İç içe halkalarda DBSCAN gerçeği kusursuz bulur, K-Means bulamaz; silhouette
ise K-Means'e daha yüksek puan verir. Bütün sayılar bu depodaki kütüphaneyle
hesaplanır, görselde elle yazılmış rakam yoktur.

    pip install matplotlib
    python ornekler/03-readme-gorseli.py     # docs/ic-metrikler-yaniltir.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.datasets import make_circles  # noqa: E402

from gozetimsiz.kumeleme import DBSCAN, KOrtalamalar  # noqa: E402
from gozetimsiz.metrikler import dis, ic  # noqa: E402

CIKTI = Path(__file__).resolve().parents[1] / "docs" / "ic-metrikler-yaniltir.png"

# testler/test_metrikler.py::TestKuresellikYanliligi ile aynı kurulum
X, y = make_circles(400, factor=0.4, noise=0.04, random_state=0)
db = DBSCAN(eps=0.2, min_nokta=5).fit(X)
km = KOrtalamalar(2, tohum=0).fit(X)

Xd, yd = ic.gurultuyu_ayikla(X, db.etiketler_)
sonuclar = [
    ("DBSCAN", db.etiketler_, dis.duzeltilmis_rand(y, db.etiketler_), ic.siluet_skoru(Xd, yd)),
    ("K-Means", km.etiketler_, dis.duzeltilmis_rand(y, km.etiketler_), ic.siluet_skoru(X, km.etiketler_)),
]

RENK = ["#2563eb", "#f59e0b", "#9ca3af"]
fig, eksenler = plt.subplots(1, 2, figsize=(10, 5.2), dpi=128)
for eksen, (ad, etiket, ari, siluet) in zip(eksenler, sonuclar):
    renkler = [RENK[e] if e >= 0 else RENK[2] for e in etiket]
    eksen.scatter(X[:, 0], X[:, 1], c=renkler, s=12, linewidths=0)
    eksen.set_aspect("equal")
    eksen.set_xticks([])
    eksen.set_yticks([])
    for kenar in eksen.spines.values():
        kenar.set_color("#e5e7eb")
    eksen.set_title(ad, fontsize=15, fontweight="bold", loc="left")
    eksen.text(0.0, -0.09, f"Gerçeğe uyum (ARI): {ari:.3f}", transform=eksen.transAxes,
               fontsize=12, fontweight="bold" if ari > 0.9 else "normal")
    eksen.text(0.0, -0.16, f"Silhouette: {siluet:.3f}", transform=eksen.transAxes,
               fontsize=12, fontweight="bold" if siluet == max(s[3] for s in sonuclar) else "normal")

fig.suptitle("Doğru kümeleme, iç metrikte kaybediyor", fontsize=17, fontweight="bold",
             x=0.06, ha="left", y=0.98)
fig.text(0.06, 0.895, "Silhouette küresel küme varsayar: 'hangi k?' sorusuna cevap verir, "
         "'hangi algoritma?' sorusuna veremez.", fontsize=11, color="#4b5563")
fig.subplots_adjust(left=0.06, right=0.97, top=0.84, bottom=0.17, wspace=0.12)

CIKTI.parent.mkdir(exist_ok=True)
fig.savefig(CIKTI, facecolor="white")
for ad, _, ari, siluet in sonuclar:
    print(f"{ad:8s} ARI={ari:.3f}  silhouette={siluet:.3f}")
print(f"yazıldı: {CIKTI}")
