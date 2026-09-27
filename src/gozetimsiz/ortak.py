"""Modüller arasında paylaşılan küçük yardımcılar: girdi doğrulama ve mesafeler."""

from __future__ import annotations

import numpy as np

__all__ = ["matrise_cevir", "etiketlere_cevir", "ikili_mesafeler", "uretec_al"]


def matrise_cevir(X, *, ad: str = "X") -> np.ndarray:
    """Girdiyi (n_ornek, n_ozellik) biçiminde float matrise çevirir.

    Tek boyutlu dizi tek özellikli veri kabul edilir ve (n, 1) yapılır.
    NaN/sonsuz değer varsa erken hata verir: kümeleme algoritmalarının
    çoğu NaN'ı sessizce yayar ve sonuç anlamsızlaşır.
    """
    dizi = np.asarray(X, dtype=float)
    if dizi.ndim == 1:
        dizi = dizi.reshape(-1, 1)
    if dizi.ndim != 2:
        raise ValueError(f"{ad} 2 boyutlu olmalı; şekil {dizi.shape} geldi.")
    if dizi.shape[0] == 0:
        raise ValueError(f"{ad} boş olamaz.")
    if not np.all(np.isfinite(dizi)):
        raise ValueError(f"{ad} NaN veya sonsuz değer içeriyor; önce doldurun veya çıkarın.")
    return dizi


def etiketlere_cevir(etiketler, n: int | None = None) -> np.ndarray:
    """Küme etiketlerini 1 boyutlu diziye çevirir, uzunluğu kontrol eder."""
    dizi = np.asarray(etiketler).ravel()
    if n is not None and dizi.size != n:
        raise ValueError(f"etiket sayısı ({dizi.size}) örnek sayısına ({n}) eşit olmalı.")
    return dizi


def ikili_mesafeler(A, B=None, *, olcu: str = "oklid") -> np.ndarray:
    """A ile B arasındaki tüm mesafeler, (len(A), len(B)) matrisi.

    olcu: "oklid" (Euclidean), "manhattan", "kosinus" (1 - kosinüs benzerliği).

    Öklid için ||a-b||² = ||a||² + ||b||² - 2a·b açılımı kullanılır; sayısal
    olarak çok küçük negatifler 0'a kırpılır.
    """
    A = matrise_cevir(A, ad="A")
    B = A if B is None else matrise_cevir(B, ad="B")
    if A.shape[1] != B.shape[1]:
        raise ValueError("A ve B aynı sayıda özelliğe sahip olmalı.")
    if olcu == "oklid":
        kare = (np.sum(A**2, axis=1)[:, None] + np.sum(B**2, axis=1)[None, :]
                - 2.0 * A @ B.T)
        return np.sqrt(np.maximum(kare, 0.0))
    if olcu == "manhattan":
        return np.abs(A[:, None, :] - B[None, :, :]).sum(axis=2)
    if olcu == "kosinus":
        na = np.linalg.norm(A, axis=1)[:, None]
        nb = np.linalg.norm(B, axis=1)[None, :]
        if np.any(na == 0) or np.any(nb == 0):
            raise ValueError("Kosinüs mesafesi sıfır vektör için tanımsızdır.")
        return np.clip(1.0 - (A @ B.T) / (na * nb), 0.0, 2.0)
    raise ValueError(f"olcu 'oklid', 'manhattan' veya 'kosinus' olmalı; '{olcu}' geldi.")


def uretec_al(tohum) -> np.random.Generator:
    """int, None veya hazır Generator kabul eder."""
    if isinstance(tohum, np.random.Generator):
        return tohum
    return np.random.default_rng(tohum)
