"""Ekstraksi fitur untuk model ML klasik.

Fitur dirancang mengikuti cara radiolog menilai mamografi:
- intensitas dan histogram (kepadatan jaringan),
- tekstur GLCM dan LBP (pola jaringan),
- HOG (arah tepi; tepi berduri/spiculated menghasilkan pola khas),
- bentuk area paling terang (kebulatan, kekasaran tepi) ~ kriteria BI-RADS,
- ciri radiologis dari hasil SEGMENTASI massa (core/pipeline.py): kebulatan, solidity,
  kekasaran & ketajaman tepi, jumlah duri, kontras, densitas, tekstur di dalam massa.
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern
from skimage.measure import label, regionprops

from .pipeline import RADIO_KEYS, radiomic_vector

FEATURE_VERSION = 3


def _intensity(img: np.ndarray, mask: np.ndarray) -> list[float]:
    vals = img[mask].astype(np.float32) if mask.any() else img.astype(np.float32).ravel()
    mean, std = float(vals.mean()), float(vals.std() + 1e-6)
    z = (vals - mean) / std
    pct = np.percentile(vals, [5, 25, 50, 75, 95, 99]).tolist()
    hist = np.histogram(vals, bins=32, range=(0, 256))[0].astype(np.float32)
    hist /= hist.sum() + 1e-6
    entropy = float(-(hist[hist > 0] * np.log2(hist[hist > 0])).sum())
    return [mean, std, float((z ** 3).mean()), float((z ** 4).mean()), entropy, *pct, *hist.tolist()]


def _glcm(img: np.ndarray) -> list[float]:
    q = (img // 8).astype(np.uint8)  # 32 tingkat keabuan
    g = graycomatrix(q, distances=[1, 3, 5], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                     levels=32, symmetric=True, normed=True)
    feats = []
    for prop in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"):
        feats.extend(graycoprops(g, prop).mean(axis=1).tolist())
    return feats


def _lbp(img: np.ndarray, mask: np.ndarray) -> list[float]:
    feats = []
    for p, r in ((8, 1), (16, 2)):
        codes = local_binary_pattern(img, p, r, method="uniform")
        vals = codes[mask] if mask.any() else codes.ravel()
        h = np.histogram(vals, bins=p + 2, range=(0, p + 2))[0].astype(np.float32)
        feats.extend((h / (h.sum() + 1e-6)).tolist())
    return feats


def _hog(img: np.ndarray) -> list[float]:
    small = cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA)
    return hog(small, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2),
               feature_vector=True).astype(np.float32).tolist()


def _axis(reg, which: str) -> float:
    """Kompatibel dengan scikit-image lama dan baru."""
    new = getattr(reg, f"axis_{which}_length", None)
    return float(new if new is not None else getattr(reg, f"{which}_axis_length"))


def _bright_region_shape(img: np.ndarray, mask: np.ndarray) -> list[float]:
    """Bentuk area paling padat/terang (kandidat massa)."""
    vals = img[mask] if mask.any() else img.ravel()
    thr = np.percentile(vals, 97)
    blob = (img >= thr) & mask
    blob = cv2.morphologyEx(blob.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    lab = label(blob)
    if lab.max() == 0:
        return [0.0] * 7
    reg = max(regionprops(lab), key=lambda r: r.area)
    area = float(reg.area)
    perim = float(reg.perimeter) + 1e-6
    return [
        area / blob.size,
        float(reg.solidity),
        float(reg.eccentricity),
        float(reg.extent),
        perim ** 2 / (4 * np.pi * area),   # 1 = bulat sempurna; makin besar makin tidak beraturan
        float(lab.max()),                   # jumlah area terang terpisah
        float(_axis(reg, "major") / (_axis(reg, "minor") + 1e-6)),
    ]


def extract_features(img: np.ndarray) -> np.ndarray:
    """img: citra hasil preprocess (uint8, persegi). Mengembalikan vektor fitur."""
    if img.shape[0] != 256:  # fitur selalu dihitung pada 256 px (cepat dan konsisten)
        img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
    mask = img > 10  # abaikan padding hitam
    feats = (_intensity(img, mask) + _glcm(img) + _lbp(img, mask)
             + _bright_region_shape(img, mask) + _hog(img))
    arr = np.concatenate([np.asarray(feats, dtype=np.float32), radiomic_vector(img)])  # ciri radiologis di akhir
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


GROUP_LABELS = {
    "intensity": "Intensitas & histogram",
    "glcm": "Tekstur GLCM",
    "lbp": "Tekstur LBP",
    "shape": "Bentuk area terang",
    "hog": "Arah tepi (HOG)",
    "radio": "Ciri radiologis hasil segmentasi",
}


def feature_groups() -> dict:
    """Rentang indeks tiap kelompok fitur di dalam vektor fitur."""
    img = np.full((256, 256), 100, np.uint8)
    cv2.circle(img, (128, 128), 40, 200, -1)
    mask = img > 10
    sizes = [("intensity", len(_intensity(img, mask))), ("glcm", len(_glcm(img))), ("lbp", len(_lbp(img, mask))),
             ("shape", 7), ("hog", len(_hog(img))), ("radio", len(RADIO_KEYS))]
    out, start = {}, 0
    for name, n in sizes:
        out[name] = (start, start + n)
        start += n
    return out
