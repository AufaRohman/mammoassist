"""Tahap ANALISIS citra: segmentasi massa, pengukuran ciri radiologis, dan penjelasan jinak vs ganas.

Alur lengkap aplikasi (mengikuti alur kerja pengolahan citra medis):
  1. Akuisisi      : unggah mamografi + tandai lokasi massa
  2. Preprocessing : potong area massa, skala abu-abu, median filter (kurangi noise), seragamkan ukuran
  3. Processing    : CLAHE (perjelas kontras) dan deteksi tepi
  4. Analisis      : segmentasi massa (Otsu + morfologi) -> ukur ciri bentuk/tepi/tekstur -> klasifikasi ML
  5. Visualisasi   : peluang ganas, rekomendasi, dan alasan (ciri mana yang mirip jinak/ganas)

Ciri yang diukur mengikuti kriteria BI-RADS untuk massa:
  - bentuk (shape)   : bulat/oval (cenderung jinak) vs tidak beraturan (curiga ganas)
  - tepi (margin)    : tegas/halus (cenderung jinak) vs kabur/berduri (curiga ganas)
  - densitas/tekstur : kepadatan dan keragaman jaringan di dalam massa
"""
from __future__ import annotations

import cv2
import numpy as np

SEG_SIZE = 256

# kunci, label, format tampilan, cara membaca (pengetahuan klinis)
RADIO_FEATURES = [
    ("circularity", "Kebulatan bentuk", "{:.2f}",
     "1 = bulat sempurna. Bulat/oval khas massa jinak; makin kecil makin tidak beraturan (curiga ganas)."),
    ("solidity", "Kepadatan bentuk (solidity)", "{:.2f}",
     "Luas massa ÷ luas 'bungkus karet'-nya. Mendekati 1 = tepi rata; kecil = banyak lekukan/duri."),
    ("irregularity", "Ketidakrataan jarak tepi", "{:.2f}",
     "Variasi jarak tepi ke pusat massa. Kecil = bentuk teratur; besar = bentuk tidak beraturan."),
    ("roughness", "Kekasaran garis tepi", "{:.2f}",
     "Panjang tepi asli ÷ tepi yang dihaluskan. 1 = tepi halus; makin besar makin bergerigi/berduri."),
    ("spicules", "Jumlah lekukan/duri tepi", "{:.0f}",
     "Lekukan dalam di sepanjang tepi. Massa berduri (spiculated) adalah tanda klasik keganasan."),
    ("aspect_ratio", "Rasio panjang ÷ lebar", "{:.2f}",
     "1 = bulat; besar = lonjong."),
    ("edge_sharpness", "Ketajaman tepi", "{:.1f}",
     "Seberapa tegas peralihan terang-gelap di garis tepi massa. Tepi kabur (indistinct) adalah tanda curiga; "
     "namun duri yang tajam juga menaikkan nilai ini, jadi lihat arah pada kolom 'khas jinak/ganas'."),
    ("contrast", "Kontras massa vs sekitar", "{:.1f}",
     "Selisih kecerahan massa dengan jaringan di sekitarnya (skala 0–255)."),
    ("density", "Kecerahan (densitas) massa", "{:.1f}",
     "Rata-rata kecerahan di dalam massa (0–255). Massa ganas sering lebih padat/terang."),
    ("heterogeneity", "Keragaman tekstur di dalam massa", "{:.1f}",
     "Simpangan baku kecerahan di dalam massa. Besar = isi massa tidak seragam."),
    ("entropy", "Entropi tekstur", "{:.2f}",
     "Ukuran keacakan pola jaringan di dalam massa."),
]
RADIO_KEYS = [k for k, *_ in RADIO_FEATURES]
RADIO_INFO = {k: {"label": l, "fmt": f, "how": h} for k, l, f, h in RADIO_FEATURES}


# --------------------------------------------------------------------------- segmentasi
def _fill_holes(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(np.uint8) * 255
    h, w = m.shape
    flood = m.copy()
    cv2.floodFill(flood, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 255)
    return (m | cv2.bitwise_not(flood)) > 0


def _pick_component(bw: np.ndarray, s: int) -> np.ndarray | None:
    n, lab, stats, cents = cv2.connectedComponentsWithStats(bw.astype(np.uint8))
    if n <= 1:
        return None
    c = s / 2
    yy, xx = np.ogrid[:s, :s]
    core = (yy - c) ** 2 + (xx - c) ** 2 <= (s / 8) ** 2  # pusat potongan = lokasi massa
    best, score = None, -1.0
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 0.004 * s * s:
            continue
        overlap = float((lab[core] == i).sum())
        dist = np.hypot(cents[i][0] - c, cents[i][1] - c) / s
        sc = overlap + area * 0.001 - dist * 50
        if sc > score:
            best, score = i, sc
    return None if best is None else lab == best


def segment_mass(img: np.ndarray) -> tuple[np.ndarray, dict]:
    """Pisahkan massa dari jaringan sekitarnya pada potongan area tumor (massa di tengah).

    Metode klasik: Gaussian blur -> ambang Otsu (dihitung di area tengah) -> opening/closing ->
    pilih objek di pusat -> isi lubang. Mengembalikan (mask bool SEG_SIZE x SEG_SIZE, info).
    """
    s = SEG_SIZE
    g = img if img.shape[0] == s else cv2.resize(img, (s, s), interpolation=cv2.INTER_AREA)
    sm = cv2.GaussianBlur(g, (0, 0), 2.0)
    content = g > 8
    central = np.zeros_like(content)
    a, b = int(s * 0.15), int(s * 0.85)
    central[a:b, a:b] = True
    vals = sm[central & content]
    if vals.size < 50:
        vals = sm[content] if content.sum() > 50 else sm.ravel()
    otsu, _ = cv2.threshold(vals.reshape(-1, 1).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    info = {"method": "Otsu", "threshold": float(otsu), "quality": "baik"}
    mask = None
    # Bila jaringan padat ikut tersegmentasi (objek terlalu besar), ambang dinaikkan bertahap.
    for t, method in ((otsu, "Otsu"), (np.percentile(vals, 70), "persentil 70"),
                      (np.percentile(vals, 82), "persentil 82"), (np.percentile(vals, 90), "persentil 90")):
        bw = ((sm >= t) & content).astype(np.uint8)
        bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel)
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel)
        comp = _pick_component(bw, s)
        if comp is None:
            continue
        comp = _fill_holes(comp)
        frac = comp.sum() / float(s * s)
        touches = comp[0, :].any() + comp[-1, :].any() + comp[:, 0].any() + comp[:, -1].any()
        mask, info = comp, {"method": method, "threshold": float(t), "quality": "baik"}
        if frac <= 0.40 and touches <= 1:
            break
    if mask is None or mask.sum() < 0.004 * s * s:
        yy, xx = np.ogrid[:s, :s]
        mask = (yy - s / 2) ** 2 + (xx - s / 2) ** 2 <= (s / 4) ** 2
        info = {"method": "lingkaran pusat (cadangan)", "threshold": None, "quality": "lemah"}
    elif mask.sum() / float(s * s) > 0.40:
        info["quality"] = "kurang tegas"
    info["area_fraction"] = round(float(mask.sum() / float(s * s)), 4)
    return mask, info


def segment_manual(img: np.ndarray, threshold: float, kernel: int = 5) -> tuple[np.ndarray, dict]:
    """Segmentasi dengan ambang dan ukuran morfologi yang dipilih pengguna (untuk halaman interaktif)."""
    s = SEG_SIZE
    g = img if img.shape[0] == s else cv2.resize(img, (s, s), interpolation=cv2.INTER_AREA)
    sm = cv2.GaussianBlur(g, (0, 0), 2.0)
    bw = ((sm >= threshold) & (g > 8)).astype(np.uint8)
    if kernel > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
        bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k)
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k)
    comp = _pick_component(bw, s)
    if comp is None:
        return np.zeros((s, s), bool), {"method": "manual", "threshold": float(threshold), "quality": "tidak ada objek",
                                         "area_fraction": 0.0, "raw": bw.astype(bool)}
    comp = _fill_holes(comp)
    frac = comp.sum() / float(s * s)
    return comp, {"method": "manual", "threshold": float(threshold), "area_fraction": round(float(frac), 4),
                  "quality": "kurang tegas" if frac > 0.40 else "baik", "raw": bw.astype(bool)}


def otsu_threshold(img: np.ndarray) -> float:
    """Ambang Otsu dari area tengah potongan (sama dengan segment_mass)."""
    s = SEG_SIZE
    g = img if img.shape[0] == s else cv2.resize(img, (s, s), interpolation=cv2.INTER_AREA)
    sm = cv2.GaussianBlur(g, (0, 0), 2.0)
    a, b = int(s * 0.15), int(s * 0.85)
    vals = sm[a:b, a:b][g[a:b, a:b] > 8]
    if vals.size < 50:
        vals = sm.ravel()
    t, _ = cv2.threshold(vals.reshape(-1, 1).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(t)


# --------------------------------------------------------------------------- ciri radiologis
def _contour(mask: np.ndarray):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(cs, key=cv2.contourArea) if cs else None


def radiomic_values(img: np.ndarray, mask: np.ndarray | None = None) -> tuple[dict, dict]:
    """Ukur ciri bentuk, tepi, dan tekstur massa. Mengembalikan (nilai, detail untuk visualisasi)."""
    s = SEG_SIZE
    g = img if img.shape[0] == s else cv2.resize(img, (s, s), interpolation=cv2.INTER_AREA)
    if mask is None:
        mask, _ = segment_mass(g)
    c = _contour(mask)
    vals = {k: 0.0 for k in RADIO_KEYS}
    detail = {"contour": c, "hull": None, "defects": []}
    if c is None or len(c) < 8:
        return vals, detail
    area = float(cv2.contourArea(c)) or 1.0
    perim = float(cv2.arcLength(c, True)) or 1.0
    hull = cv2.convexHull(c)
    detail["hull"] = hull
    vals["circularity"] = min(1.0, 4 * np.pi * area / perim ** 2)
    vals["solidity"] = area / max(1.0, float(cv2.contourArea(hull)))

    m = cv2.moments(c)
    cx, cy = (m["m10"] / m["m00"], m["m01"] / m["m00"]) if m["m00"] else (s / 2, s / 2)
    pts = c[:, 0, :].astype(np.float32)
    r = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
    vals["irregularity"] = float(r.std() / (r.mean() + 1e-6))

    # kekasaran: panjang tepi asli dibanding tepi yang dihaluskan (rata-rata bergerak sepanjang kontur)
    k = max(3, len(pts) // 25)
    ker = np.ones(k) / k
    sx = np.convolve(np.r_[pts[-k:, 0], pts[:, 0], pts[:k, 0]], ker, "same")[k:-k]
    sy = np.convolve(np.r_[pts[-k:, 1], pts[:, 1], pts[:k, 1]], ker, "same")[k:-k]
    smooth_len = float(np.hypot(np.diff(np.r_[sx, sx[:1]]), np.diff(np.r_[sy, sy[:1]])).sum())
    vals["roughness"] = perim / max(1.0, smooth_len)

    # lekukan/duri: cacat kecembungan yang cukup dalam dibanding jari-jari ekuivalen
    eq_r = np.sqrt(area / np.pi)
    try:
        hull_idx = cv2.convexHull(c, returnPoints=False)
        defects = cv2.convexityDefects(c, hull_idx) if hull_idx is not None and len(hull_idx) > 3 else None
    except cv2.error:
        defects = None
    if defects is not None:
        deep = [d for d in defects.reshape(-1, 4) if d[3] / 256.0 > 0.12 * eq_r]
        vals["spicules"] = float(len(deep))
        detail["defects"] = [tuple(c[d[2]][0]) for d in deep]

    if len(c) >= 5:
        (_, _), (ma, mi), _ = cv2.fitEllipse(c)
        vals["aspect_ratio"] = float(max(ma, mi) / max(1e-6, min(ma, mi)))

    gf = g.astype(np.float32)
    inside = mask.astype(bool)
    ring = cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))).astype(bool)
    ring &= ~inside & (g > 8)
    m_in = float(gf[inside].mean()) if inside.any() else 0.0
    m_out = float(gf[ring].mean()) if ring.any() else m_in
    vals["density"] = m_in
    vals["contrast"] = m_in - m_out
    vals["heterogeneity"] = float(gf[inside].std()) if inside.any() else 0.0
    hist = np.histogram(g[inside], bins=32, range=(0, 256))[0].astype(np.float32)
    hist /= hist.sum() + 1e-6
    vals["entropy"] = float(-(hist[hist > 0] * np.log2(hist[hist > 0])).sum())

    sm = cv2.GaussianBlur(gf, (0, 0), 1.5)
    gx, gy = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy) / 8.0
    band = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
    vals["edge_sharpness"] = float(mag[band].mean()) if band.any() else 0.0
    return {k: float(np.nan_to_num(v)) for k, v in vals.items()}, detail


def radiomic_vector(img: np.ndarray) -> np.ndarray:
    vals, _ = radiomic_values(img)
    return np.asarray([vals[k] for k in RADIO_KEYS], np.float32)


# --------------------------------------------------------------------------- acuan & penjelasan
def reference_stats(R: np.ndarray, y: np.ndarray, benign: int, malignant: int) -> dict:
    """Nilai khas tiap ciri pada massa jinak vs ganas di data latih + daya pembeda (AUC) tiap ciri."""
    from sklearn.metrics import roc_auc_score
    ref = {}
    yb, ym = y == benign, y == malignant
    if yb.sum() < 3 or ym.sum() < 3:
        return ref
    for j, k in enumerate(RADIO_KEYS):
        v = R[:, j]
        sel = yb | ym
        try:
            auc = float(roc_auc_score(ym[sel], v[sel]))
        except ValueError:
            auc = 0.5
        ref[k] = {
            "benign": [float(np.percentile(v[yb], q)) for q in (25, 50, 75)],
            "malignant": [float(np.percentile(v[ym], q)) for q in (25, 50, 75)],
            "auc": round(max(auc, 1 - auc), 3),
            "higher_in": "malignant" if auc >= 0.5 else "benign",
        }
    return ref


def explain_case(vals: dict, ref: dict | None) -> dict:
    """Bandingkan ciri pasien dengan nilai khas jinak & ganas. Hasil: baris tabel + ringkasan kalimat."""
    rows = []
    for k in RADIO_KEYS:
        info = RADIO_INFO[k]
        row = {"key": k, "label": info["label"], "how": info["how"], "value": vals.get(k, 0.0),
               "value_text": info["fmt"].format(vals.get(k, 0.0)).replace(".", ",")}
        r = (ref or {}).get(k)
        if r:
            mb, mm = r["benign"][1], r["malignant"][1]
            pos = 0.5 if abs(mm - mb) < 1e-9 else (vals.get(k, 0.0) - mb) / (mm - mb)
            spread = ((r["benign"][2] - r["benign"][0]) + (r["malignant"][2] - r["malignant"][0])) / 2
            ambiguous = abs(mm - mb) < 0.25 * spread  # nilai khas jinak & ganas hampir sama
            row.update(benign_text=info["fmt"].format(mb).replace(".", ","),
                       malignant_text=info["fmt"].format(mm).replace(".", ","),
                       benign_iqr=r["benign"], malignant_iqr=r["malignant"], auc=r["auc"],
                       position=float(np.clip(pos, -0.5, 1.5)),
                       lean="ganas" if pos > 0.5 else "jinak", ambiguous=bool(ambiguous),
                       strength=float(min(1.0, abs(pos - 0.5) * 2)))
        rows.append(row)
    has_ref = any("auc" in r for r in rows)
    if has_ref:
        rows.sort(key=lambda r: -r.get("auc", 0))
        useful = [r for r in rows if r.get("auc", 0) >= 0.55 and not r.get("ambiguous")]
        mal = [r for r in useful if r["lean"] == "ganas" and r["strength"] > 0.2][:3]
        ben = [r for r in useful if r["lean"] == "jinak" and r["strength"] > 0.2][:3]
        n_mal = sum(1 for r in useful if r["lean"] == "ganas")
    else:
        mal, ben, n_mal, useful = [], [], 0, []
    return {
        "rows": rows,
        "has_reference": has_ref,
        "toward_malignant": [r["label"] for r in mal],
        "toward_benign": [r["label"] for r in ben],
        "n_useful": len(useful),
        "n_toward_malignant": n_mal,
    }


# --------------------------------------------------------------------------- gambar tiap tahap
def _bgr(img):
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img


def histogram_image(before: np.ndarray, after: np.ndarray, w: int = 512, h: int = 170) -> np.ndarray:
    """Dua histogram (sebelum dan sesudah CLAHE) berdampingan, seperti pada materi 'Processing'."""
    canvas = np.full((h, w, 3), 255, np.uint8)
    half = w // 2
    for k, (img, title, color) in enumerate(((before, "Sebelum CLAHE", (120, 120, 120)),
                                             (after, "Sesudah CLAHE", (144, 116, 14)))):
        x0 = k * half + 12
        pw, ph = half - 24, h - 48
        vals = img[img > 8] if (img > 8).sum() > 100 else img.ravel()
        hist = np.histogram(vals, bins=64, range=(0, 256))[0].astype(np.float32)
        hist /= hist.max() + 1e-6
        bw = pw / 64.0
        for i, v in enumerate(hist):
            x1 = int(x0 + i * bw)
            cv2.rectangle(canvas, (x1, 26 + int(ph * (1 - v))), (int(x1 + bw), 26 + ph), color, -1)
        grad = np.linspace(0, 255, pw).astype(np.uint8)
        canvas[30 + ph:40 + ph, x0:x0 + pw] = grad[None, :, None]
        cv2.putText(canvas, title, (x0, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1, cv2.LINE_AA)
    return canvas


def edges_image(proc: np.ndarray) -> np.ndarray:
    """Peta tepi (Canny) di atas citra yang sudah diproses."""
    g = cv2.GaussianBlur(proc, (5, 5), 0)
    e = cv2.Canny(g, 40, 110)
    out = (_bgr(proc) * 0.45).astype(np.uint8)
    out[e > 0] = (80, 230, 255)
    return out


def segmentation_image(proc: np.ndarray, mask: np.ndarray, detail: dict, size: int = 512) -> np.ndarray:
    """Kontur massa (hijau), bungkus cembung (kuning putus-putus), dan titik lekukan/duri (merah)."""
    base = cv2.resize(proc, (size, size), interpolation=cv2.INTER_CUBIC)
    out = _bgr(base)
    sc = size / float(mask.shape[0])
    m = cv2.resize(mask.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST).astype(bool)
    tint = out.copy()
    tint[m] = (0.55 * tint[m] + 0.45 * np.array([60, 200, 60])).astype(np.uint8)
    out = tint
    if detail.get("hull") is not None:
        hull = (detail["hull"].astype(np.float32) * sc).astype(np.int32)
        pts = hull[:, 0, :]
        for i in range(len(pts)):  # garis putus-putus
            p, q = pts[i], pts[(i + 1) % len(pts)]
            n = max(1, int(np.hypot(*(q - p)) // 8))
            for j in range(0, n, 2):
                a = p + (q - p) * j / n
                b = p + (q - p) * min(n, j + 1) / n
                cv2.line(out, tuple(int(v) for v in a), tuple(int(v) for v in b), (0, 215, 255), 2, cv2.LINE_AA)
    if detail.get("contour") is not None:
        cv2.drawContours(out, [(detail["contour"].astype(np.float32) * sc).astype(np.int32)], -1, (60, 220, 60), 2,
                         cv2.LINE_AA)
    for (x, y) in detail.get("defects", []):
        cv2.circle(out, (int(x * sc), int(y * sc)), 6, (40, 40, 230), -1, cv2.LINE_AA)
    return out


def mask_image(mask: np.ndarray, size: int = 512) -> np.ndarray:
    return cv2.resize(mask.astype(np.uint8) * 255, (size, size), interpolation=cv2.INTER_NEAREST)
