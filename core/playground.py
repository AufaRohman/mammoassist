"""Halaman interaktif 'Cara Kerja': rantai pengolahan citra dengan parameter yang bisa digeser pengguna.

Sumber gambar: pemeriksaan terakhir, contoh sintetis (jinak/ganas), atau gambar unggahan.
Semua langkah memakai fungsi yang sama dengan analisis sungguhan; parameter bawaan = parameter aplikasi.
"""
from __future__ import annotations

import base64
import uuid

import cv2
import numpy as np

from . import pipeline as pl
from . import storage
from .config import CACHE_DIR

SIZE = 512
UPLOAD_DIR = CACHE_DIR / "playground"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
_DEMO: dict[str, np.ndarray] = {}


# --------------------------------------------------------------------------- sumber gambar
def _tissue(rng, s=SIZE):
    """Latar jaringan payudara sintetis: tekstur berserat + gradasi."""
    base = rng.normal(0, 1, (s, s)).astype(np.float32)
    t = cv2.GaussianBlur(base, (0, 0), 9) * 2.2 + cv2.GaussianBlur(base, (0, 0), 2.5) * 0.7
    fib = cv2.GaussianBlur(rng.normal(0, 1, (s, s)).astype(np.float32), (0, 0), sigmaX=18, sigmaY=3)
    img = 88 + 9 * t / (t.std() + 1e-6) + 6 * fib / (fib.std() + 1e-6)
    yy, xx = np.mgrid[:s, :s]
    img += 12 * np.sin(xx / s * 3.1)
    return img


def _demo(kind: str) -> np.ndarray:
    """Contoh sintetis (bukan pasien asli): massa jinak bulat-halus atau massa ganas berduri."""
    if kind in _DEMO:
        return _DEMO[kind]
    rng = np.random.default_rng(11 if kind == "benign" else 23)
    s = SIZE
    img = _tissue(rng)
    mask = np.zeros((s, s), np.float32)
    c = s // 2
    if kind == "benign":
        cv2.ellipse(mask, (c, c), (int(s * 0.17), int(s * 0.13)), 20, 0, 360, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (0, 0), 3)
    else:
        pts = []
        for a in np.linspace(0, 2 * np.pi, 15, endpoint=False):
            r = s * (0.14 + 0.05 * rng.random())
            pts.append((c + r * np.cos(a), c + r * np.sin(a)))
        cv2.fillPoly(mask, [np.array(pts, np.int32)], 1.0)
        for a in rng.uniform(0, 2 * np.pi, 16):  # duri (spikula) yang memancar ke jaringan sekitar
            r0, r1 = s * 0.12, s * (0.24 + 0.12 * rng.random())
            p0 = (int(c + r0 * np.cos(a)), int(c + r0 * np.sin(a)))
            p1 = (int(c + r1 * np.cos(a)), int(c + r1 * np.sin(a)))
            cv2.line(mask, p0, p1, 0.8, int(rng.integers(3, 6)), cv2.LINE_AA)
        mask = cv2.GaussianBlur(mask, (0, 0), 1.6)
    inner = cv2.GaussianBlur(rng.normal(0, 1, (s, s)).astype(np.float32), (0, 0), 4)
    img = img + mask * (105 + 8 * inner)
    img += rng.normal(0, 3, (s, s))  # noise detektor
    out = np.clip(img, 0, 255).astype(np.uint8)
    _DEMO[kind] = out
    return out


def save_upload(data: bytes, filename: str) -> str:
    from .preprocessing import _square, load_image
    raw, _ = load_image(data, filename)
    sq = _square(raw, SIZE, "roi")
    token = uuid.uuid4().hex[:16]
    old = sorted(UPLOAD_DIR.glob("*.png"), key=lambda p: p.stat().st_mtime)
    for p in old[:-9]:  # simpan maksimal 10 unggahan terakhir
        p.unlink(missing_ok=True)
    cv2.imwrite(str(UPLOAD_DIR / f"{token}.png"), sq)
    return token


def load_source(src: str) -> tuple[np.ndarray, dict]:
    """Potongan massa 512x512 SEBELUM median filter & CLAHE (titik awal playground)."""
    if src in ("demo-benign", "demo-malignant"):
        kind = src.split("-")[1]
        return _demo(kind), {"label": f"Contoh sintetis {'jinak' if kind == 'benign' else 'ganas'}", "synthetic": True}
    if src.startswith("up-"):
        token = src[3:]
        if not token.isalnum():
            raise ValueError("Sumber tidak valid.")
        img = cv2.imread(str(UPLOAD_DIR / f"{token}.png"), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError("Gambar unggahan sudah tidak ada. Unggah ulang.")
        return img, {"label": "Gambar unggahan"}
    ex = storage.latest_example()
    if ex:
        img = cv2.imread(str(storage.exam_dir(ex["id"]) / "step_crop.png"), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
            return img, {"label": f"Pemeriksaan terakhir #{ex['id']} ({ex['patient_code']})", "exam_id": ex["id"]}
    return _demo("malignant"), {"label": "Contoh sintetis ganas (belum ada pemeriksaan)", "synthetic": True}


# --------------------------------------------------------------------------- utilitas
def _b64(img: np.ndarray, size: int = 384) -> str:
    if img.shape[0] != size:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def _hist(img: np.ndarray, bins: int = 64) -> list[float]:
    vals = img[img > 8] if (img > 8).sum() > 100 else img.ravel()
    h = np.histogram(vals, bins=bins, range=(0, 256))[0].astype(float)
    return [round(v / (h.max() or 1), 4) for v in h]


def _std(img):
    v = img[img > 8]
    return round(float(v.std()), 1) if v.size else 0.0


def _num(x, lo, hi, default):
    try:
        return float(min(hi, max(lo, float(x))))
    except (TypeError, ValueError):
        return default


# --------------------------------------------------------------------------- rantai proses
def run(src: str, params: dict, want: list[str], reference: dict | None = None) -> dict:
    crop, info = load_source(src)
    out = {"source": info}
    rng = np.random.default_rng(5)

    noise = _num(params.get("noise"), 0, 0.15, 0.0)
    noisy = crop.copy()
    if noise > 0:  # noise bintik (salt & pepper) untuk memperlihatkan fungsi filter
        r = rng.random(crop.shape)
        noisy[r < noise / 2] = 0
        noisy[(r >= noise / 2) & (r < noise)] = 255
    k = int(_num(params.get("k"), 1, 9, 3)) | 1
    ftype = params.get("filter", "median")
    if k <= 1:
        den = noisy.copy()
    elif ftype == "mean":
        den = cv2.blur(noisy, (k, k))
    else:
        den = cv2.medianBlur(noisy, k)

    clip = _num(params.get("clip"), 0, 8, 2.0)
    tiles = int(_num(params.get("tiles"), 1, 32, 8))
    enh = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(den) if clip > 0 else den.copy()

    if "base" in want:
        out["base"] = _b64(crop)
    if "denoise" in want:
        out["noisy"], out["denoise"] = _b64(noisy), _b64(den)
    if "clahe" in want:
        out["before"], out["after"] = _b64(den), _b64(enh)
        out["hist_before"], out["hist_after"] = _hist(den), _hist(enh)
        out["std_before"], out["std_after"] = _std(den), _std(enh)
    if "edges" in want:
        lo = _num(params.get("lo"), 0, 255, 40)
        hi = _num(params.get("hi"), 1, 400, 110)
        e = cv2.Canny(cv2.GaussianBlur(enh, (5, 5), 0), lo, max(lo + 1, hi))
        ov = (cv2.cvtColor(enh, cv2.COLOR_GRAY2BGR) * 0.45).astype(np.uint8)
        ov[e > 0] = (80, 230, 255)
        out["edges"] = _b64(ov)
        out["edge_pixels"] = round(float((e > 0).mean() * 100), 2)
    if "segment" in want or "features" in want:
        g = cv2.resize(enh, (pl.SEG_SIZE, pl.SEG_SIZE), interpolation=cv2.INTER_AREA)
        otsu = pl.otsu_threshold(g)
        auto = params.get("auto", True) in (True, "true", "1", 1)
        if auto:
            mask, seg = pl.segment_mass(g)
            t = seg.get("threshold") or otsu
            raw = None
        else:
            t = _num(params.get("t"), 0, 255, otsu)
            mask, seg = pl.segment_manual(g, t, int(_num(params.get("morph"), 1, 15, 5)) | 1)
            raw = seg.pop("raw", None)
        vals, detail = pl.radiomic_values(g, mask)
        out["seg_overlay"] = _b64(pl.segmentation_image(enh, mask, detail))
        out["mask"] = _b64(pl.mask_image(mask))
        if raw is not None:
            out["raw_bw"] = _b64(pl.mask_image(raw))
        sm = cv2.GaussianBlur(g, (0, 0), 2.0)
        a, b = int(pl.SEG_SIZE * 0.15), int(pl.SEG_SIZE * 0.85)
        out["seg_hist"] = _hist(sm[a:b, a:b])
        out["otsu"], out["threshold"] = round(otsu, 1), round(float(t), 1)
        out["seg"] = {k_: v for k_, v in seg.items() if k_ != "raw"}
        out["enhanced"] = _b64(enh)
        exp = pl.explain_case(vals, reference)
        out["features"] = exp
    if "proc" in want:
        out["proc_img"] = enh
    return out
