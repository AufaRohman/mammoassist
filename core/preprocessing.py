"""Membaca dan menyiapkan citra mamografi agar seragam sebelum masuk model.

Langkah: baca file (PNG/JPG/PGM/TIFF/DICOM) -> skala abu-abu 8-bit ->
potong area (massa, atau payudara untuk mamografi utuh) -> median filter (kurangi noise) ->
CLAHE (perjelas kontras) -> jadikan persegi dan seragamkan ukuran.
"""
from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .config import PROCESSED_SIZE


class ImageReadError(ValueError):
    """Dilempar jika file tidak bisa dibaca sebagai citra."""


def is_mask_file(path: str | Path) -> bool:
    """File mask segmentasi (misalnya 'xxx_mask.png') tidak dipakai sebagai citra latih."""
    stem = Path(path).stem.lower()
    return "_mask" in stem or stem.endswith("mask") or "_roi" in stem


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    lo, hi = np.percentile(arr, 0.5), np.percentile(arr, 99.5)
    if hi <= lo:
        hi = lo + 1.0
    arr = np.clip((arr - lo) / (hi - lo), 0, 1)
    return (arr * 255).astype(np.uint8)


def _read_dicom(data: bytes) -> np.ndarray:
    try:
        import pydicom
    except ImportError as exc:  # pragma: no cover
        raise ImageReadError("Membaca DICOM membutuhkan paket 'pydicom'.") from exc
    ds = pydicom.dcmread(io.BytesIO(data))
    arr = ds.pixel_array.astype(np.float32)
    try:
        from pydicom.pixels import apply_voi_lut  # pydicom >= 3
    except ImportError:  # pragma: no cover
        try:
            from pydicom.pixel_data_handlers.util import apply_voi_lut
        except ImportError:
            apply_voi_lut = None
    if apply_voi_lut is not None:
        try:
            arr = apply_voi_lut(ds.pixel_array, ds).astype(np.float32)
        except Exception:
            pass
    if arr.ndim == 3:
        arr = arr[..., 0] if arr.shape[-1] in (3, 4) else arr[0]
    img = _to_uint8(arr)
    if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        img = 255 - img
    return img


def load_image(source: str | Path | bytes, filename: str = "") -> tuple[np.ndarray, dict]:
    """Baca citra menjadi array uint8 abu-abu. Mengembalikan (citra, info)."""
    if isinstance(source, (str, Path)):
        filename = filename or str(source)
        data = Path(source).read_bytes()
    else:
        data = source
    info = {"color_saturation": 0.0, "bit_depth": 8, "format": Path(filename).suffix.lower()}

    if Path(filename).suffix.lower() == ".dcm" or data[128:132] == b"DICM":
        img = _read_dicom(data)
        info["format"] = ".dcm"
        info["bit_depth"] = 16
        return img, info

    try:
        pil = Image.open(io.BytesIO(data))
        pil.load()
    except Exception as exc:
        raise ImageReadError("File tidak dapat dibaca sebagai gambar.") from exc

    if pil.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        info["bit_depth"] = 16
        img = _to_uint8(np.array(pil))
    else:
        if pil.mode in ("RGB", "RGBA", "P", "CMYK", "LA"):
            rgb = np.array(pil.convert("RGB").resize((128, 128)))
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
            info["color_saturation"] = float(hsv[..., 1].mean() / 255.0)
        img = np.array(pil.convert("L"))
    if img.ndim != 2 or min(img.shape) < 32:
        raise ImageReadError("Ukuran gambar terlalu kecil untuk dianalisis.")
    return img, info


def _breast_box(img: np.ndarray) -> tuple[tuple[int, int, int, int], float]:
    """Cari kotak pembatas area payudara (kontur terang terbesar)."""
    h, w = img.shape
    scale = 512 / max(h, w)
    small = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(small, (5, 5), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return (0, 0, w, h), 1.0
    c = max(contours, key=cv2.contourArea)
    frac = cv2.contourArea(c) / float(small.shape[0] * small.shape[1])
    x, y, bw, bh = cv2.boundingRect(c)
    if frac < 0.03:  # tidak ditemukan area yang masuk akal -> pakai seluruh citra
        return (0, 0, w, h), frac
    m = int(0.02 * max(small.shape))
    x0, y0 = max(0, x - m), max(0, y - m)
    x1, y1 = min(small.shape[1], x + bw + m), min(small.shape[0], y + bh + m)
    return (int(x0 / scale), int(y0 / scale), int(x1 / scale), int(y1 / scale)), frac


PREPROC_VERSION = 2  # naikkan bila langkah preprocessing berubah (cache diproses ulang)


def _square(crop: np.ndarray, size: int, mode: str) -> np.ndarray:
    """Jadikan persegi dengan padding hitam, lalu ubah ukuran ke size x size."""
    h, w = crop.shape
    side = max(h, w)
    canvas = np.zeros((side, side), dtype=np.uint8)
    x_off = 0 if mode == "full" else (side - w) // 2
    canvas[(side - h) // 2:(side - h) // 2 + h, x_off:x_off + w] = crop
    interp = cv2.INTER_AREA if side >= size else cv2.INTER_CUBIC
    return cv2.resize(canvas, (size, size), interpolation=interp)


def preprocess(img: np.ndarray, size: int = PROCESSED_SIZE, mode: str = "full",
               steps: dict | None = None) -> tuple[np.ndarray, dict]:
    """Ubah citra mentah menjadi citra persegi siap model + metadata.

    mode 'full': mamografi utuh (potong area payudara, seragamkan arah).
    mode 'roi' : potongan area tumor (langsung diperjelas kontrasnya dan dijadikan persegi).
    Urutan: potong -> median filter 3x3 (kurangi noise) -> CLAHE (perjelas kontras) -> persegi + ubah ukuran.
    steps: bila diberikan dict, diisi citra tiap langkah (untuk ditampilkan di aplikasi).
    """
    flipped = False
    if mode == "roi":
        crop, frac = img, 1.0
    else:
        (x0, y0, x1, y1), frac = _breast_box(img)
        crop = img[y0:y1, x0:x1]
        if crop.size == 0:
            crop = img
        # Seragamkan arah: sisi payudara (lebih terang) diletakkan di kiri
        half = crop.shape[1] // 2
        flipped = bool(crop[:, half:].mean() > crop[:, :half].mean())
        if flipped:
            crop = cv2.flip(crop, 1)

    denoised = cv2.medianBlur(crop, 3)  # median filter: hilangkan bintik noise tanpa mengaburkan tepi
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    out = _square(enhanced, size, mode)
    if steps is not None:
        steps["crop"] = _square(crop, size, mode)
        steps["denoise"] = _square(denoised, size, mode)
        steps["clahe"] = out

    meta = {
        "mode": mode,
        "breast_fraction": round(float(frac), 4),
        "flipped": flipped,
        "original_size": [int(img.shape[1]), int(img.shape[0])],
        "contrast": round(float(img.std()), 2),
    }
    return out, meta


def crop_box(img: np.ndarray, box) -> np.ndarray:
    """Potong citra dengan kotak (x, y, w, h) dalam koordinat piksel asli."""
    x, y, w, h = (int(round(v)) for v in box)
    H, W = img.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    if x1 - x0 < 16 or y1 - y0 < 16:
        raise ImageReadError("Kotak area tumor terlalu kecil. Tandai area yang lebih besar.")
    return img[y0:y1, x0:x1]


def crop_context(img: np.ndarray, box, factor: float = 2.0, max_side: int | None = 1024) -> np.ndarray:
    """Potongan persegi berpusat di kotak (x, y, w, h) dengan sisi = factor x sisi terpanjang kotak.

    Bagian di luar citra diisi hitam, sama seperti saat konverter CBIS-DDSM membuat data latih,
    sehingga model melihat massa beserta jaringan di sekitarnya dengan proporsi yang sama.
    """
    x, y, w, h = (float(v) for v in box)
    if w < 16 or h < 16:
        raise ImageReadError("Kotak area tumor terlalu kecil. Tandai area yang lebih besar.")
    cx, cy = x + w / 2, y + h / 2
    side = int(round(max(w, h) * max(1.0, factor)))
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    H, W = img.shape[:2]
    canvas = np.zeros((side, side), dtype=img.dtype)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(W, x0 + side), min(H, y0 + side)
    if sx1 <= sx0 or sy1 <= sy0:
        raise ImageReadError("Kotak area tumor berada di luar gambar.")
    canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    if max_side and side > max_side:
        canvas = cv2.resize(canvas, (max_side, max_side), interpolation=cv2.INTER_AREA)
    return canvas


def quality_warnings(img: np.ndarray, info: dict, meta: dict) -> list[str]:
    """Peringatan kualitas input, ditampilkan ke pengguna (bukan penolakan)."""
    warnings = []
    roi = meta.get("mode") == "roi"
    if info.get("color_saturation", 0) > 0.12:
        warnings.append("Gambar berwarna. Mamografi biasanya hitam-putih; pastikan file yang diunggah benar.")
    if roi:
        if min(img.shape) < 48:
            warnings.append("Area yang dianalisis sangat kecil (di bawah 48 piksel). Hasil bisa kurang akurat.")
    else:
        if min(img.shape) < 300:
            warnings.append("Resolusi gambar rendah (sisi terpendek di bawah 300 piksel). Hasil bisa kurang akurat.")
        if meta.get("breast_fraction", 1) < 0.08:
            warnings.append("Area payudara tidak terdeteksi dengan jelas. Periksa apakah gambar ini mamografi.")
    if meta.get("contrast", 100) < 15:
        warnings.append("Kontras gambar sangat rendah. Gambar mungkin terlalu gelap atau terlalu terang.")
    return warnings


def dhash(img: np.ndarray, hash_size: int = 8) -> int:
    """Sidik jari gambar (difference hash) untuk mendeteksi gambar kembar."""
    small = cv2.resize(img, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    return int(sum(1 << i for i, v in enumerate(diff.flatten()) if v))


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")
