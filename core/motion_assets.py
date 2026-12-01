"""Ekspor aset untuk membuat motion (Remotion) dari pemeriksaan di aplikasi atau dari contoh sintetis.

    python -m core.motion_assets                 # pemeriksaan terakhir + contoh sintetis jinak & ganas
    python -m core.motion_assets --exam 12 15    # pemeriksaan tertentu (ID terlihat di hasil analisis)
    python -m core.motion_assets --demo          # hanya contoh sintetis

Hasil: folder aset_motion/<nama-kasus>/ berisi gambar tiap tahap + data.json, dan aset_motion/_umum/
(warna, contoh bentuk bulat vs berduri, contoh median filter). Salin isinya ke folder public/ proyek Remotion.
Semua langkah memakai fungsi yang sama dengan aplikasi, jadi angka di motion = angka di aplikasi.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from . import pipeline as pl
from . import storage
from .config import BASE_DIR, CLASSES
from .playground import _demo

OUT = BASE_DIR / "aset_motion"
S = 512                      # ukuran kerja aplikasi
HI = 1024                    # gambar diekspor 2x lebih besar agar tajam di video 1080p
GREEN, YELLOW, RED = (60, 220, 60), (0, 215, 255), (40, 40, 230)  # BGR, sama dengan aplikasi

THEME = {
    "bgDark": "#0B1220", "bgLight": "#F4F6F9", "brand": "#0E7490", "brandLight": "#ECFEFF",
    "malignant": "#B91C1C", "benign": "#047857", "review": "#B45309",
    "contour": "#3CDC3C", "hull": "#FFD700", "spicule": "#E62828",
    "textDark": "#0F172A", "textLight": "#E2E8F0", "muted": "#64748B", "motion": "#7C3AED",
    "font": "Inter, 'Segoe UI', sans-serif", "mono": "'JetBrains Mono', Consolas, monospace",
    "video": {"width": 1920, "height": 1080, "fps": 30},
}


def _up(img, size=HI, nearest=False):
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_CUBIC)


def _save(folder: Path, name: str, img) -> str:
    cv2.imwrite(str(folder / name), img)
    return name


def _rgba_lines(draw, size=HI) -> np.ndarray:
    """Kanvas transparan (BGRA) untuk lapisan yang dianimasikan terpisah di Remotion."""
    canvas = np.zeros((size, size, 4), np.uint8)
    draw(canvas)
    return canvas


def _hist(img, bins=64):
    vals = img[img > 8] if (img > 8).sum() > 100 else img.ravel()
    h = np.histogram(vals, bins=bins, range=(0, 256))[0].astype(float)
    return [round(v / (h.max() or 1), 4) for v in h]


def _std(img):
    v = img[img > 8]
    return round(float(v.std()), 2) if v.size else 0.0


def _pixel_grid(img, mask) -> dict:
    """Grid angka 10x6 yang melintasi tepi massa (kiri jaringan, kanan massa) + grid 7x7 di tepi."""
    s = img.shape[0]
    m = cv2.resize(mask.astype(np.uint8), (s, s), interpolation=cv2.INTER_NEAREST)
    row = np.where(m[s // 2] > 0)[0]
    edge = int(row[0]) if len(row) else s // 4
    w = max(40, s // 5)
    x0, x1 = max(0, edge - w), min(s, edge + w)
    y0, y1 = s // 2 - w * 3 // 10, s // 2 + w * 3 // 10
    band = cv2.resize(img[y0:y1, x0:x1], (10, 6), interpolation=cv2.INTER_AREA).astype(int).tolist()
    cy, cx = s // 2, edge
    g7 = img[max(0, cy - 3):cy + 4, max(0, cx - 3):cx + 4].astype(int).tolist()
    return {"band10x6": band, "band_region_xywh_512": [x0, y0, x1 - x0, y1 - y0],
            "grid7x7_at_edge": g7, "grid7x7_center_xy_512": [cx, cy]}


def _seg_stages(g256, threshold, kernel=5):
    """Tahapan segmentasi seperti di aplikasi: blur -> ambang -> opening -> closing -> pilih objek -> isi lubang."""
    s = pl.SEG_SIZE
    sm = cv2.GaussianBlur(g256, (0, 0), 2.0)
    bw = ((sm >= threshold) & (g256 > 8)).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    opened = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, k)
    comp = pl._pick_component(closed, s)
    comp = np.zeros((s, s), bool) if comp is None else comp
    filled = pl._fill_holes(comp) if comp.any() else comp
    return {"seg_0_blur": sm, "seg_1_threshold": bw * 255, "seg_2_opening": opened * 255,
            "seg_3_closing": closed * 255, "seg_4_component": comp.astype(np.uint8) * 255,
            "seg_5_filled": filled.astype(np.uint8) * 255}


def _clahe_tiles(img, tiles=8):
    out = cv2.cvtColor(_up(img), cv2.COLOR_GRAY2BGR)
    step = HI / tiles
    for i in range(1, tiles):
        p = int(round(i * step))
        cv2.line(out, (p, 0), (p, HI), (238, 211, 34), 4)
        cv2.line(out, (0, p), (HI, p), (238, 211, 34), 4)
    return out


def _salt_pepper(img, amount=0.04, seed=5):
    rng = np.random.default_rng(seed)
    out = img.copy()
    r = rng.random(img.shape)
    out[r < amount / 2] = 0
    out[(r >= amount / 2) & (r < amount)] = 255
    return out


def _poly(c, scale):
    """Kontur sebagai daftar titik [x, y] dalam skala 0-1 (mudah digambar ulang sebagai SVG di Remotion)."""
    if c is None:
        return []
    pts = c[:, 0, :].astype(float) / scale
    step = max(1, len(pts) // 240)  # cukup halus, file kecil
    return [[round(x, 4), round(y, 4)] for x, y in pts[::step]]


def export_case(name: str, crop: np.ndarray, meta: dict, model=None, reference=None,
                exam_dir: Path | None = None) -> Path:
    """crop = potongan massa 512x512 SEBELUM median filter (titik awal tahap 2)."""
    folder = OUT / name
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    crop = cv2.resize(crop, (S, S), interpolation=cv2.INTER_AREA) if crop.shape[0] != S else crop
    files = {}

    # ---- 1 akuisisi
    if exam_dir and (exam_dir / "original.png").exists():
        files["original_with_box"] = _save(folder, "1_original_kotak.png", cv2.imread(str(exam_dir / "original.png")))

    # ---- 2 preprocessing
    noisy = _salt_pepper(crop)
    den = cv2.medianBlur(crop, 3)
    files["crop"] = _save(folder, "2_crop.png", _up(crop))
    files["crop_noisy"] = _save(folder, "2_crop_dengan_noise.png", _up(noisy))
    files["median_on_noisy"] = _save(folder, "2_median_dari_noise.png", _up(cv2.medianBlur(noisy, 3)))
    files["mean_on_noisy"] = _save(folder, "2_rata2_dari_noise.png", _up(cv2.blur(noisy, (3, 3))))
    files["denoise"] = _save(folder, "2_median.png", _up(den))

    # ---- 3 processing
    enh = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(den)
    files["clahe"] = _save(folder, "3_clahe.png", _up(enh))
    files["clahe_tiles"] = _save(folder, "3_petak_8x8.png", _clahe_tiles(den))
    files["edges"] = _save(folder, "3_tepi_canny.png", _up(pl.edges_image(enh)))
    e = cv2.Canny(cv2.GaussianBlur(enh, (5, 5), 0), 40, 110)
    files["edges_only"] = _save(folder, "3_tepi_saja_transparan.png",
                                np.dstack([np.full((S, S, 3), (80, 230, 255), np.uint8), (e > 0).astype(np.uint8) * 255]))

    # ---- 4a segmentasi
    g = cv2.resize(enh, (pl.SEG_SIZE, pl.SEG_SIZE), interpolation=cv2.INTER_AREA)
    mask, seg = pl.segment_mass(g)
    t = seg.get("threshold") or pl.otsu_threshold(g)
    stages = _seg_stages(g, t)
    for k_, img in stages.items():
        files[k_] = _save(folder, f"4a_{k_[4:]}.png", _up(img, nearest=k_ != "seg_0_blur"))
    vals, detail = pl.radiomic_values(g, mask)
    files["seg_overlay"] = _save(folder, "4a_hasil_segmentasi.png", pl.segmentation_image(enh, mask, detail, size=HI))
    files["mask"] = _save(folder, "4a_mask.png", _up(mask.astype(np.uint8) * 255, nearest=True))
    sc = HI / pl.SEG_SIZE

    def contour_layer(cv):
        if detail.get("contour") is not None:
            cv2.drawContours(cv, [(detail["contour"] * sc).astype(np.int32)], -1, (*GREEN, 255), 6, cv2.LINE_AA)
    files["contour_only"] = _save(folder, "4a_kontur_transparan.png", _rgba_lines(contour_layer))

    # ---- 4b ekstraksi fitur
    def hull_layer(cv):
        if detail.get("hull") is not None:
            cv2.polylines(cv, [(detail["hull"] * sc).astype(np.int32)], True, (*YELLOW, 255), 5, cv2.LINE_AA)
    def defect_layer(cv):
        for (x, y) in detail.get("defects", []):
            cv2.circle(cv, (int(x * sc), int(y * sc)), 12, (*RED, 255), -1, cv2.LINE_AA)
    files["hull_only"] = _save(folder, "4b_bungkus_transparan.png", _rgba_lines(hull_layer))
    files["defects_only"] = _save(folder, "4b_duri_transparan.png", _rgba_lines(defect_layer))
    explain = pl.explain_case(vals, reference)

    # ---- 4c / 5 klasifikasi & hasil
    p_mal, thr = meta.get("p_malignant"), meta.get("threshold")
    if p_mal is None and model is not None:
        from .metrics import restrict
        from .preprocessing import preprocess
        proc, _ = preprocess(crop, size=S, mode="roi")
        classes = model.meta.get("classes", list(CLASSES))
        proba = restrict(model.predict_proba(proc), [CLASSES.index(c) for c in classes])
        p_mal, thr = float(proba[CLASSES.index("malignant")]), float(model.meta.get("threshold", 0.5))
    if exam_dir and (exam_dir / "overlay.png").exists():
        files["attention"] = _save(folder, "5_peta_perhatian.png", _up(cv2.imread(str(exam_dir / "overlay.png"))))
    risk = None
    if p_mal is not None and thr is not None:
        risk = "tinggi" if p_mal >= thr else "tinjau" if p_mal >= 0.6 * thr else "rendah"

    data = {
        "kasus": name, "sumber": meta.get("source"), "label_sebenarnya": meta.get("label"),
        "catatan": "Koordinat '_512' = di potongan 512x512; kontur & titik dalam skala 0-1 dari sisi gambar.",
        "file": files,
        "akuisisi": {"ukuran_asli": meta.get("size"), "kotak_xywh": meta.get("box"),
                     **_pixel_grid(crop, mask)},
        "preprocessing": {"konteks": "2x sisi terpanjang kotak", "ukuran": S, "median": "3x3",
                          "contoh_median": {"jendela": [[12, 15, 14], [13, 250, 16], [15, 14, 13]],
                                            "urut": [12, 13, 13, 14, 14, 15, 15, 16, 250], "hasil": 14}},
        "processing": {"clahe": {"clip": 2.0, "petak": 8}, "canny": [40, 110],
                       "histogram_sebelum": _hist(den), "histogram_sesudah": _hist(enh),
                       "sebaran_sebelum": _std(den), "sebaran_sesudah": _std(enh)},
        "segmentasi": {**seg, "otsu": round(pl.otsu_threshold(g), 1), "ambang_dipakai": round(float(t), 1),
                       "histogram_area_tengah": _hist(stages["seg_0_blur"][38:218, 38:218]),
                       "kontur": _poly(detail.get("contour"), pl.SEG_SIZE),
                       "bungkus": _poly(detail.get("hull"), pl.SEG_SIZE),
                       "titik_duri": [[round(x / pl.SEG_SIZE, 4), round(y / pl.SEG_SIZE, 4)] for x, y in detail.get("defects", [])]},
        "fitur": {"nilai": {k: round(v, 4) for k, v in vals.items()},
                  "label": {k: pl.RADIO_INFO[k]["label"] for k in pl.RADIO_KEYS},
                  "perbandingan": [{k: r.get(k) for k in ("key", "label", "value_text", "benign_text", "malignant_text", "lean", "auc", "ambiguous") if k in r}
                                   for r in explain["rows"]],
                  "mengarah_ganas": explain["toward_malignant"], "mengarah_jinak": explain["toward_benign"]},
        "hasil": {"peluang_ganas": None if p_mal is None else round(float(p_mal), 4),
                  "ambang": None if thr is None else round(float(thr), 4), "kategori": risk},
    }
    (folder / "data.json").write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return folder


def export_common(model_meta: dict | None) -> Path:
    """Aset bersama: warna, contoh bentuk bulat vs berduri (4b), titik operasi ambang (4c)."""
    folder = OUT / "_umum"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "theme.json").write_text(json.dumps(THEME, indent=2), encoding="utf-8")
    theme_ts = "export const theme = " + json.dumps(THEME, indent=2) + " as const;\n"
    (folder / "theme.ts").write_text(theme_ts, encoding="utf-8")

    shapes = {}
    for kind in ("bulat", "berduri"):
        m = np.zeros((pl.SEG_SIZE, pl.SEG_SIZE), np.uint8)
        c = pl.SEG_SIZE // 2
        if kind == "bulat":
            cv2.circle(m, (c, c), 70, 255, -1)
        else:
            pts = [(c + (95 if i % 2 == 0 else 45) * np.cos(a), c + (95 if i % 2 == 0 else 45) * np.sin(a))
                   for i, a in enumerate(np.linspace(0, 2 * np.pi, 24, endpoint=False))]
            cv2.fillPoly(m, [np.array(pts, np.int32)], 255)
        img = np.where(m > 0, 200, 90).astype(np.uint8)
        vals, det = pl.radiomic_values(img, m > 0)
        shapes[kind] = {"kebulatan": round(vals["circularity"], 3), "solidity": round(vals["solidity"], 3),
                        "kekasaran": round(vals["roughness"], 3), "duri": int(vals["spicules"]),
                        "kontur": _poly(det["contour"], pl.SEG_SIZE), "bungkus": _poly(det["hull"], pl.SEG_SIZE)}
        cv2.imwrite(str(folder / f"4b_contoh_{kind}.png"), pl.segmentation_image(img, m > 0, det, size=HI))
    ops = (model_meta or {}).get("operating_points") or []
    common = {"bentuk_4b": shapes,
              "ambang_4c": {"ambang_aplikasi": (model_meta or {}).get("threshold"), "titik_operasi": ops,
                            "catatan": None if ops else "Latih ulang ML klasik (v1.3+) agar titik operasi tersedia."},
              "model": {"nama": (model_meta or {}).get("model_name"), "jumlah_fitur": (model_meta or {}).get("n_features"),
                        "jumlah_latih": (model_meta or {}).get("n_train"),
                        "auc_uji": ((model_meta or {}).get("metrics") or {}).get("auc_malignant")}}
    (folder / "data_umum.json").write_text(json.dumps(common, indent=2, ensure_ascii=False), encoding="utf-8")
    return folder


README = """ASET MOTION MammoAssist
=======================
Salin isi folder ini ke folder public/ proyek Remotion, lalu pakai dengan staticFile('kasus/3_clahe.png').
Angka untuk histogram, grid piksel, kontur, ciri, dan peluang ada di data.json (dibaca dengan import JSON).

Peta aset ke slot motion:
  1-akuisisi        1_original_kotak.png, 2_crop.png, data.json > akuisisi (band10x6, grid7x7_at_edge)
  2-preprocessing   2_crop.png, 2_crop_dengan_noise.png, 2_median_dari_noise.png, 2_rata2_dari_noise.png,
                    data.json > preprocessing.contoh_median
  3-processing      2_median.png -> 3_clahe.png, 3_petak_8x8.png, 3_tepi_canny.png, 3_tepi_saja_transparan.png,
                    data.json > processing (histogram_sebelum/sesudah, sebaran)
  4a-segmentasi     4a_0_blur -> 4a_1_threshold -> 4a_2_opening -> 4a_3_closing -> 4a_4_component -> 4a_5_filled,
                    4a_kontur_transparan.png, 4a_hasil_segmentasi.png,
                    data.json > segmentasi (histogram_area_tengah, otsu, ambang_dipakai, kontur)
  4b-ekstraksi      _umum/4b_contoh_bulat.png & 4b_contoh_berduri.png (+ data_umum.json > bentuk_4b),
                    4b_bungkus_transparan.png, 4b_duri_transparan.png, data.json > fitur
  4c-klasifikasi    data.json > hasil, _umum/data_umum.json > ambang_4c (titik_operasi = sensitivitas/spesifisitas)
  5-visualisasi     data.json > hasil & fitur.perbandingan, 5_peta_perhatian.png (hanya dari pemeriksaan)

Lapisan *_transparan.png (PNG dengan alpha) bisa ditumpuk di atas gambar dan dianimasikan terpisah
(muncul perlahan, digambar, dsb). Warna resmi ada di _umum/theme.ts.
Folder contoh_sintetis_* = gambar buatan program, BUKAN pasien asli; beri keterangan itu bila dipakai.
Jangan memasukkan kode pasien atau tanggal pemeriksaan ke dalam video.
"""


def main(argv=None):
    ap = argparse.ArgumentParser(description="Ekspor aset motion MammoAssist")
    ap.add_argument("--exam", type=int, nargs="*", help="ID pemeriksaan (lihat 'ID #' di hasil analisis)")
    ap.add_argument("--demo", action="store_true", help="hanya contoh sintetis jinak & ganas")
    a = ap.parse_args(argv)
    OUT.mkdir(exist_ok=True)
    model = None
    try:
        from .classic_model import ClassicModel
        model = ClassicModel.load()
    except Exception:
        model = None
    ref = model.meta.get("feature_reference") if model else None
    made = []

    exams = []
    if a.exam:
        exams = [storage.get_exam(i) for i in a.exam]
    elif not a.demo:
        ex = storage.latest_example()
        exams = [ex] if ex else []
    for ex in exams:
        if not ex:
            continue
        d = storage.exam_dir(ex["id"])
        crop = cv2.imread(str(d / "step_crop.png"), cv2.IMREAD_GRAYSCALE)
        if crop is None:
            print(f"  [!] Pemeriksaan #{ex['id']} tidak punya gambar tahap (dianalisis dengan versi lama). Analisis ulang.")
            continue
        det = ex.get("details") or {}
        inp = (det.get("pipeline") or {}).get("input") or {}
        meta = {"source": f"Pemeriksaan #{ex['id']} ({ex.get('filename')})", "label": None,
                "p_malignant": ex.get("p_malignant"), "threshold": ex.get("threshold"),
                "size": inp.get("size"), "box": inp.get("box")}
        made.append(export_case(f"pemeriksaan_{ex['id']}", crop, meta, reference=ref, exam_dir=d))

    for kind, label in (("benign", "jinak"), ("malignant", "ganas")):
        meta = {"source": "Contoh sintetis buatan program (bukan pasien asli)", "label": label}
        made.append(export_case(f"contoh_sintetis_{label}", _demo(kind), meta, model=model, reference=ref))

    made.append(export_common(model.meta if model else None))
    (OUT / "BACA_SAYA.txt").write_text(README, encoding="utf-8")
    print("\n  Aset motion dibuat di:")
    for f in made:
        print(f"   - {f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
