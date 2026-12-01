"""Ambil contoh kasus uji dari data UJI RESMI CBIS-DDSM untuk dicoba di menu Analisis.

Data uji resmi tidak pernah dipakai melatih model, jadi aman dipakai untuk mencoba aplikasi.
Hasil di folder contoh_uji/:
  kasus_01.jpg ...            mamografi utuh (label disembunyikan, untuk uji "buta")
  kasus_01_lokasi.png ...     gambar kecil dengan kotak merah = lokasi massa (panduan menarik kotak)
  kunci_jawaban.csv           label biopsi, BI-RADS, bentuk & tepi massa, koordinat kotak

    python -m core.sample_cases [folder_cbis] [--n 10]
"""
from __future__ import annotations

import argparse
import csv
import random
import shutil
from pathlib import Path

import cv2

from .cbis_ddsm import (PATHOLOGY, _candidates, _dicom_index, _full_image, _mask_box, _read_csv,
                        default_locations, find_source)
from .config import BASE_DIR

OUT_DIR = BASE_DIR / "contoh_uji"


def make_samples(src: Path, n_per_class: int = 5, seed: int = 7, log=print) -> dict:
    rows = _read_csv(src / "csv" / "mass_case_description_test_set.csv")
    by_cls: dict[str, list[dict]] = {"benign": [], "malignant": []}
    for r in rows:
        cls = PATHOLOGY.get(r.get("pathology", "").upper())
        if cls:
            by_cls[cls].append(r)
    rng = random.Random(seed)
    crop_idx, full_idx = _dicom_index(src, "crop"), _dicom_index(src, "full")

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True)

    picked = []
    for cls, items in by_cls.items():
        rng.shuffle(items)
        seen_img, got = set(), 0
        for r in items:
            if got >= n_per_class:
                break
            key = r.get("image file path", "")
            if key in seen_img:  # satu mamografi cukup satu kali
                continue
            full = _full_image(src, r, full_idx)
            if full is None:
                continue
            box = _mask_box(_candidates(src, r, crop_idx), full.shape)
            if box is None:
                continue
            seen_img.add(key)
            picked.append((cls, r, full, box))
            got += 1
    rng.shuffle(picked)  # campur jinak & ganas supaya urutan tidak membocorkan label

    out_rows = []
    for k, (cls, r, full, box) in enumerate(picked, 1):
        name = f"kasus_{k:02d}"
        cv2.imwrite(str(OUT_DIR / f"{name}.jpg"), full, [cv2.IMWRITE_JPEG_QUALITY, 95])
        x, y, w, h = (int(round(v)) for v in box)
        scale = 800 / max(full.shape)
        prev = cv2.cvtColor(cv2.resize(full, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA),
                            cv2.COLOR_GRAY2BGR)
        pad = 0.15 * max(w, h)  # kotak panduan sedikit lebih longgar dari massa
        p0 = (int((x - pad) * scale), int((y - pad) * scale))
        p1 = (int((x + w + pad) * scale), int((y + h + pad) * scale))
        cv2.rectangle(prev, p0, p1, (0, 0, 255), 3)
        cv2.imwrite(str(OUT_DIR / f"{name}_lokasi.png"), prev)
        out_rows.append({
            "file": f"{name}.jpg",
            "label_biopsi": "GANAS (malignant)" if cls == "malignant" else "JINAK (benign)",
            "patologi_asli": r.get("pathology", ""),
            "birads_radiolog": r.get("assessment", ""),
            "bentuk_massa": r.get("mass shape", ""),
            "tepi_massa": r.get("mass margins", ""),
            "pasien": r.get("patient_id", ""),
            "payudara": r.get("left or right breast", ""),
            "tampilan": r.get("image view", ""),
            "kotak_x": x, "kotak_y": y, "kotak_lebar": w, "kotak_tinggi": h,
            "ukuran_gambar": f"{full.shape[1]}x{full.shape[0]}",
        })
        log(f"  {name}.jpg siap")

    with open(OUT_DIR / "kunci_jawaban.csv", "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()) if out_rows else ["file"], delimiter=";")
        wr.writeheader()
        wr.writerows(out_rows)
    (OUT_DIR / "BACA_SAYA.txt").write_text(
        "CONTOH KASUS UJI MammoAssist (dari data uji resmi CBIS-DDSM, tidak dipakai melatih model)\n\n"
        "Cara mencoba:\n"
        "1. Buka menu Analisis, unggah kasus_XX.jpg.\n"
        "2. Lihat kasus_XX_lokasi.png untuk tahu letak massa (kotak merah), lalu tarik kotak\n"
        "   di sekitar massa yang sama pada gambar di aplikasi.\n"
        "3. Klik Analisis, catat peluang ganas dan rekomendasinya.\n"
        "4. Setelah semua kasus dicoba, cocokkan dengan kunci_jawaban.csv (buka dengan Excel).\n\n"
        "Jangan buka kunci jawaban dulu supaya pengujiannya 'buta', seperti pada pasien sungguhan.\n"
        "Ingat: model tidak selalu benar. Dengan AUC sekitar 0,7, beberapa kasus akan meleset.\n",
        encoding="utf-8")
    return {"n": len(out_rows), "out": str(OUT_DIR)}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Ambil contoh kasus uji dari CBIS-DDSM")
    ap.add_argument("source", nargs="?")
    ap.add_argument("--n", type=int, default=5, help="jumlah kasus per kelas (default 5)")
    a = ap.parse_args(argv)
    src = find_source(Path(a.source.strip().strip('"'))) if a.source else None
    if src is None and not a.source:
        for loc in default_locations():
            src = find_source(loc)
            if src:
                break
    if src is None:
        print("\n  [!] Folder CBIS-DDSM tidak ditemukan. Seret folder hasil ekstrak Kaggle ke jendela ini.")
        return 1
    print(f"\n  Sumber: {src}\n  Mengambil {a.n} kasus jinak + {a.n} kasus ganas dari data uji resmi...")
    info = make_samples(src, a.n)
    print(f"\n  Selesai: {info['n']} kasus di folder {info['out']}")
    print("  Baca BACA_SAYA.txt di folder itu untuk cara mencobanya.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
