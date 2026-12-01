"""Menyusun dataset CBIS-DDSM (versi JPEG di Kaggle) menjadi folder data MammoAssist.

Sumber: https://www.kaggle.com/datasets/awsaf49/cbis-ddsm-breast-cancer-image-dataset
Isi yang dibaca: csv/mass_case_description_{train,test}_set.csv (dan calc_* bila diminta),
csv/dicom_info.csv, serta folder jpeg/<SeriesInstanceUID>/*.jpg.

Hasil:
  data/benign/P_00001_LEFT_CC_1_train.png      (potongan persegi area massa + jaringan sekitarnya)
  data/malignant/...
  data/cbis_ddsm_metadata.csv                   (BI-RADS, bentuk, tepi, densitas, dll.)
  data/dataset_info.json                        (sumber + jenis input 'roi')

Data dan model lama dipindahkan (bukan dihapus) ke folder cadangan bertanggal.

Jalankan:  python -m core.cbis_ddsm "C:\\path\\ke\\folder\\cbis-ddsm"   [--with-calc]
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .config import BASE_DIR, DATA_DIR, MODELS_DIR

PATHOLOGY = {"MALIGNANT": "malignant", "BENIGN": "benign", "BENIGN_WITHOUT_CALLBACK": "benign"}
MAX_SIDE = 1024  # potongan sangat besar diperkecil agar hemat ruang
CONTEXT = 2.0    # sisi potongan = 2x sisi terpanjang massa (massa + jaringan sekitar, seperti radiolog melihat)
MIN_CONTEXT_SUCCESS = 0.80


# ------------------------------------------------------------------------- menemukan folder sumber
def find_source(start: Path) -> Path | None:
    """Cari folder yang berisi csv/mass_case_description_train_set.csv dan folder jpeg."""
    start = Path(start)
    if not start.exists():
        return None
    candidates = [start] + [p for p in start.glob("*") if p.is_dir()] + [p for p in start.glob("*/*") if p.is_dir()]
    for c in candidates:
        if (c / "csv" / "mass_case_description_train_set.csv").exists() and (c / "jpeg").is_dir():
            return c
    return None


def default_locations() -> list[Path]:
    home = Path.home()
    names = ["cbis-ddsm", "CBIS-DDSM", "archive", "cbis-ddsm-breast-cancer-image-dataset"]
    roots = [BASE_DIR, BASE_DIR.parent, home / "Downloads", home / "Desktop"]
    return [r / n for r in roots for n in names]


# ------------------------------------------------------------------------- membaca CSV
def _read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [{(k or "").strip(): (v or "").strip() for k, v in row.items()} for row in csv.DictReader(f)]


def _uid_from(path_value: str) -> str | None:
    """'Mass-Training_P_00001_LEFT_CC_1/<StudyUID>/<SeriesUID>/000000.dcm' -> SeriesUID."""
    parts = [p for p in path_value.replace("\\", "/").strip().split("/") if p]
    return parts[2] if len(parts) >= 3 else None


def _dicom_index(src: Path, kind: str = "crop") -> dict:
    """PatientID (mis. 'Mass-Training_P_00001_LEFT_CC_1') -> daftar path JPEG.

    kind: 'crop' (potongan/mask ROI) atau 'full' (mamografi utuh).
    """
    idx: dict[str, list[Path]] = {}
    path = src / "csv" / "dicom_info.csv"
    if not path.exists():
        return idx
    for row in _read_csv(path):
        desc = row.get("SeriesDescription", "").lower()
        if (kind == "crop" and "crop" not in desc and "roi" not in desc) or (kind == "full" and "full" not in desc):
            continue
        img = row.get("image_path", "")
        parts = img.replace("\\", "/").split("/")
        if "jpeg" in parts:
            rel = Path(*parts[parts.index("jpeg"):])
            idx.setdefault(row.get("PatientID", ""), []).append(src / rel)
    return idx


# ------------------------------------------------------------------------- memilih potongan (bukan mask)
def _is_mask(img: np.ndarray) -> bool:
    """Mask ROI hampir seluruhnya hitam/putih; potongan jaringan punya banyak nilai abu-abu."""
    small = cv2.resize(img, (128, 128), interpolation=cv2.INTER_NEAREST) if max(img.shape) > 128 else img
    mid = ((small > 25) & (small < 230)).mean()
    return mid < 0.03


def _pick_crop(candidates: list[Path]) -> Path | None:
    best, best_area = None, None
    for p in candidates:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None or _is_mask(img):
            continue
        area = img.shape[0] * img.shape[1]
        if best is None or area < best_area:  # bila ada lebih dari satu, ambil yang paling kecil (potongan)
            best, best_area = p, area
    return best


def _candidates(src: Path, row: dict, dicom_idx: dict) -> list[Path]:
    out = []
    for key in ("cropped image file path", "ROI mask file path"):
        uid = _uid_from(row.get(key, ""))
        if uid and (src / "jpeg" / uid).is_dir():
            out.extend(sorted((src / "jpeg" / uid).glob("*.jpg")))
    if not out:  # cadangan: lewat dicom_info.csv
        pid = (row.get("cropped image file path", "").replace("\\", "/").split("/") or [""])[0]
        out = [p for p in dicom_idx.get(pid, []) if p.exists()]
    return list(dict.fromkeys(out))


def _pid_of(path_value: str) -> str:
    return (path_value.replace("\\", "/").split("/") or [""])[0]


def _full_image(src: Path, row: dict, full_idx: dict) -> np.ndarray | None:
    """Mamografi utuh tempat lesi berada (file terbesar yang bukan mask)."""
    uid = _uid_from(row.get("image file path", ""))
    paths = sorted((src / "jpeg" / uid).glob("*.jpg")) if uid and (src / "jpeg" / uid).is_dir() else []
    if not paths:
        paths = [p for p in full_idx.get(_pid_of(row.get("image file path", "")), []) if p.exists()]
    best, best_area = None, 0
    for p in paths:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None or _is_mask(img):
            continue
        if img.shape[0] * img.shape[1] > best_area:
            best, best_area = img, img.shape[0] * img.shape[1]
    return best


def _mask_box(candidates: list[Path], full_shape) -> tuple[float, float, float, float] | None:
    """Kotak (x, y, w, h) massa dari file mask ROI, dalam koordinat mamografi utuh."""
    H, W = full_shape
    best = None
    for p in candidates:
        m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if m is None or not _is_mask(m):
            continue
        # mask berukuran sama (atau sebanding) dengan mamografi utuh; potongan kecil tidak bisa dipetakan
        if abs(m.shape[0] / H - m.shape[1] / W) > 0.05 or m.shape[0] < 0.25 * H:
            continue
        ys, xs = np.where(m > 127)
        if len(xs) < 20:
            continue
        sx, sy = W / m.shape[1], H / m.shape[0]
        box = (xs.min() * sx, ys.min() * sy, (xs.max() - xs.min() + 1) * sx, (ys.max() - ys.min() + 1) * sy)
        if best is None or abs(m.shape[0] - H) < best[0]:
            best = (abs(m.shape[0] - H), box)
    return best[1] if best else None


def _context_crop(full: np.ndarray, box, factor: float = CONTEXT) -> np.ndarray:
    """Potongan persegi berpusat di massa, sisi = factor x sisi terpanjang massa (min. 64 px), latar hitam."""
    from .preprocessing import crop_context
    x, y, w, h = box
    side = max(w, h, 32.0)
    cx, cy = x + w / 2, y + h / 2
    return crop_context(full, (cx - side / 2, cy - side / 2, side, side), factor, MAX_SIDE)


def _shrink(img: np.ndarray) -> np.ndarray:
    h, w = img.shape
    if max(h, w) > MAX_SIDE:
        s = MAX_SIDE / max(h, w)
        img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    return img


def _process_row(src: Path, r: dict, crop_idx: dict, full_idx: dict, out_crop: Path, out_ctx: Path) -> dict:
    """Simpan potongan bawaan dan (bila bisa) potongan berkonteks. Aman dijalankan paralel."""
    cands = _candidates(src, r, crop_idx)
    res = {"crop": False, "ctx": False, "box": None}
    crop_path = _pick_crop(cands)
    if crop_path is not None:
        img = cv2.imread(str(crop_path), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            cv2.imwrite(str(out_crop), _shrink(img))
            res["crop"] = True
    try:
        full = _full_image(src, r, full_idx)
        if full is not None:
            box = _mask_box(cands, full.shape)
            if box is not None:
                cv2.imwrite(str(out_ctx), _context_crop(full, box))
                res["ctx"], res["box"] = True, [int(round(v)) for v in box]
    except Exception:
        pass
    return res


# ------------------------------------------------------------------------- pencadangan
def _has_images(folder: Path) -> bool:
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".pgm", ".dcm"}
    return folder.exists() and any(p.suffix.lower() in exts for p in folder.rglob("*") if p.is_file())


def backup_old(log=print) -> list[str]:
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    moved = []
    for folder, name in ((DATA_DIR, "data"), (MODELS_DIR, "models")):
        has_content = _has_images(folder) if name == "data" else any(
            p.is_file() and p.suffix in (".joblib", ".pt", ".json") for p in folder.glob("*"))
        if folder.exists() and has_content:
            dest = BASE_DIR / f"{name}_lama_{stamp}"
            shutil.move(str(folder), str(dest))
            moved.append(dest.name)
            log(f"  {name}\\ lama dipindahkan ke {dest.name}\\")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (MODELS_DIR / "cache").mkdir(parents=True, exist_ok=True)
    return moved


# ------------------------------------------------------------------------- konversi
def convert(src: Path, with_calc: bool = False, log=print) -> dict:
    tables = [("mass", "train"), ("mass", "test")] + ([("calc", "train"), ("calc", "test")] if with_calc else [])
    rows = []
    for kind, split in tables:
        path = src / "csv" / f"{kind}_case_description_{split}_set.csv"
        if not path.exists():
            raise FileNotFoundError(f"File {path.name} tidak ditemukan di {src / 'csv'}")
        for r in _read_csv(path):
            r["_kind"], r["_split"] = kind, split
            rows.append(r)
    log(f"  {len(rows)} lesi ditemukan di CSV ({'massa + kalsifikasi' if with_calc else 'massa saja'}).")

    log("  Membuat cadangan data dan model lama...")
    moved = backup_old(log)
    for c in ("benign", "malignant"):
        (DATA_DIR / c).mkdir(parents=True, exist_ok=True)

    crop_idx, full_idx = _dicom_index(src, "crop"), _dicom_index(src, "full")
    stage = {"crop": DATA_DIR / "_tahap_potongan", "ctx": DATA_DIR / "_tahap_konteks"}
    for d in stage.values():
        shutil.rmtree(d, ignore_errors=True)
        for c in ("benign", "malignant"):
            (d / c).mkdir(parents=True, exist_ok=True)

    # nama file ditetapkan lebih dulu (berurutan) agar pemrosesan paralel tidak bertabrakan
    jobs, used, skipped = [], set(), Counter()
    for r in rows:
        cls = PATHOLOGY.get(r.get("pathology", "").upper())
        if cls is None:
            skipped["label patologi tidak dikenal"] += 1
            continue
        pid = r.get("patient_id", "P_unknown")
        side = r.get("left or right breast", "").upper()
        view = r.get("image view", "").upper()
        abn = r.get("abnormality id", "1")
        prefix = "" if r["_kind"] == "mass" else "calc_"
        name, n = f"{pid}_{side}_{view}_{prefix}{abn}_{r['_split']}.png", 2
        base = name
        while f"{cls}/{name}" in used:
            name = base.replace(".png", f"_{n}.png"); n += 1
        used.add(f"{cls}/{name}")
        jobs.append((r, cls, name))

    log(f"  Memotong {len(jobs)} lesi dari mamografi utuh (konteks {CONTEXT:g}x ukuran massa)...")
    from concurrent.futures import ThreadPoolExecutor
    import os
    results = [None] * len(jobs)
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 2)) as pool:
        futs = {pool.submit(_process_row, src, r, crop_idx, full_idx,
                            stage["crop"] / cls / name, stage["ctx"] / cls / name): k
                for k, (r, cls, name) in enumerate(jobs)}
        from concurrent.futures import as_completed
        for done, f in enumerate(as_completed(futs), 1):
            results[futs[f]] = f.result()
            if done % 100 == 0 or done == len(jobs):
                log(f"  {done}/{len(jobs)} lesi diproses...")

    n_ctx = sum(1 for x in results if x["ctx"])
    n_crop = sum(1 for x in results if x["crop"])
    use_ctx = len(jobs) > 0 and n_ctx >= MIN_CONTEXT_SUCCESS * len(jobs)
    which = "ctx" if use_ctx else "crop"
    log(f"  Potongan berkonteks berhasil: {n_ctx}/{len(jobs)}; potongan bawaan: {n_crop}/{len(jobs)}.")
    log("  Dipakai: " + ("potongan berkonteks (massa + jaringan sekitar)." if use_ctx else
                         "potongan bawaan CBIS-DDSM (mamografi utuh/mask tidak cukup lengkap)."))

    meta_rows, counts = [], Counter()
    for (r, cls, name), res in zip(jobs, results):
        if not res[which]:
            skipped["mamografi utuh/mask tidak ditemukan" if use_ctx else "potongan citra tidak ditemukan"] += 1
            continue
        shutil.move(str(stage[which] / cls / name), str(DATA_DIR / cls / name))
        counts[cls] += 1
        meta_rows.append({
            "file": f"{cls}/{name}", "class": cls, "patient_id": r.get("patient_id", "P_unknown"),
            "breast": r.get("left or right breast", "").upper(), "view": r.get("image view", "").upper(),
            "abnormality_id": r.get("abnormality id", "1"), "abnormality_type": r["_kind"],
            "split_resmi": r["_split"],
            "pathology": r.get("pathology", ""), "assessment_birads": r.get("assessment", ""),
            "mass_shape": r.get("mass shape", ""), "mass_margins": r.get("mass margins", ""),
            "calc_type": r.get("calc type", ""), "calc_distribution": r.get("calc distribution", ""),
            "breast_density": r.get("breast_density", r.get("breast density", "")),
            "subtlety": r.get("subtlety", ""),
            "lesion_box_xywh": " ".join(map(str, res["box"])) if res["box"] else "",
        })
    for d in stage.values():
        shutil.rmtree(d, ignore_errors=True)

    if meta_rows:
        with open(DATA_DIR / "cbis_ddsm_metadata.csv", "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(meta_rows[0].keys()))
            wr.writeheader(); wr.writerows(meta_rows)
    info = {
        "source": "CBIS-DDSM" + (" (massa + kalsifikasi)" if with_calc else " (massa)"),
        "input_type": "roi",
        "classes": ["benign", "malignant"],
        "label": "Patologi hasil biopsi (BENIGN_WITHOUT_CALLBACK dihitung jinak)",
        "created": datetime.now().isoformat(timespec="seconds"),
        "counts": dict(counts),
        "patients": len({m["patient_id"] for m in meta_rows}),
        "skipped": dict(skipped),
        "context_factor": CONTEXT if use_ctx else 1.0,
        "context_success": f"{n_ctx}/{len(jobs)}",
        "source_folder": str(src),
        "backups": moved,
    }
    (DATA_DIR / "dataset_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return info


def main(argv=None):
    ap = argparse.ArgumentParser(description="Siapkan dataset CBIS-DDSM untuk MammoAssist")
    ap.add_argument("source", nargs="?", help="folder hasil ekstrak CBIS-DDSM dari Kaggle")
    ap.add_argument("--with-calc", action="store_true", help="ikut sertakan lesi kalsifikasi")
    a = ap.parse_args(argv)

    src = None
    if a.source:
        src = find_source(Path(a.source.strip().strip('"')))
    else:
        for loc in default_locations():
            src = find_source(loc)
            if src:
                break
    if src is None:
        print("\n  [!] Folder CBIS-DDSM tidak ditemukan.")
        print("      Folder yang benar berisi subfolder 'csv' (dengan mass_case_description_train_set.csv) dan 'jpeg'.")
        return 1
    print(f"\n  Sumber: {src}")
    try:
        info = convert(src, a.with_calc)
    except Exception as exc:
        print(f"\n  [!] Gagal: {exc}")
        return 1
    print("\n  Selesai.")
    print(f"  Jinak (benign)   : {info['counts'].get('benign', 0)} citra")
    print(f"  Ganas (malignant): {info['counts'].get('malignant', 0)} citra")
    print(f"  Pasien           : {info['patients']}")
    print(f"  Jenis potongan   : " + (f"berkonteks {info['context_factor']:g}x ukuran massa" if info['context_factor'] > 1
                                    else "potongan bawaan CBIS-DDSM") + f" (berhasil {info['context_success']})")
    if info["skipped"]:
        print("  Dilewati         : " + ", ".join(f"{k} {v}" for k, v in info["skipped"].items()))
    print("\n  Langkah berikutnya: jalankan 'Jalankan Aplikasi.bat', buka menu Latih Model, lalu Mulai pelatihan.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
