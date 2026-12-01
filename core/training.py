"""Alur pelatihan lengkap. Bisa dipanggil dari aplikasi atau dari baris perintah:

    python -m core.training            # latih model ML klasik
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from datetime import datetime

from .config import CLASS_LABELS, CLASSES, DATA_DIR, MODELS_DIR, load_dataset_info
from .dataset import MIN_PER_CLASS, duplicate_groups, load_processed, official_split, scan_dataset

SUMMARY_PATH = MODELS_DIR / "dataset_summary.json"


def run_training(log=print, progress=None, stage=None, should_stop=None) -> dict:
    """Latih model machine learning klasik dari folder data/."""
    progress = progress or (lambda f: None)
    should_stop = should_stop or (lambda: False)
    stage = stage or (lambda s: None)

    stage("Memindai folder data")
    scan = scan_dataset()
    info = load_dataset_info()
    mode = info["input_type"]
    log(f"Folder data: {DATA_DIR}")
    log(f"Sumber dataset: {info['source']} | jenis citra: "
        + ("potongan area tumor (ROI)" if mode == "roi" else "mamografi utuh"))
    log("Jumlah gambar: " + ", ".join(f"{c} {n}" for c, n in scan.counts.items())
        + f" | file mask dilewati: {scan.masks_skipped}")
    if not scan.ready:
        raise RuntimeError("Dataset belum siap. " + " ".join(scan.problems))
    classes = scan.active_classes
    log("Kelas yang dilatih: " + ", ".join(CLASS_LABELS[c] for c in classes)
        + ("" if "normal" in classes else " (tanpa kelas normal)"))

    stage("Memproses citra")
    log("Memproses citra (" + ("perjelas kontras, jadikan persegi" if mode == "roi"
                               else "potong area payudara, seragamkan arah, perjelas kontras") + ")...")
    images, y, paths, hashes, unreadable = load_processed(scan, log=log, mode=mode,
                                                          progress=lambda i, n: progress(0.15 * i / n))
    groups, n_dupes, n_patients = duplicate_groups(hashes, paths=paths)
    log(f"{len(y)} gambar siap. Gambar kembar terdeteksi: {n_dupes}."
        + (f" ID pasien dikenali: {n_patients}; semua citra satu pasien selalu berada di kelompok yang sama."
           if n_patients else "")
        + f" Validasi memakai {len(set(groups.tolist()))} kelompok yang tidak boleh terpecah ke data latih & uji.")

    split = official_split(paths)
    has_split = bool((split == "train").any() and (split == "test").any())
    if has_split:
        # pastikan satu kelompok (pasien) tidak ada di train dan test sekaligus
        bad = {g for g in set(groups[split == "test"].tolist()) if g in set(groups[split == "train"].tolist())}
        if bad:
            log(f"Peringatan: {len(bad)} kelompok muncul di train dan test resmi; dipindahkan seluruhnya ke test.")
            split = np.where(np.isin(groups, list(bad)), "test", split)
        n_tr, n_te = int((split == "train").sum()), int((split == "test").sum())
        log(f"Split resmi ditemukan: {n_tr} citra latih, {n_te} citra uji. Data uji baru dipakai di akhir, "
            "setelah model dan ambang ditetapkan.")
    else:
        split = None
        log("Tidak ada split resmi; kinerja dilaporkan dari validasi silang berkelompok.")

    summary = {
        "scanned_at": datetime.now().isoformat(timespec="seconds"),
        "source": info["source"],
        "input_type": mode,
        "classes": classes,
        "counts": {c: int((y == CLASSES.index(c)).sum()) for c in classes},
        "masks_skipped": scan.masks_skipped,
        "unreadable": unreadable,
        "duplicates": int(n_dupes),
        "patients": int(n_patients),
        "groups": int(len(set(groups.tolist()))),
        "total": int(len(y)),
        "official_split": {"train": int((split == "train").sum()), "test": int((split == "test").sum())}
        if split is not None else None,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    stage("Melatih model ML klasik")
    from .classic_model import train_classic
    results = {"classic": train_classic(images, y, groups, log=log, progress=lambda f: progress(0.15 + 0.85 * f),
                                        should_stop=should_stop, dataset_info=info, split=split)}
    progress(1.0)
    stage("Selesai")
    return {"summary": summary, "results": results}


def main():
    ap = argparse.ArgumentParser(description="Latih model MammoAssist dari folder data/")
    ap.add_argument("--classic", action="store_true", help="(diabaikan) aplikasi hanya memakai ML klasik")
    ap.parse_args()
    last = [-1]

    def prog(f):
        pct = int(f * 100)
        if pct >= last[0] + 10:
            last[0] = pct
            print(f"  [{pct:3d}%]")

    out = run_training(progress=prog, stage=lambda s: print(f"\n== {s} =="))
    for eng, meta in out["results"].items():
        m = meta["metrics"]
        t = m["malignant_at_threshold"]
        print(f"\n{eng}: {meta['model_name']} | akurasi {m['accuracy']} | F1 makro {m['macro_f1']} "
              f"| AUC ganas {m['auc_malignant']} | sensitivitas {t['sensitivity']} | NPV {t['npv']}")


if __name__ == "__main__":
    main()
