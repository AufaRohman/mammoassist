"""Memindai folder data, memproses citra (dengan cache), dan mengelompokkan gambar kembar."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np

import re

from .config import CACHE_DIR, CLASSES, DATA_DIR, FOLDER_ALIASES, IMAGE_EXTENSIONS, processed_size
from .preprocessing import PREPROC_VERSION, ImageReadError, dhash, hamming, is_mask_file, load_image, preprocess

CACHE_FILE = CACHE_DIR / "preprocessed.joblib"
MIN_PER_CLASS = 5


@dataclass
class ScanResult:
    files: dict = field(default_factory=lambda: {c: [] for c in CLASSES})
    masks_skipped: int = 0
    other_skipped: int = 0
    missing_classes: list = field(default_factory=list)
    found_dirs: list = field(default_factory=list)    # (folder relatif, kelas, jumlah citra)
    top_entries: list = field(default_factory=list)   # isi langsung folder data, untuk bantuan

    @property
    def counts(self) -> dict:
        return {c: len(v) for c, v in self.files.items()}

    @property
    def active_classes(self) -> list:
        """Kelas yang dipakai. Normal bersifat opsional (mis. CBIS-DDSM hanya jinak dan ganas)."""
        return [c for c in CLASSES if self.files[c]]

    @property
    def problems(self) -> list:
        out = []
        for c in ("benign", "malignant"):
            if len(self.files[c]) < MIN_PER_CLASS:
                out.append(f"Kelas {c} butuh minimal {MIN_PER_CLASS} citra (sekarang {len(self.files[c])}).")
        n = len(self.files["normal"])
        if 0 < n < MIN_PER_CLASS:
            out.append(f"Kelas normal berisi {n} citra. Kosongkan atau isi minimal {MIN_PER_CLASS} citra.")
        return out

    @property
    def ready(self) -> bool:
        return not self.problems


KEYWORDS = {
    "normal": ("normal",),
    "benign": ("benign", "jinak"),
    "malignant": ("malignant", "ganas", "cancer", "kanker"),
}


def _class_of(folder_name: str) -> str | None:
    """Kenali kelas dari nama folder, termasuk variasi seperti 'Benign cases' atau 'malignant_images'."""
    name = folder_name.strip().lower()
    for cls, aliases in FOLDER_ALIASES.items():
        if name in aliases:
            return cls
    hits = []
    for cls, words in KEYWORDS.items():
        if any(w in name for w in words):
            if cls == "normal" and "abnormal" in name:
                continue
            hits.append(cls)
    return hits[0] if len(hits) == 1 else None


def scan_dataset(root: Path = DATA_DIR) -> ScanResult:
    """Cari folder kelas di kedalaman berapa pun, mis. data/Dataset_X/benign/."""
    res = ScanResult()
    if not root.exists():
        res.missing_classes = list(CLASSES)
        return res
    try:
        for e in sorted(root.iterdir()):
            if e.is_dir():
                n = sum(1 for _ in e.rglob("*") if _.is_file())
                res.top_entries.append(f"{e.name}{chr(92)} ({n} file)")
            elif not e.name.startswith("LETAKKAN"):
                res.top_entries.append(e.name)
    except OSError:
        pass

    class_dirs = []
    for d in sorted((p for p in root.rglob("*") if p.is_dir()), key=lambda p: len(p.parts)):
        cls = _class_of(d.name)
        if cls is None:
            continue
        if any(parent in [cd for cd, _ in class_dirs] for parent in d.parents):
            continue  # sudah tercakup oleh folder kelas di atasnya
        class_dirs.append((d, cls))

    seen = set()
    for d, cls in class_dirs:
        n_before = len(res.files[cls])
        for f in sorted(d.rglob("*")):
            if not f.is_file() or f in seen:
                continue
            seen.add(f)
            if f.suffix.lower() not in IMAGE_EXTENSIONS:
                res.other_skipped += 1
            elif is_mask_file(f):
                res.masks_skipped += 1
            else:
                res.files[cls].append(f)
        res.found_dirs.append((str(d.relative_to(root)), cls, len(res.files[cls]) - n_before))
    res.missing_classes = [c for c in CLASSES if not res.files[c]]
    return res


def load_processed(scan: ScanResult, log=print, progress=None, mode: str = "full"):
    """Proses semua citra (pakai cache bila file tidak berubah).

    Mengembalikan (X_img [N,S,S] uint8, y [N], paths, hashes, n_unreadable).
    """
    try:
        cache = joblib.load(CACHE_FILE)
    except Exception:
        cache = {}
    imgs, ys, paths, hashes = [], [], [], []
    unreadable = 0
    all_items = [(c, f) for c in CLASSES for f in scan.files[c]]
    changed = False
    for i, (cls, f) in enumerate(all_items):
        key = str(f.resolve())
        stat = f.stat()
        sig = (stat.st_mtime_ns, stat.st_size)
        entry = cache.get(key)
        if entry is None or entry["sig"] != sig or entry.get("mode", "full") != mode \
                or entry["img"].shape[0] != processed_size(mode) or entry.get("pv") != PREPROC_VERSION:
            try:
                raw, _ = load_image(f)
                proc, _ = preprocess(raw, size=processed_size(mode), mode=mode)
            except (ImageReadError, Exception) as exc:  # file rusak dilewati
                unreadable += 1
                log(f"Lewati file tidak terbaca: {f.name} ({exc})")
                continue
            entry = {"sig": sig, "img": proc, "hash": dhash(proc, 16), "mode": mode, "pv": PREPROC_VERSION}
            cache[key] = entry
            changed = True
        imgs.append(entry["img"]); ys.append(CLASSES.index(cls))
        paths.append(f); hashes.append(entry["hash"])
        if progress and (i % 20 == 0 or i == len(all_items) - 1):
            progress(i + 1, len(all_items))
    if changed:
        joblib.dump(cache, CACHE_FILE, compress=3)
    return np.stack(imgs), np.asarray(ys), paths, hashes, unreadable


PATIENT_RE = re.compile(r"(?:^|[^A-Za-z0-9])(P_\d{3,6})(?:[^0-9]|$)")


def patient_key(path: Path) -> str | None:
    """ID pasien dari nama file, mis. 'P_00038_LEFT_CC_1.png' -> 'P_00038' (format CBIS-DDSM)."""
    m = PATIENT_RE.search(path.stem)
    return m.group(1) if m else None


SPLIT_RE = re.compile(r"_(train|test)(?:_\d+)?$")


def official_split(paths) -> np.ndarray:
    """Split resmi dari nama file (mis. '..._train.png' / '..._test.png', format konverter CBIS-DDSM)."""
    out = []
    for p in paths:
        m = SPLIT_RE.search(Path(p).stem)
        out.append(m.group(1) if m else "")
    return np.asarray(out)


def duplicate_groups(hashes: list[int], max_distance: int = 12, paths=None) -> tuple[np.ndarray, int, int]:
    """Kelompokkan citra yang tidak boleh terpisah ke data latih & uji:
    citra yang (hampir) identik, dan citra dari pasien yang sama (mis. tampilan CC dan MLO).

    Mengembalikan (grup, jumlah citra kembar, jumlah pasien yang dikenali).
    """
    n = len(hashes)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    n_dupes = 0
    for i in range(n):
        for j in range(i + 1, n):
            if hamming(hashes[i], hashes[j]) <= max_distance:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj
                    n_dupes += 1

    patients = {}
    for i, p in enumerate(paths or []):
        key = patient_key(Path(p))
        if key is None:
            continue
        if key in patients:
            ri, rj = find(i), find(patients[key])
            if ri != rj:
                parent[ri] = rj
        else:
            patients[key] = i
    roots = [find(i) for i in range(n)]
    _, groups = np.unique(roots, return_inverse=True)
    return groups, n_dupes, len(patients)
