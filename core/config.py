"""Konfigurasi global aplikasi MammoAssist."""
from pathlib import Path
import json

APP_NAME = "MammoAssist"
APP_VERSION = "1.5.0"

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"            # data/normal, data/benign, data/malignant
MODELS_DIR = BASE_DIR / "models"        # model terlatih + metrik
CACHE_DIR = MODELS_DIR / "cache"        # cache hasil preprocessing
STORAGE_DIR = BASE_DIR / "storage"      # riwayat pemeriksaan
EXAMS_DIR = STORAGE_DIR / "exams"
DB_PATH = STORAGE_DIR / "riwayat.db"
SETTINGS_PATH = MODELS_DIR / "settings.json"
MOTION_DIR = BASE_DIR / "motion"        # video/animasi penjelas tiap tahap (diisi pengguna)
DATASET_INFO_PATH = DATA_DIR / "dataset_info.json"  # dibuat oleh konverter dataset (mis. CBIS-DDSM)

for _d in (DATA_DIR, MODELS_DIR, CACHE_DIR, STORAGE_DIR, EXAMS_DIR, MOTION_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Urutan kelas tetap: indeks 2 selalu "malignant"
CLASSES = ["normal", "benign", "malignant"]
CLASS_LABELS = {
    "normal": "Normal",
    "benign": "Jinak (benign)",
    "malignant": "Ganas (malignant)",
}
# Nama folder lain yang juga diterima untuk tiap kelas
FOLDER_ALIASES = {
    "normal": {"normal", "normals"},
    "benign": {"benign", "jinak"},
    "malignant": {"malignant", "ganas", "cancer"},
}

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".pgm", ".dcm"}
PROCESSED_SIZE = 256      # ukuran citra hasil preprocessing untuk mamografi utuh (piksel)
ROI_PROCESSED_SIZE = 512  # potongan area tumor disimpan lebih tajam agar tepi massa tidak hilang
TARGET_SENSITIVITY = 0.90 # ambang dipilih agar minimal 90% kasus ganas tertangkap
RANDOM_STATE = 42

DEFAULT_SETTINGS = {"active_engine": "classic"}  # hanya ML klasik


def load_settings() -> dict:
    try:
        data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        return {**DEFAULT_SETTINGS, **data}
    except Exception:
        return dict(DEFAULT_SETTINGS)


def save_settings(settings: dict) -> None:
    SETTINGS_PATH.write_text(json.dumps(settings, indent=2), encoding="utf-8")


def load_dataset_info() -> dict:
    """Keterangan dataset. input_type: 'full' (mamografi utuh) atau 'roi' (potongan area tumor)."""
    try:
        info = json.loads(DATASET_INFO_PATH.read_text(encoding="utf-8"))
    except Exception:
        info = {}
    info.setdefault("input_type", "full")
    info.setdefault("source", "Folder data sendiri")
    return info


def processed_size(mode: str) -> int:
    return ROI_PROCESSED_SIZE if mode == "roi" else PROCESSED_SIZE
