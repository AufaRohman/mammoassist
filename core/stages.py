"""Daftar tahap alur pengolahan citra (untuk menu 'Cara Kerja') dan slot motion yang diisi pengguna."""
from __future__ import annotations

import json
import re
from pathlib import Path

from .config import MOTION_DIR

STAGES = [
    {"slug": "akuisisi", "n": "1", "title": "Akuisisi citra", "short": "Memasukkan mamografi dan menandai lokasi massa"},
    {"slug": "preprocessing", "n": "2", "title": "Preprocessing", "short": "Memotong, membersihkan noise, menyeragamkan ukuran"},
    {"slug": "processing", "n": "3", "title": "Processing", "short": "Memperjelas kontras (CLAHE) dan menyorot tepi"},
    {"slug": "analisis", "n": "4", "title": "Analisis", "short": "Segmentasi → ekstraksi fitur → klasifikasi",
     "parts": [("segmentasi", "4a", "Segmentasi"), ("ekstraksi-fitur", "4b", "Ekstraksi fitur"),
               ("klasifikasi", "4c", "Klasifikasi")]},
    {"slug": "visualisasi", "n": "5", "title": "Visualisasi & interpretasi", "short": "Membaca hasil dan alasannya"},
]
BY_SLUG = {s["slug"]: s for s in STAGES}

VIDEO_EXT = {".mp4": "video/mp4", ".webm": "video/webm", ".ogg": "video/ogg", ".mov": "video/mp4"}
IMAGE_EXT = {".gif": "image/gif", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
             ".webp": "image/webp", ".svg": "image/svg+xml"}
MOTION_EXT = {**VIDEO_EXT, **IMAGE_EXT}
SLOT_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,40}$")
LINKS_PATH = MOTION_DIR / "tautan.json"


def valid_slot(slot: str) -> bool:
    return bool(SLOT_RE.match(slot or ""))


def _links() -> dict:
    try:
        return json.loads(LINKS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _youtube_embed(url: str) -> str | None:
    m = re.search(r"(?:youtu\.be/|youtube\.com/(?:watch\?v=|embed/|shorts/))([A-Za-z0-9_-]{6,20})", url)
    return f"https://www.youtube.com/embed/{m.group(1)}" if m else None


def motion_info(slot: str) -> dict | None:
    """Isi slot motion: file di folder motion/ bernama <slot>.<ext>, atau tautan yang ditempel pengguna."""
    for p in sorted(MOTION_DIR.glob(f"{slot}.*")):
        ext = p.suffix.lower()
        if ext in MOTION_EXT:
            return {"kind": "video" if ext in VIDEO_EXT else "image", "file": p.name,
                    "mime": MOTION_EXT[ext], "mtime": int(p.stat().st_mtime)}
    link = _links().get(slot)
    if link:
        yt = _youtube_embed(link["url"])
        if yt:
            return {"kind": "youtube", "url": yt, "source": link["url"]}
        ext = Path(link["url"].split("?")[0]).suffix.lower()
        kind = "video" if ext in VIDEO_EXT else "image" if ext in IMAGE_EXT else "link"
        return {"kind": kind, "url": link["url"], "source": link["url"]}
    return None


def save_motion_file(slot: str, filename: str, data: bytes) -> None:
    ext = Path(filename).suffix.lower()
    if ext not in MOTION_EXT:
        raise ValueError("Format belum didukung. Gunakan MP4, WebM, GIF, PNG, JPG, WebP, atau SVG.")
    clear_motion(slot)
    (MOTION_DIR / f"{slot}{ext}").write_bytes(data)


def save_motion_link(slot: str, url: str) -> None:
    url = (url or "").strip()
    if not re.match(r"^https?://\S+$", url):
        raise ValueError("Tautan harus diawali http:// atau https://")
    clear_motion(slot)
    links = _links()
    links[slot] = {"url": url}
    LINKS_PATH.write_text(json.dumps(links, indent=2, ensure_ascii=False), encoding="utf-8")


def clear_motion(slot: str) -> None:
    for p in MOTION_DIR.glob(f"{slot}.*"):
        if p.suffix.lower() in MOTION_EXT:
            p.unlink()
    links = _links()
    if links.pop(slot, None) is not None:
        LINKS_PATH.write_text(json.dumps(links, indent=2, ensure_ascii=False), encoding="utf-8")
