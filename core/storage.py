"""Riwayat pemeriksaan (SQLite) dan penyimpanan gambar hasil analisis."""
from __future__ import annotations

import json
import re
import shutil
import sqlite3
from datetime import date, datetime
from pathlib import Path

import cv2

from .config import DB_PATH, EXAMS_DIR

CODE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{1,23}$")

SCHEMA = """
CREATE TABLE IF NOT EXISTS exams (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_code TEXT NOT NULL,
    exam_date TEXT NOT NULL,
    created_at TEXT NOT NULL,
    filename TEXT,
    engine TEXT,
    model_name TEXT,
    pred_class TEXT,
    p_normal REAL, p_benign REAL, p_malignant REAL,
    threshold REAL,
    risk TEXT,
    recommendation TEXT,
    hotspot REAL,
    warnings TEXT,
    note TEXT
);
CREATE INDEX IF NOT EXISTS idx_exams_patient ON exams(patient_code, exam_date);
"""


def _conn():
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    c.executescript(SCHEMA)
    cols = {r[1] for r in c.execute("PRAGMA table_info(exams)")}
    if "details" not in cols:  # basis data lama: tambah kolom rincian alur analisis (JSON)
        c.execute("ALTER TABLE exams ADD COLUMN details TEXT")
    return c


def validate_code(code: str) -> str:
    code = (code or "").strip().upper()
    if not CODE_RE.match(code):
        raise ValueError("Kode pasien 2–24 karakter: huruf, angka, '-' atau '_'. Jangan memakai nama asli.")
    return code


def validate_date(value: str) -> str:
    value = (value or "").strip() or date.today().isoformat()
    try:
        d = date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError("Format tanggal pemeriksaan tidak valid.") from exc
    if d > date.today():
        raise ValueError("Tanggal pemeriksaan tidak boleh di masa depan.")
    return d.isoformat()


def exam_dir(exam_id: int) -> Path:
    return EXAMS_DIR / str(exam_id)


def save_exam(patient_code: str, exam_date: str, filename: str, result: dict, note: str = "") -> int:
    with _conn() as c:
        cur = c.execute(
            """INSERT INTO exams (patient_code, exam_date, created_at, filename, engine, model_name, pred_class,
               p_normal, p_benign, p_malignant, threshold, risk, recommendation, hotspot, warnings, note)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (patient_code, exam_date, datetime.now().isoformat(timespec="seconds"), filename, result["engine"],
             result.get("model_name"), result["pred_class"], result["probs"]["normal"], result["probs"]["benign"],
             result["probs"]["malignant"], result["threshold"], result["risk"], result["recommendation"],
             result["hotspot"], json.dumps(result["warnings"], ensure_ascii=False), note[:500]))
        exam_id = cur.lastrowid
        details = {k: result.get(k) for k in ("pipeline", "analysis", "input_type", "box")}
        c.execute("UPDATE exams SET details=? WHERE id=?", (json.dumps(details, ensure_ascii=False), exam_id))
    d = exam_dir(exam_id)
    d.mkdir(parents=True, exist_ok=True)
    for name, img in result["images"].items():
        cv2.imwrite(str(d / f"{name}.png"), img)
    return exam_id


def _row(r: sqlite3.Row) -> dict:
    d = dict(r)
    d["warnings"] = json.loads(d.get("warnings") or "[]")
    try:
        d["details"] = json.loads(d.get("details") or "{}")
    except (TypeError, ValueError):
        d["details"] = {}
    return d


def get_exam(exam_id: int) -> dict | None:
    with _conn() as c:
        r = c.execute("SELECT * FROM exams WHERE id=?", (exam_id,)).fetchone()
    return _row(r) if r else None


def patient_exams(code: str) -> list[dict]:
    with _conn() as c:
        rows = c.execute("SELECT * FROM exams WHERE patient_code=? ORDER BY exam_date, id", (code,)).fetchall()
    return [_row(r) for r in rows]


def list_patients(query: str = "") -> list[dict]:
    with _conn() as c:
        rows = c.execute(
            """SELECT patient_code, COUNT(*) AS n, MAX(exam_date) AS last_date,
                      GROUP_CONCAT(p_malignant) AS series
               FROM (SELECT * FROM exams ORDER BY exam_date, id)
               WHERE patient_code LIKE ? GROUP BY patient_code ORDER BY MAX(created_at) DESC""",
            (f"%{query.strip().upper()}%",)).fetchall()
        out = []
        for r in rows:
            last = c.execute("SELECT risk, p_malignant FROM exams WHERE patient_code=? "
                             "ORDER BY exam_date DESC, id DESC LIMIT 1", (r["patient_code"],)).fetchone()
            out.append({"code": r["patient_code"], "n": r["n"], "last_date": r["last_date"],
                        "last_risk": last["risk"], "last_p": last["p_malignant"],
                        "series": [float(x) for x in (r["series"] or "").split(",") if x]})
    return out


def latest_example() -> dict | None:
    """Pemeriksaan terbaru yang gambarnya lengkap (untuk contoh di halaman Cara Kerja)."""
    with _conn() as c:
        rows = c.execute("SELECT * FROM exams ORDER BY id DESC LIMIT 30").fetchall()
    fallback = None
    for r in rows:
        d = exam_dir(r["id"])
        if (d / "step_seg.png").exists():
            return _row(r)
        if fallback is None and (d / "step_denoise.png").exists():
            fallback = _row(r)
    return fallback


def stats() -> dict:
    with _conn() as c:
        r = c.execute("SELECT COUNT(*) AS n, COUNT(DISTINCT patient_code) AS p, "
                      "SUM(risk='tinggi') AS hi FROM exams").fetchone()
    return {"exams": r["n"] or 0, "patients": r["p"] or 0, "high": r["hi"] or 0}


def delete_exam(exam_id: int) -> None:
    with _conn() as c:
        c.execute("DELETE FROM exams WHERE id=?", (exam_id,))
    shutil.rmtree(exam_dir(exam_id), ignore_errors=True)
