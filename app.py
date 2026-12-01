"""MammoAssist: aplikasi web lokal untuk analisis mamografi berbantuan AI.

Jalankan:  python app.py   (atau klik dua kali "Jalankan Aplikasi.bat" di Windows)
"""
from __future__ import annotations

import os
import random
import threading
import time
import traceback
import webbrowser
from datetime import date, datetime
from pathlib import Path

from flask import Flask, abort, jsonify, redirect, render_template, request, send_file, url_for

from core import storage
from core.config import (APP_NAME, APP_VERSION, CLASS_LABELS, CLASSES, DATA_DIR, IMAGE_EXTENSIONS,
                         load_dataset_info, load_settings)
from core.dataset import MIN_PER_CLASS, scan_dataset
from core.classic_model import TrainingCancelled
from core.engine import Engine, NoModelError
from core.preprocessing import ImageReadError, load_image
from core.report import build_report
from core.training import SUMMARY_PATH, run_training
from core import stages as stg
from core.stages import STAGES

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 40 * 1024 * 1024  # 40 MB
engine = Engine()
IMAGE_NAMES = {"original", "processed", "heatmap", "overlay", "step_crop", "step_denoise", "step_hist",
               "step_edges", "step_seg", "step_mask"}


# --------------------------------------------------------------------------- pelatihan di latar belakang
class TrainManager:
    def __init__(self):
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.state = {"running": False, "stage": "", "progress": 0.0, "log": [], "error": None,
                      "started_at": None, "finished_at": None, "results": None, "cancelled": False}

    def snapshot(self, since: int = 0) -> dict:
        with self.lock:
            s = dict(self.state)
            s["log_total"] = len(s["log"])
            s["log"] = s["log"][since:]
        if s["started_at"]:
            end = s["finished_at"] or time.time()
            s["elapsed"] = round(end - s["started_at"], 1)
        return s

    def start(self) -> bool:
        with self.lock:
            if self.state["running"]:
                return False
            self.state.update(running=True, stage="Menyiapkan", progress=0.0, log=[], error=None,
                              started_at=time.time(), finished_at=None, results=None, cancelled=False)
            self.stop_event.clear()
        threading.Thread(target=self._run, daemon=True).start()
        return True

    def _log(self, msg):
        with self.lock:
            self.state["log"].append(f"[{datetime.now():%H:%M:%S}] {msg}")

    def _set(self, **kw):
        with self.lock:
            self.state.update(kw)

    def _run(self):
        try:
            out = run_training(log=self._log,
                               progress=lambda f: self._set(progress=round(min(max(f, 0), 1), 4)),
                               stage=lambda s: self._set(stage=s), should_stop=self.stop_event.is_set)
            engine.reload()
            self._set(results={k: {"model_name": v["model_name"], "auc": v["metrics"]["auc_malignant"],
                                   "f1": v["metrics"]["macro_f1"]} for k, v in out["results"].items()})
            self._log("Model tersimpan dan langsung dipakai aplikasi.")
        except TrainingCancelled:
            engine.reload()
            self._set(cancelled=True, stage="Dihentikan")
            self._log("Pelatihan dihentikan. Model lama (bila ada) tetap dipakai.")
        except Exception as exc:
            traceback.print_exc()
            self._set(error=str(exc))
            self._log(f"GAGAL: {exc}")
        finally:
            self._set(running=False, finished_at=time.time())


    def stop(self) -> bool:
        if not self.state["running"]:
            return False
        self.stop_event.set()
        self._log("Permintaan berhenti diterima, menunggu langkah yang sedang berjalan selesai...")
        return True


trainer = TrainManager()


# --------------------------------------------------------------------------- helper
@app.context_processor
def inject_globals():
    st = engine.status()
    return {"APP_NAME": APP_NAME, "APP_VERSION": APP_VERSION, "engine_status": st,
            "CLASS_LABELS": CLASS_LABELS, "today": date.today().isoformat(),
            "training_running": trainer.state["running"], "model_info": engine.active_model_info(),
            "dataset_info": load_dataset_info(), "STAGES": STAGES}


@app.template_filter("pct")
def pct_filter(x, digits=1):
    if x is None:
        return "–"
    return f"{float(x) * 100:.{digits}f}%".replace(".", ",")


@app.template_filter("extract")
def extract_filter(key, mapping):
    """Ambil nilai dari kamus, dipakai sebagai map('extract', kamus) di template."""
    return mapping.get(key) if hasattr(mapping, "get") else mapping[key]


@app.template_filter("num")
def num_filter(x, digits=3):
    if x is None:
        return "–"
    return f"{float(x):.{digits}f}".replace(".", ",")


def _err(msg, code=400):
    return jsonify({"ok": False, "error": msg}), code


def _exam_payload(exam_id: int, result: dict) -> dict:
    data = {k: v for k, v in result.items() if k != "images"}
    data.update(ok=True, exam_id=exam_id,
                images={n: url_for("exam_image", exam_id=exam_id, name=n) for n in IMAGE_NAMES
                        if n in result.get("images", IMAGE_NAMES)},
                report_url=url_for("exam_report", exam_id=exam_id))
    return data


@app.errorhandler(413)
def too_large(_):
    return _err("Ukuran file melebihi 40 MB.", 413)


# --------------------------------------------------------------------------- halaman
@app.route("/")
def index():
    return render_template("analyze.html", page="analyze", has_data=scan_dataset().ready)


@app.route("/riwayat")
def history():
    q = request.args.get("q", "")
    return render_template("history.html", page="history", patients=storage.list_patients(q), q=q,
                           stats=storage.stats())


@app.route("/pasien/<code>")
def patient(code):
    exams = storage.patient_exams(code.upper())
    if not exams:
        return redirect(url_for("history"))
    return render_template("patient.html", page="history", code=code.upper(), exams=exams)


@app.route("/model")
def model_page():
    import json
    summary = None
    if SUMMARY_PATH.exists():
        summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    return render_template("model.html", page="model", summary=summary, CLASSES=CLASSES)


@app.route("/cara-kerja")
def howto_page():
    from core.pipeline import RADIO_FEATURES

    def radio_keys(ref):
        rows = [{"key": k, "label": l, "fmt": f, "how": h, "auc": ref[k]["auc"]}
                for k, l, f, h in RADIO_FEATURES if k in ref]
        return sorted(rows, key=lambda r: -r["auc"])
    return render_template("howto.html", page="howto", radio_keys=radio_keys)


def _example_context():
    """Contoh nyata dari pemeriksaan terakhir: URL gambar tiap tahap + matriks piksel kecil."""
    import cv2
    import numpy as np
    ex = storage.latest_example()
    if not ex:
        return None
    d = storage.exam_dir(ex["id"])
    imgs = {n: url_for("exam_image", exam_id=ex["id"], name=n) for n in IMAGE_NAMES if (d / f"{n}.png").exists()}
    matrix = None
    proc = cv2.imread(str(d / "processed.png"), cv2.IMREAD_GRAYSCALE)
    if proc is not None:
        s = proc.shape[0]
        # pita mendatar yang melintasi tepi massa (dari mask segmentasi bila ada), supaya terlihat lompatan gelap -> terang
        cx = s // 2
        mask = cv2.imread(str(d / "step_mask.png"), cv2.IMREAD_GRAYSCALE)
        if mask is not None:
            mask = cv2.resize(mask, (s, s), interpolation=cv2.INTER_NEAREST)
            row = np.where(mask[s // 2] > 127)[0]
            edge = int(row[0]) if len(row) else s // 4
        else:
            edge = s // 4
        w = max(40, s // 5)
        x0, x1 = max(0, edge - w), min(s, edge + w)
        y0, y1 = cx - w * 3 // 10, cx + w * 3 // 10
        band = cv2.resize(proc[y0:y1, x0:x1], (10, 6), interpolation=cv2.INTER_AREA)
        matrix = band.astype(int).tolist()
    return {"exam": ex, "images": imgs, "matrix": matrix, "details": ex.get("details") or {}}


@app.route("/cara-kerja/<slug>")
def stage_page(slug):
    st = stg.BY_SLUG.get(slug)
    if not st:
        abort(404)
    i = STAGES.index(st)
    from core.pipeline import RADIO_FEATURES
    meta = engine.status()["trained"].get("classic") or {}
    ex = _example_context()
    pg_meta = {"hasLatest": bool(ex and ex["images"].get("step_crop")), "threshold": meta.get("threshold"),
               "ops": meta.get("operating_points") or []}
    return render_template(f"stages/{slug}.html", page="howto", stage=st, stage_slug=slug, pg_meta=pg_meta,
                           prev=STAGES[i - 1] if i > 0 else None, next=STAGES[i + 1] if i < len(STAGES) - 1 else None,
                           ex=ex, radio=RADIO_FEATURES, cmeta=meta, motion=stg.motion_info)


@app.post("/api/playground")
def api_playground():
    from core import playground as pgm
    body = request.get_json(silent=True) or {}
    want = [w for w in body.get("want", []) if w in ("base", "denoise", "clahe", "edges", "segment", "features", "predict")]
    meta = (engine.status()["trained"].get("classic") or {})
    try:
        out = pgm.run(str(body.get("src", "latest")), body.get("params") or {}, want + (["proc"] if "predict" in want else []),
                      reference=meta.get("feature_reference"))
    except ValueError as exc:
        return _err(str(exc))
    proc = out.pop("proc_img", None)
    if "predict" in want and proc is not None:
        try:
            from core.metrics import restrict
            name = engine._pick("classic")
            model = engine.models[name]
            classes = model.meta.get("classes", list(CLASSES))
            from core.preprocessing import preprocess
            p_img, _ = preprocess(pgm.load_source(str(body.get("src", "latest")))[0], size=512, mode="roi")
            proba = restrict(model.predict_proba(p_img), [CLASSES.index(c) for c in classes])
            out["p_malignant"] = round(float(proba[CLASSES.index("malignant")]), 4)
            out["model_threshold"] = float(model.meta.get("threshold", 0.5))
        except NoModelError:
            out["p_malignant"] = None
    return jsonify({"ok": True, **out})


@app.post("/api/playground/upload")
def api_playground_upload():
    from core import playground as pgm
    f = request.files.get("file")
    if not f or not f.filename:
        return _err("Pilih gambar terlebih dahulu.")
    try:
        token = pgm.save_upload(f.read(), f.filename)
    except (ImageReadError, ValueError) as exc:
        return _err(str(exc))
    return jsonify({"ok": True, "src": "up-" + token})


@app.get("/motion/<path:name>")
def motion_file(name):
    p = (stg.MOTION_DIR / name).resolve()
    if p.parent != stg.MOTION_DIR.resolve() or not p.exists() or p.suffix.lower() not in stg.MOTION_EXT:
        abort(404)
    return send_file(p, mimetype=stg.MOTION_EXT[p.suffix.lower()], max_age=0, conditional=True)


@app.post("/api/motion/<slot>")
def api_motion(slot):
    if not stg.valid_slot(slot):
        return _err("Slot tidak valid.")
    try:
        f = request.files.get("file")
        if f and f.filename:
            stg.save_motion_file(slot, f.filename, f.read())
        elif request.form.get("url"):
            stg.save_motion_link(slot, request.form["url"])
        else:
            return _err("Pilih file atau tempel tautan terlebih dahulu.")
    except ValueError as exc:
        return _err(str(exc))
    return jsonify({"ok": True, "motion": stg.motion_info(slot)})


@app.post("/api/motion/<slot>/hapus")
def api_motion_delete(slot):
    if not stg.valid_slot(slot):
        return _err("Slot tidak valid.")
    stg.clear_motion(slot)
    return jsonify({"ok": True})


@app.route("/latih")
def train_page():
    scan = scan_dataset()
    return render_template("train.html", page="train", scan=scan, data_dir=str(DATA_DIR),
                           min_per_class=MIN_PER_CLASS, CLASSES=CLASSES)


# --------------------------------------------------------------------------- API
@app.post("/api/analyze")
def api_analyze():
    f = request.files.get("file")
    if not f or not f.filename:
        return _err("Pilih file mamografi terlebih dahulu.")
    if Path(f.filename).suffix.lower() not in IMAGE_EXTENSIONS:
        return _err("Format file tidak didukung. Gunakan PNG, JPG, BMP, TIFF, PGM, atau DICOM (.dcm).")
    try:
        code = storage.validate_code(request.form.get("patient_code", ""))
        exam_date = storage.validate_date(request.form.get("exam_date", ""))
        result = engine.analyze(f.read(), f.filename, box=_parse_box(request.form))
    except (ValueError, ImageReadError, NoModelError) as exc:
        return _err(str(exc))
    except Exception as exc:
        traceback.print_exc()
        return _err(f"Terjadi kesalahan saat analisis: {exc}", 500)
    exam_id = storage.save_exam(code, exam_date, f.filename, result, request.form.get("note", ""))
    return jsonify(_exam_payload(exam_id, result))


def _parse_box(form):
    """Kotak area tumor dari formulir (koordinat piksel citra asli), atau None."""
    vals = [form.get(k, "").strip() for k in ("box_x", "box_y", "box_w", "box_h")]
    if not all(vals):
        return None
    try:
        box = [float(v) for v in vals]
    except ValueError as exc:
        raise ValueError("Koordinat kotak area tumor tidak valid.") from exc
    if box[2] <= 0 or box[3] <= 0:
        raise ValueError("Ukuran kotak area tumor tidak valid.")
    return box


@app.post("/api/preview")
def api_preview():
    """Pratinjau PNG untuk semua format (termasuk DICOM/TIFF) agar area tumor bisa ditandai di browser."""
    import base64
    import cv2
    f = request.files.get("file")
    if not f or not f.filename:
        return _err("File tidak ditemukan.")
    if Path(f.filename).suffix.lower() not in IMAGE_EXTENSIONS:
        return _err("Format file tidak didukung. Gunakan PNG, JPG, BMP, TIFF, PGM, atau DICOM (.dcm).")
    try:
        raw, _ = load_image(f.read(), f.filename)
    except ImageReadError as exc:
        return _err(str(exc))
    h, w = raw.shape
    scale = min(1.0, 1400 / max(h, w))
    small = cv2.resize(raw, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", small)
    return jsonify({"ok": True, "width": int(w), "height": int(h),
                    "image": "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()})


@app.post("/api/analyze-sample")
def api_analyze_sample():
    scan = scan_dataset()
    classes = engine.active_model_info()["classes"]
    pool = [(c, p) for c in CLASSES if c in classes for p in scan.files[c]]
    if not pool:
        return _err("Folder data masih kosong, belum ada contoh yang bisa dipakai.")
    cls, path = random.choice(pool)
    try:
        result = engine.analyze(path.read_bytes(), path.name)
    except (ImageReadError, NoModelError) as exc:
        return _err(str(exc))
    exam_id = storage.save_exam("CONTOH", date.today().isoformat(), path.name, result, "Contoh dari dataset")
    data = _exam_payload(exam_id, result)
    data.update(true_class=cls, true_label=CLASS_LABELS[cls], filename=path.name, patient_code="CONTOH")
    return jsonify(data)


@app.get("/exam/<int:exam_id>/img/<name>.png")
def exam_image(exam_id, name):
    if name not in IMAGE_NAMES:
        abort(404)
    p = storage.exam_dir(exam_id) / f"{name}.png"
    if not p.exists():
        abort(404)
    return send_file(p, mimetype="image/png", max_age=3600)


@app.get("/exam/<int:exam_id>/laporan.pdf")
def exam_report(exam_id):
    exam = storage.get_exam(exam_id)
    if not exam:
        abort(404)
    meta = engine.status()["trained"].get(exam["engine"])
    pdf = build_report(exam, meta)
    fname = f"Laporan_{exam['patient_code']}_{exam['exam_date']}_#{exam_id}.pdf"
    from io import BytesIO
    return send_file(BytesIO(pdf), mimetype="application/pdf", download_name=fname,
                     as_attachment=request.args.get("unduh") == "1")


@app.post("/api/exam/<int:exam_id>/delete")
def api_delete_exam(exam_id):
    exam = storage.get_exam(exam_id)
    if not exam:
        return _err("Pemeriksaan tidak ditemukan.", 404)
    storage.delete_exam(exam_id)
    return jsonify({"ok": True, "remaining": len(storage.patient_exams(exam["patient_code"]))})


@app.post("/api/train")
def api_train():
    if not scan_dataset().ready:
        return _err(f"Setiap kelas butuh minimal {MIN_PER_CLASS} gambar di folder data.")
    if not trainer.start():
        return _err("Pelatihan sedang berjalan.", 409)
    return jsonify({"ok": True})


@app.post("/api/train/stop")
def api_train_stop():
    if not trainer.stop():
        return _err("Tidak ada pelatihan yang sedang berjalan.", 409)
    return jsonify({"ok": True})


@app.get("/api/train/status")
def api_train_status():
    return jsonify(trainer.snapshot(int(request.args.get("since", 0))))


@app.get("/api/status")
def api_status():
    st = engine.status()
    return jsonify({"active": st["active"],
                    "trained": list(st["trained"].keys()), "training": trainer.state["running"]})


def main():
    port = int(os.environ.get("MAMMOASSIST_PORT", 5000))
    url = f"http://127.0.0.1:{port}"
    print(f"\n  {APP_NAME} v{APP_VERSION} berjalan di {url}\n  Tutup jendela ini untuk menghentikan aplikasi.\n")
    if os.environ.get("MAMMOASSIST_NO_BROWSER") != "1":
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
