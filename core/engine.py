"""Mesin analisis: model machine learning klasik (scikit-learn) untuk memprediksi, menjelaskan,
dan memberi rekomendasi."""
from __future__ import annotations

import threading
import time

import cv2
import numpy as np

from .classic_model import ClassicModel
from .config import CLASS_LABELS, CLASSES, load_settings, processed_size
from .metrics import MAL, restrict
from . import pipeline as pl
from .preprocessing import crop_box, crop_context, load_image, preprocess, quality_warnings

RISK_TEXT = {
    "tinggi": ("Risiko tinggi",
               "Disarankan segera dirujuk ke dokter spesialis untuk evaluasi lanjutan dan pertimbangan biopsi."),
    "tinjau": ("Perlu ditinjau",
               "Hasil model tidak meyakinkan. Disarankan peninjauan oleh dokter spesialis radiologi sebelum "
               "mengambil keputusan."),
    "rendah": ("Risiko rendah", ""),
}


class NoModelError(RuntimeError):
    pass


class Engine:
    def __init__(self):
        self._lock = threading.Lock()
        self.models: dict = {}
        self.reload()

    def reload(self):
        with self._lock:
            self.models = {}
            for cls in (ClassicModel,):
                try:
                    m = cls.load()
                except Exception as exc:  # model rusak/tidak cocok -> abaikan
                    print(f"[peringatan] gagal memuat model {cls.__name__}: {exc}")
                    m = None
                if m is not None:
                    self.models[m.engine] = m

    def status(self) -> dict:
        setting = load_settings().get("active_engine", "auto")
        return {
            "trained": {k: v.meta for k, v in self.models.items()},
            "setting": setting,
            "active": self._pick(setting, raise_error=False),
        }

    def _pick(self, setting: str, raise_error=True):
        if "classic" in self.models:  # aplikasi hanya memakai machine learning klasik
            return "classic"
        if raise_error:
            raise NoModelError("Belum ada model yang terlatih. Buka menu 'Latih Model' terlebih dahulu.")
        return None

    def active_model_info(self) -> dict:
        """Jenis input dan kelas dari model yang sedang dipakai (untuk tampilan)."""
        name = self._pick(load_settings().get("active_engine", "auto"), raise_error=False)
        if not name:
            return {"input_type": None, "classes": list(CLASSES)}
        meta = self.models[name].meta
        return {"input_type": meta.get("input_type", "full"), "classes": meta.get("classes", list(CLASSES))}

    def analyze(self, data: bytes, filename: str, box=None) -> dict:
        t0 = time.time()
        with self._lock:
            engine_name = self._pick(load_settings().get("active_engine", "auto"))
            model = self.models[engine_name]
        mode = model.meta.get("input_type", "full")
        classes = model.meta.get("classes", list(CLASSES))
        active = [CLASSES.index(c) for c in classes]
        raw, info = load_image(data, filename)
        region = raw
        if box is not None:
            if mode != "roi":
                box = None  # model mamografi utuh tidak memakai kotak
            else:
                ctx = float(model.meta.get("context_factor", 1.0) or 1.0)
                region = crop_context(raw, box, ctx) if ctx > 1.0 else crop_box(raw, box)
        steps: dict = {}
        proc, meta = preprocess(region, size=processed_size(mode), mode=mode, steps=steps)
        warnings = quality_warnings(region, info, meta)
        if mode == "roi" and box is None and min(raw.shape) > 1200:
            warnings.append("Gambar besar tanpa area yang ditandai. Model ini dilatih pada potongan area tumor; "
                            "tandai area massa agar hasilnya sesuai.")

        proba = restrict(model.predict_proba(proc), active)
        pred = int(proba.argmax())
        threshold = float(model.meta.get("threshold", 0.5))
        p_mal = float(proba[MAL])
        top = float(proba.max())
        if p_mal >= threshold:
            risk = "tinggi"
        elif p_mal >= 0.6 * threshold or top < 0.5:
            risk = "tinjau"
        else:
            risk = "rendah"
        title, rec = RISK_TEXT[risk]
        if risk == "rendah":
            rec = ("Model tidak menemukan tanda yang mencurigakan. Lanjutkan skrining rutin sesuai anjuran dokter."
                   if CLASSES[pred] == "normal" else
                   "Kemungkinan jinak menurut model. Disarankan pemantauan ulang sesuai jadwal dari dokter.")

        # Peta perhatian: untuk risiko tinggi/ragu jelaskan kelas ganas; untuk jinak jelaskan massa jinaknya;
        # untuk citra yang dinilai normal tidak ada area yang perlu ditandai.
        breast = self._content_mask(proc) if mode == "roi" else self._breast_mask(proc)
        if risk != "rendah" or CLASSES[pred] == "malignant":
            target = MAL
        elif CLASSES[pred] == "benign":
            target = pred
        else:
            target = None
        if target is None:
            heat = np.zeros(proc.shape, np.float32)
        else:
            heat = self._postprocess_heat(model.explain(proc, target=target), breast)
        hotspot = float(((heat > 0.5) & breast).sum() / max(1, breast.sum()))

        # ---- tahap analisis yang bisa dijelaskan: segmentasi massa + ciri radiologis vs nilai khas jinak/ganas
        images = self._render(raw, proc, heat, box)
        images["step_crop"] = steps["crop"]
        images["step_denoise"] = steps["denoise"]
        images["step_hist"] = pl.histogram_image(steps["denoise"], steps["clahe"])
        images["step_edges"] = pl.edges_image(proc)
        analysis = None
        if mode == "roi":
            mask, seg_info = pl.segment_mass(proc)
            vals, detail = pl.radiomic_values(proc, mask)
            ref = model.meta.get("feature_reference")
            analysis = {"segmentation": seg_info, **pl.explain_case(vals, ref)}
            images["step_seg"] = pl.segmentation_image(proc, mask, detail)
            images["step_mask"] = pl.mask_image(mask)
        pipeline_info = {
            "input": {"size": [int(raw.shape[1]), int(raw.shape[0])], "format": info.get("format"),
                      "bit_depth": info.get("bit_depth"), "box": [int(round(v)) for v in box] if box is not None else None},
            "preprocessing": {"crop_size": [int(region.shape[1]), int(region.shape[0])],
                              "context": float(model.meta.get("context_factor", 1.0) or 1.0) if box is not None else None,
                              "output_size": int(proc.shape[0]), "median": 3},
            "processing": {"contrast_before": round(float(steps["denoise"][steps["denoise"] > 8].std()), 1)
                           if (steps["denoise"] > 8).any() else None,
                           "contrast_after": round(float(proc[proc > 8].std()), 1) if (proc > 8).any() else None,
                           "clahe": {"clip": 2.0, "tiles": 8}},
            "group_importance": model.meta.get("group_importance") or {},
            "n_features": model.meta.get("n_features"),
        }

        return {
            "engine": engine_name,
            "model_name": model.meta.get("model_name"),
            "model_trained_at": model.meta.get("trained_at"),
            "probs": {c: round(float(p), 4) for c, p in zip(CLASSES, proba)},
            "classes": classes,
            "input_type": mode,
            "box": [int(round(v)) for v in box] if box is not None else None,
            "pred_class": CLASSES[pred],
            "pred_label": CLASS_LABELS[CLASSES[pred]],
            "p_malignant": round(p_mal, 4),
            "threshold": round(threshold, 4),
            "risk": risk,
            "risk_title": title,
            "recommendation": rec,
            "hotspot": round(hotspot, 4),
            "explained_class": CLASSES[target] if target is not None else None,
            "warnings": warnings,
            "seconds": round(time.time() - t0, 2),
            "pipeline": pipeline_info,
            "analysis": analysis,
            "images": images,
        }

    @staticmethod
    def _content_mask(proc: np.ndarray) -> np.ndarray:
        """Area citra tanpa padding hitam (untuk potongan area tumor)."""
        rows, cols = np.where(proc.max(axis=1) > 0)[0], np.where(proc.max(axis=0) > 0)[0]
        m = np.zeros(proc.shape, bool)
        if len(rows) and len(cols):
            m[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1] = True
        return m

    @staticmethod
    def _breast_mask(proc: np.ndarray) -> np.ndarray:
        """Area jaringan payudara: komponen terang terbesar (tanpa padding dan bintik latar)."""
        m = (proc > 10).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
        if n <= 1:
            return proc > 10
        biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        return lab == biggest

    @staticmethod
    def _postprocess_heat(heat_small: np.ndarray, breast: np.ndarray) -> np.ndarray:
        s = breast.shape[0]
        heat = cv2.resize(np.asarray(heat_small, np.float32), (s, s), interpolation=cv2.INTER_CUBIC)
        heat = cv2.GaussianBlur(heat, (0, 0), s / 20)
        heat[~breast] = 0
        heat = np.clip(heat, 0, None)
        mx = heat.max()
        return heat / mx if mx > 1e-8 else np.zeros_like(heat)

    @staticmethod
    def _render(raw: np.ndarray, proc: np.ndarray, heat: np.ndarray, box=None) -> dict:
        h, w = raw.shape
        scale = min(1.0, 900 / max(h, w))
        original = cv2.resize(raw, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        if box is not None:  # tampilkan kotak area yang dianalisis pada citra asli
            original = cv2.cvtColor(original, cv2.COLOR_GRAY2BGR)
            x, y, bw, bh = (int(round(v * scale)) for v in box)
            t = max(2, int(round(min(original.shape[:2]) / 220)))
            cv2.rectangle(original, (x, y), (x + bw, y + bh), (40, 210, 250), t)
        size = 512
        base = cv2.resize(proc, (size, size), interpolation=cv2.INTER_CUBIC)
        hm = cv2.resize(heat, (size, size), interpolation=cv2.INTER_CUBIC)
        cmap = getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET)
        color = cv2.applyColorMap((hm * 255).astype(np.uint8), cmap)
        alpha = np.clip((hm - 0.15) / 0.85, 0, 1)
        heat_rgba = np.dstack([color, (alpha * 220).astype(np.uint8)])  # BGRA
        base_bgr = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
        a = (alpha * 0.55)[..., None]
        overlay = (base_bgr * (1 - a) + color * a).astype(np.uint8)
        return {"original": original, "processed": base, "heatmap": heat_rgba, "overlay": overlay}
