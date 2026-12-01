"""Mesin ML klasik: fitur buatan + scikit-learn. Ringan dan selalu tersedia."""
from __future__ import annotations

import os
import time
from datetime import datetime

import cv2
import joblib
import numpy as np
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import CLASSES, MODELS_DIR, RANDOM_STATE
from .features import FEATURE_VERSION, GROUP_LABELS, extract_features, feature_groups
from .pipeline import RADIO_KEYS, reference_stats
from .metrics import MAL, bootstrap_auc_ci, compute_metrics, evaluate_split, sensitivity_threshold

MODEL_PATH = MODELS_DIR / "classic_model.joblib"


class TrainingCancelled(RuntimeError):
    """Pelatihan dihentikan oleh pengguna."""


def candidate_models() -> dict:
    return {
        "Baseline (selalu kelas terbanyak)": DummyClassifier(strategy="prior"),
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.05, class_weight="balanced", max_iter=2000)),
        ]),
        "Random Forest": Pipeline([
            ("clf", RandomForestClassifier(n_estimators=400, min_samples_leaf=2, class_weight="balanced_subsample",
                                           n_jobs=-1, random_state=RANDOM_STATE)),
        ]),
        "Gradient Boosting": Pipeline([
            ("clf", HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, class_weight="balanced",
                                                   random_state=RANDOM_STATE)),
        ]),
    }


def featurize(images: np.ndarray, progress=None, should_stop=None) -> np.ndarray:
    """Ekstraksi fitur paralel di semua core prosesor, diproses per potongan agar progres terlihat."""
    from joblib import Parallel, delayed
    feats, chunk = [], 512
    with Parallel(n_jobs=-1) as pool:
        for start in range(0, len(images), chunk):
            if should_stop and should_stop():
                raise TrainingCancelled("Pelatihan dihentikan oleh pengguna.")
            part = images[start:start + chunk]
            feats.extend(pool(delayed(extract_features)(img) for img in part) if len(part) > 32
                         else [extract_features(img) for img in part])
            if progress:
                progress(min(len(images), start + chunk), len(images))
    return np.stack(feats)


def _fit_fold(model, X, y, tr, te):
    m = clone(model).fit(X[tr], y[tr])
    proba = np.zeros((len(te), len(CLASSES)))
    proba[:, m.classes_] = m.predict_proba(X[te])
    return te, proba


def train_classic(images, y, groups, log=print, progress=None, should_stop=None,
                  dataset_info: dict | None = None, split=None) -> dict:
    """Bandingkan beberapa model dengan 5-fold CV (berkelompok), simpan yang terbaik."""
    t0 = time.time()
    should_stop = should_stop or (lambda: False)
    log("Mengekstraksi fitur tekstur, bentuk, dan tepi...")
    X = featurize(images, progress=lambda i, n: progress and progress(0.0 + 0.4 * i / n), should_stop=should_stop)
    dataset_info = dataset_info or {}
    classes = [CLASSES[i] for i in sorted(set(y.tolist()))]
    X_all, y_all, groups_all = X, y, groups
    test_mask = None
    if split is not None:  # pilih model & ambang hanya dari data latih resmi
        test_mask = np.asarray(split) == "test"
        X, y, groups = X_all[~test_mask], y_all[~test_mask], groups_all[~test_mask]
    n_splits = int(min(5, min((y == CLASSES.index(c)).sum() for c in classes)))
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    folds = list(cv.split(X, y, groups))

    comparison, oof_store = {}, {}
    models = candidate_models()
    for k, (name, model) in enumerate(models.items()):
        log(f"Validasi silang {n_splits}-fold: {name}...")
        oof = np.zeros((len(y), len(CLASSES)))
        if should_stop():
            raise TrainingCancelled("Pelatihan dihentikan oleh pengguna.")
        if name.startswith(("Baseline", "Logistic")):  # model satu-thread: jalankan kelima fold sekaligus
            from joblib import Parallel, delayed
            parts = Parallel(n_jobs=min(len(folds), os.cpu_count() or 1))(
                delayed(_fit_fold)(model, X, y, tr, te) for tr, te in folds)
        else:  # Random Forest / Gradient Boosting sudah memakai semua core di dalamnya
            parts = []
            for tr, te in folds:
                if should_stop():
                        raise TrainingCancelled("Pelatihan dihentikan oleh pengguna.")
                parts.append(_fit_fold(model, X, y, tr, te))
        for te, proba in parts:
            oof[te] = proba
        met = compute_metrics(y, oof, classes)
        comparison[name] = {"accuracy": met["accuracy"], "macro_f1": met["macro_f1"],
                            "auc_malignant": met["auc_malignant"]}
        oof_store[name] = (oof, met)
        log(f"  akurasi {met['accuracy']:.3f} | F1 makro {met['macro_f1']:.3f} | AUC ganas {met['auc_malignant']}")
        if progress:
            progress(0.4 + 0.5 * (k + 1) / len(models))

    real = {n: v for n, v in oof_store.items() if not n.startswith("Baseline")}
    best = max(real, key=lambda n: ((real[n][1]["auc_malignant"] or 0) + real[n][1]["macro_f1"]))
    oof, met = oof_store[best]
    threshold = sensitivity_threshold(y, oof[:, MAL])
    met_val = met
    met_val["auc_ci95"] = list(bootstrap_auc_ci(y, oof[:, MAL], groups))
    log(f"Model terbaik: {best}. Melatih ulang pada seluruh data latih...")
    final = clone(models[best]).fit(X, y)
    met_test = None
    if test_mask is not None:
        proba = np.zeros((int(test_mask.sum()), len(CLASSES)))
        proba[:, final.classes_] = final.predict_proba(X_all[test_mask])
        met_test = evaluate_split(y_all[test_mask], proba, classes, threshold, groups_all[test_mask])
        ci = met_test["auc_ci95"]
        log(f"UJI RESMI ({int(test_mask.sum())} citra, belum pernah dilihat): AUC ganas {met_test['auc_malignant']} "
            f"(95% CI {ci[0]}–{ci[1]}) | akurasi {met_test['accuracy']:.3f} | "
            f"sensitivitas {met_test['malignant_at_threshold']['sensitivity']} | "
            f"spesifisitas {met_test['malignant_at_threshold']['specificity']}")

    # Nilai khas tiap ciri radiologis pada massa jinak vs ganas (hanya dari data latih) -> dipakai untuk
    # menjelaskan mengapa sebuah massa dinilai mirip jinak atau ganas.
    nr = len(RADIO_KEYS)
    reference = reference_stats(X[:, -nr:], y, CLASSES.index("benign"), MAL)
    if reference:
        top = sorted(reference.items(), key=lambda kv: -kv[1]["auc"])[:4]
        log("Ciri radiologis paling membedakan jinak vs ganas: "
            + "; ".join(f"{k} (AUC {v['auc']}, lebih tinggi pada {'ganas' if v['higher_in'] == 'malignant' else 'jinak'})"
                        for k, v in top))
    importance = _group_importance(final, X.shape[1])
    operating = _operating_points(y, oof[:, MAL])

    meta = {
        "engine": "classic",
        "feature_reference": reference,
        "group_importance": importance,
        "operating_points": operating,
        "n_features": int(X.shape[1]),
        "classes": classes,
        "input_type": dataset_info.get("input_type", "full"),
        "context_factor": float(dataset_info.get("context_factor", 1.0)),
        "dataset_source": dataset_info.get("source", "Folder data sendiri"),
        "model_name": best,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "feature_version": FEATURE_VERSION,
        "n_images": int(len(y_all)),
        "n_train": int(len(y)),
        "n_test": int(test_mask.sum()) if test_mask is not None else 0,
        "validation": f"{n_splits}-fold stratified group cross-validation pada data latih",
        "evaluation": "Data uji resmi (split CBIS-DDSM)" if met_test else "Validasi silang berkelompok",
        "metrics": met_test or met_val,
        "metrics_val": met_val,
        "metrics_test": met_test,
        "threshold": threshold,
        "comparison": comparison,
        "train_seconds": round(time.time() - t0, 1),
    }
    joblib.dump({"model": final, "meta": meta}, MODEL_PATH, compress=3)
    if progress:
        progress(1.0)
    log(f"Selesai dalam {meta['train_seconds']} detik.")
    return meta


def _operating_points(y, p_mal) -> list[dict]:
    """Sensitivitas & spesifisitas untuk tiap ambang 0,01–0,99 (dari prediksi validasi silang)."""
    pos = y == MAL
    out = []
    for t in np.round(np.arange(0.01, 1.0, 0.01), 2):
        pred = p_mal >= t
        sens = float((pred & pos).sum() / max(1, pos.sum()))
        spec = float((~pred & ~pos).sum() / max(1, (~pos).sum()))
        out.append({"t": float(t), "sens": round(sens, 4), "spec": round(spec, 4)})
    return out


def _group_importance(model, n_features: int) -> dict:
    """Seberapa besar tiap kelompok fitur dipakai model (Random Forest/GB: impurity; LR: |koefisien|)."""
    clf = model.named_steps["clf"] if hasattr(model, "named_steps") else model
    imp = getattr(clf, "feature_importances_", None)
    if imp is None and hasattr(clf, "coef_"):
        imp = np.abs(np.asarray(clf.coef_)).mean(axis=0)
    if imp is None or len(imp) != n_features:
        return {}
    imp = np.asarray(imp, float)
    imp = imp / (imp.sum() + 1e-12)
    out = {}
    for name, (a, b) in feature_groups().items():
        out[name] = {"label": GROUP_LABELS[name], "share": round(float(imp[a:b].sum()), 4), "n": int(b - a)}
    return out


class ClassicModel:
    engine = "classic"

    def __init__(self, bundle: dict):
        self.model = bundle["model"]
        self.meta = bundle["meta"]

    @classmethod
    def load(cls):
        if not MODEL_PATH.exists():
            return None
        bundle = joblib.load(MODEL_PATH)
        if bundle["meta"].get("feature_version") != FEATURE_VERSION:
            return None
        return cls(bundle)

    def predict_proba(self, img: np.ndarray) -> np.ndarray:
        return self.predict_proba_batch(img[None])[0]

    def predict_proba_batch(self, imgs: np.ndarray) -> np.ndarray:
        X = np.stack([extract_features(im) for im in imgs])
        out = np.zeros((len(imgs), len(CLASSES)))
        out[:, self.model.classes_] = self.model.predict_proba(X)
        return out

    def explain(self, img: np.ndarray, target: int, grid: int = 8) -> np.ndarray:
        """Peta oklusi: tutup jendela yang bergeser, ukur turunnya keyakinan model.

        Diukur dalam log-odds agar tetap peka meski probabilitas mendekati 0 atau 1.
        """
        logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
        base = logit(self.predict_proba(img)[target])
        s = img.shape[0]
        step, win = s // grid, 2 * (s // grid)
        blurred = cv2.GaussianBlur(img, (0, 0), s / 24)  # isi petak dengan jaringan yang dihaluskan
        batch, boxes = [], []
        for y0 in range(0, s - win + 1, step):
            for x0 in range(0, s - win + 1, step):
                occ = img.copy()
                occ[y0:y0 + win, x0:x0 + win] = blurred[y0:y0 + win, x0:x0 + win]
                batch.append(occ); boxes.append((y0, x0))
        drops = base - logit(self.predict_proba_batch(np.stack(batch))[:, target])
        heat = np.zeros((s, s), np.float32)
        count = np.zeros((s, s), np.float32)
        for (y0, x0), d in zip(boxes, drops):
            heat[y0:y0 + win, x0:x0 + win] += max(0.0, float(d))
            count[y0:y0 + win, x0:x0 + win] += 1
        return heat / np.maximum(count, 1)
