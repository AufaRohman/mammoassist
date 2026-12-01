"""Laporan PDF hasil analisis, dengan format menyerupai laporan radiologi."""
from __future__ import annotations

import io
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .config import APP_NAME, APP_VERSION, CLASS_LABELS, CLASSES
from .storage import exam_dir

INK = colors.HexColor("#0f172a")
MUTED = colors.HexColor("#64748b")
LINE = colors.HexColor("#e2e8f0")
BRAND = colors.HexColor("#0e7490")
RISK_COLORS = {"tinggi": "#b91c1c", "tinjau": "#b45309", "rendah": "#047857"}
RISK_TITLES = {"tinggi": "Risiko tinggi", "tinjau": "Perlu ditinjau", "rendah": "Risiko rendah"}


def _pct(x) -> str:
    return f"{float(x) * 100:.1f}%".replace(".", ",")


def build_report(exam: dict, model_meta: dict | None) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=16 * mm,
                            title=f"Laporan {APP_NAME} #{exam['id']}", author=APP_NAME)
    ss = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss["Normal"], fontName="Helvetica", fontSize=9.5, leading=13, textColor=INK)
    small = ParagraphStyle("s", parent=body, fontSize=8, leading=11, textColor=MUTED)
    h1 = ParagraphStyle("h1", parent=body, fontName="Helvetica-Bold", fontSize=15, leading=19)
    h2 = ParagraphStyle("h2", parent=body, fontName="Helvetica-Bold", fontSize=10.5, leading=14,
                        spaceBefore=10, spaceAfter=4, textColor=BRAND)
    story = []

    head = Table([[Paragraph(f"<b>{APP_NAME}</b>", ParagraphStyle("x", parent=body, textColor=colors.white,
                                                                  fontSize=11)),
                   Paragraph("Sistem pendukung keputusan, bukan alat diagnosis",
                             ParagraphStyle("y", parent=small, textColor=colors.white, alignment=2))]],
                 colWidths=[70 * mm, 104 * mm])
    head.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), BRAND), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                              ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                              ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    story += [head, Spacer(1, 8), Paragraph("Laporan Analisis Mamografi Berbantuan AI", h1), Spacer(1, 6)]

    info = [["Kode pasien", exam["patient_code"], "ID pemeriksaan", f"#{exam['id']}"],
            ["Tanggal pemeriksaan", exam["exam_date"], "Laporan dibuat", datetime.now().strftime("%Y-%m-%d %H:%M")],
            ["Nama file", Paragraph(exam.get("filename") or "-", body), "Mesin analisis",
             Paragraph(exam.get("model_name") or exam.get("engine") or "-", body)]]
    t = Table(info, colWidths=[32 * mm, 55 * mm, 30 * mm, 57 * mm])
    t.setStyle(TableStyle([("FONT", (0, 0), (-1, -1), "Helvetica", 9), ("TEXTCOLOR", (0, 0), (0, -1), MUTED),
                           ("TEXTCOLOR", (2, 0), (2, -1), MUTED), ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    story += [t]

    rc = colors.HexColor(RISK_COLORS.get(exam["risk"], "#334155"))
    risk_box = Table([[Paragraph(f"<b>{RISK_TITLES.get(exam['risk'], exam['risk'])}</b> &nbsp; Peluang ganas "
                                 f"{_pct(exam['p_malignant'])} (ambang {_pct(exam['threshold'])})",
                                 ParagraphStyle("r", parent=body, textColor=rc, fontSize=11.5, leading=15)),
                       ], [Paragraph(exam["recommendation"], body)]], colWidths=[174 * mm])
    risk_box.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 1.2, rc), ("LEFTPADDING", (0, 0), (-1, -1), 10),
                                  ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    story += [Paragraph("Ringkasan hasil", h2), risk_box]

    probs = {"normal": exam["p_normal"], "benign": exam["p_benign"], "malignant": exam["p_malignant"]}
    rows = [["Kelas", "Peluang", ""]]
    shown = (model_meta or {}).get("classes") or [c for c in CLASSES if c != "normal" or exam["p_normal"]]
    for c in CLASSES:
        if c not in shown:
            continue
        bar = Table([[""]], colWidths=[max(0.5, 90 * float(probs[c])) * mm], rowHeights=[3.2 * mm])
        bar.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1),
                                  colors.HexColor("#b91c1c" if c == "malignant" else "#0e7490"))]))
        rows.append([CLASS_LABELS[c], _pct(probs[c]), bar])
    pt = Table(rows, colWidths=[45 * mm, 25 * mm, 104 * mm])
    pt.setStyle(TableStyle([("FONT", (0, 0), (-1, -1), "Helvetica", 9.5), ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 9),
                            ("TEXTCOLOR", (0, 0), (-1, 0), MUTED), ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE),
                            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ALIGN", (2, 1), (2, -1), "LEFT")]))
    story += [Paragraph("Peluang per kelas", h2), pt]

    d = exam_dir(exam["id"])
    imgs = []
    roi = (model_meta or {}).get("input_type") == "roi"
    caps = (("original", "Citra asli" + (" (kotak = area yang dianalisis)" if roi else "")),
            ("overlay", ("Area tumor" if roi else "Citra terproses") + " + peta perhatian model"))
    for name, cap in caps:
        p = d / f"{name}.png"
        if p.exists():
            from PIL import Image as PILImage
            w, h = PILImage.open(p).size
            width = 80 * mm
            imgs.append([Image(str(p), width=width, height=min(78 * mm, width * h / w), kind="proportional"),
                         Paragraph(cap, small)])
    if imgs:
        grid = Table([[i[0] for i in imgs], [i[1] for i in imgs]], colWidths=[87 * mm] * len(imgs))
        grid.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        story += [Paragraph("Citra", h2), grid,
                  Paragraph(f"Area perhatian model mencakup {_pct(exam['hotspot'])} dari " + ("area yang dianalisis. " if roi else "jaringan payudara. ") +
                            "Warna merah menunjukkan bagian yang paling memengaruhi keputusan model; ini bukan "
                            "batas tumor yang sebenarnya.", small)]

    # ---- alur pemrosesan 5 tahap + ciri yang membedakan jinak vs ganas
    det = exam.get("details") or {}
    an = det.get("analysis") or {}
    stages = [("original", "1. Akuisisi"), ("step_denoise", "2. Preprocessing"), ("processed", "3. Processing (CLAHE)"),
              ("step_seg" if (d / "step_seg.png").exists() else "step_edges", "4. Analisis (segmentasi)"),
              ("overlay", "5. Hasil")]
    cells = [(p_, cap) for n, cap in stages if (p_ := d / f"{n}.png").exists()]
    if len(cells) >= 3:
        from PIL import Image as PILImage
        w_cell = 174 * mm / len(cells)
        row_img, row_cap = [], []
        for p_, cap in cells:
            iw, ih = PILImage.open(p_).size
            w_img = w_cell - 3 * mm
            row_img.append(Image(str(p_), width=w_img, height=min(40 * mm, w_img * ih / iw), kind="proportional"))
            row_cap.append(Paragraph(cap, small))
        strip = Table([row_img, row_cap], colWidths=[w_cell] * len(cells))
        strip.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        seg = an.get("segmentation") or {}
        pipe = det.get("pipeline") or {}
        story += [Paragraph("Alur pemrosesan citra", h2), strip, Paragraph(
            "Preprocessing: potong area massa, skala abu-abu, median filter 3×3, seragamkan ukuran. "
            "Processing: CLAHE untuk memperjelas kontras. "
            + (f"Analisis: segmentasi {seg.get('method', 'Otsu')} + morfologi (kualitas {seg.get('quality', '-')}), "
               if seg else "Analisis: ")
            + f"ekstraksi {pipe.get('n_features') or '-'} fitur, klasifikasi dengan {exam.get('model_name') or '-'}.", small)]
    rows_f = [r for r in an.get("rows", []) if "auc" in r]
    if rows_f:
        tbl = [["Ciri massa", "Pasien", "Khas jinak", "Khas ganas", "Mirip", "AUC"]]
        for r in rows_f:
            weak = r.get("auc", 0) < 0.55 or r.get("ambiguous")
            tbl.append([Paragraph(r["label"], body), r["value_text"], r["benign_text"], r["malignant_text"],
                        "–" if weak else r["lean"], f"{r['auc']:.2f}".replace(".", ",")])
        ft = Table(tbl, colWidths=[62 * mm, 22 * mm, 24 * mm, 24 * mm, 22 * mm, 20 * mm], repeatRows=1)
        st = [("FONT", (0, 0), (-1, -1), "Helvetica", 8.8), ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8),
              ("TEXTCOLOR", (0, 0), (-1, 0), MUTED), ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE),
              ("ALIGN", (1, 0), (-1, -1), "RIGHT"), ("ALIGN", (4, 0), (4, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]
        for i, r in enumerate(rows_f, 1):
            if not (r.get("auc", 0) < 0.55 or r.get("ambiguous")):
                st.append(("TEXTCOLOR", (4, i), (4, i), colors.HexColor("#b91c1c" if r["lean"] == "ganas" else "#047857")))
        ft.setStyle(TableStyle(st))
        summ = []
        if an.get("toward_malignant"):
            summ.append("mengarah ke ganas: " + ", ".join(x.lower() for x in an["toward_malignant"]))
        if an.get("toward_benign"):
            summ.append("mengarah ke jinak: " + ", ".join(x.lower() for x in an["toward_benign"]))
        story += [Paragraph("Ciri yang membedakan jinak dan ganas", h2),
                  Paragraph(f"Dari {an.get('n_useful', 0)} ciri yang cukup membedakan, {an.get('n_toward_malignant', 0)} "
                            f"lebih mirip massa ganas. " + ("; ".join(summ) + "." if summ else ""), body), Spacer(1, 4), ft,
                  Paragraph("Khas jinak/ganas = median ciri pada massa jinak/ganas di data latih. AUC = daya pembeda ciri "
                            "itu sendirian (0,5 = tidak membedakan).", small)]

    if exam.get("warnings"):
        story += [Paragraph("Catatan kualitas citra", h2)]
        story += [Paragraph("• " + w, body) for w in exam["warnings"]]

    if model_meta:
        m = model_meta.get("metrics", {})
        thr = m.get("malignant_at_threshold", {})
        story += [Paragraph("Informasi model", h2), Paragraph(
            f"{model_meta.get('model_name', '-')}, dilatih {str(model_meta.get('trained_at', '-')).replace('T', ' ')} pada "
            f"{model_meta.get('n_images', '-')} citra. Validasi: {model_meta.get('validation', '-')}. "
            f"AUC kelas ganas {m.get('auc_malignant', '-')}, sensitivitas {thr.get('sensitivity', '-')}, "
            f"spesifisitas {thr.get('specificity', '-')}, NPV {thr.get('npv', '-')} pada ambang yang dipakai.", body)]

    story += [Spacer(1, 10), Paragraph(
        "<b>Penting:</b> Laporan ini dihasilkan oleh model machine learning untuk keperluan penelitian dan "
        "pendukung keputusan. Hasil ini <b>bukan diagnosis</b> dan tidak menggantikan pemeriksaan dokter maupun "
        "pemeriksaan histopatologi (biopsi). Keputusan klinis sepenuhnya berada pada tenaga medis yang berwenang. "
        f"<br/><font color='#64748b'>{APP_NAME} v{APP_VERSION}</font>",
        ParagraphStyle("disc", parent=small, textColor=INK, backColor=colors.HexColor("#f1f5f9"),
                       borderPadding=6, alignment=TA_LEFT))]
    doc.build(story)
    return buf.getvalue()
