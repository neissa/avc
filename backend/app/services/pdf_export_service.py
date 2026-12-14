"""Export PDF clinique structuré (ReportLab) avec coupe clé annotée, tableau morphométrique et synthèse."""

from __future__ import annotations

from datetime import datetime, timezone
import io
import numpy as np
from PIL import Image, ImageDraw
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.services.llm_report_service import CLINICAL_DISCLAIMER


SUBTYPE_RGB: dict[int, tuple[int, int, int]] = {
    1: (239, 68, 68),   # IPH - red
    2: (249, 115, 22),  # IVH - orange
    3: (234, 179, 8),   # SAH - yellow
    4: (168, 85, 247),  # SDH - purple
    5: (6, 182, 212),   # EDH - cyan
    6: (236, 72, 153),  # CMB - pink (microbleed)
    7: (20, 184, 166),  # CSS - teal (cortical siderosis)
    8: (99, 102, 241),  # CHRONIC_SCAR - indigo
    9: (56, 189, 248),  # WMH - sky blue (leukopathy)
}


def _render_key_slice_png(
    slice_arr: np.ndarray,
    mask_arr: np.ndarray | None,
    modality: str,
    ww: float,
    wl: float,
    midline_overlay: dict | None,
) -> io.BytesIO:
    lo = wl - ww / 2.0
    hi = wl + ww / 2.0
    norm = np.clip((slice_arr.astype(np.float32) - lo) / max(1.0, hi - lo), 0.0, 1.0)
    gray = (norm * 255.0).astype(np.uint8)
    rgb = np.stack([gray, gray, gray], axis=-1).astype(np.float32)

    if mask_arr is not None:
        alpha = 0.48
        for lbl_id, col in SUBTYPE_RGB.items():
            m = mask_arr == lbl_id
            if m.any():
                for c in range(3):
                    rgb[m, c] = (1.0 - alpha) * rgb[m, c] + alpha * col[c]

    img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)
    if midline_overlay:
        y_top = float(midline_overlay["y_top"])
        y_bot = float(midline_overlay["y_bottom"])
        ideal_x = float(midline_overlay["ideal_x"])
        shifted_x = float(midline_overlay["shifted_x"])
        # Dashed ideal midline (cyan)
        for y in range(int(y_top), int(y_bot), 6):
            draw.line([(ideal_x, y), (ideal_x, min(y + 3, y_bot))], fill=(56, 189, 248), width=1)
        # Shifted midline (amber)
        if abs(shifted_x - ideal_x) >= 1.0:
            draw.line([(shifted_x, y_top), (shifted_x, y_bot)], fill=(251, 191, 36), width=2)

    img = img.resize((320, 320), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf


def _escape_rl(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\n", "<br/>")
    )


def build_clinical_pdf(
    *,
    case_info: dict,
    analysis: dict,
    report: dict,
    key_slice_arr: np.ndarray | None = None,
    key_mask_arr: np.ndarray | None = None,
) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"NeuroHemo AI — Rapport {case_info['anonymous_code']}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "NHTitle", parent=styles["Heading1"], fontSize=16, textColor=colors.HexColor("#0f172a"), spaceAfter=4
    )
    subtitle_style = ParagraphStyle(
        "NHSub", parent=styles["Normal"], fontSize=9, textColor=colors.HexColor("#475569"), spaceAfter=10
    )
    h2_style = ParagraphStyle(
        "NHH2", parent=styles["Heading2"], fontSize=11.5, textColor=colors.HexColor("#0369a1"), spaceBefore=10, spaceAfter=4
    )
    body_style = ParagraphStyle(
        "NHBody", parent=styles["Normal"], fontSize=9.2, leading=13, textColor=colors.HexColor("#1e293b")
    )
    disclaimer_style = ParagraphStyle(
        "NHDisc",
        parent=styles["Normal"],
        fontSize=7.8,
        leading=10.5,
        textColor=colors.HexColor("#64748b"),
        borderColor=colors.HexColor("#cbd5e1"),
        borderWidth=0.5,
        borderPadding=6,
    )

    story = []
    now_str = datetime.now(timezone.utc).strftime("%d/%m/%Y %H:%M UTC")
    modality_lbl = (
        "Scanner Cérébral (CT)"
        if case_info["modality"] == "CT"
        else f"IRM Cérébrale ({case_info.get('mri_sequence') or 'MR'})"
    )

    story.append(Paragraph("NeuroHemo AI — Compte-Rendu d'Analyse AVC Hémorragique", title_style))
    story.append(
        Paragraph(
            f"Dossier anonymisé : <b>{case_info['anonymous_code']}</b> &nbsp;|&nbsp; "
            f"Modalité : <b>{modality_lbl}</b> &nbsp;|&nbsp; Généré le {now_str}",
            subtitle_style,
        )
    )

    # Patient & Acquisition metadata table
    meta_rows = [
        ["Identifiant anonymisé", case_info["anonymous_code"], "Modalité / Séquence", modality_lbl],
        [
            "Tranche d'âge / Sexe",
            f"{case_info.get('patient_age_band', 'Inconnu')} / {case_info.get('patient_sex', 'O')}",
            "Score de Glasgow (GCS)",
            f"{case_info.get('glasgow_coma_scale', 15)} / 15",
        ],
        [
            "Série DICOM",
            case_info.get("series_description") or "-",
            "Géométrie",
            f"{case_info['num_slices']} coupes ({case_info['slice_thickness_mm']:.1f} mm)",
        ],
        [
            "Moteur IA / Synthèse",
            f"{analysis['engine_mode']} / {report['provider_used']}",
            "Anonymisation PHI",
            "Conforme RGPD / HIPAA (UID remappés)",
        ],
    ]
    meta_tbl = Table(meta_rows, colWidths=[38 * mm, 52 * mm, 38 * mm, 50 * mm])
    meta_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#f1f5f9")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ("PADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(meta_tbl)
    story.append(Spacer(1, 8))

    # Key slice image + Primary quantification side-by-side
    dims = analysis["max_diameters_mm"]
    intensity_line = (
        f"Moy: {analysis['mean_hu']:.1f} HU / Pic: {analysis['max_hu']:.1f} HU"
        if case_info["modality"] == "CT" and analysis.get("mean_hu") is not None
        else (f"Ratio signal lésion/cerveau: {analysis['signal_ratio']:.2f}" if analysis.get("signal_ratio") is not None else "-")
    )
    kpi_rows = [
        ["Paramètre quantitatif", "Mesure"],
        ["Statut détection", "HÉMORRAGIE DÉTECTÉE" if analysis["hemorrhage_detected"] else "NÉGATIF"],
        ["Sous-type principal", f"{analysis['primary_subtype']} ({round(analysis['confidence_score']*100)}%)"],
        ["Localisation", analysis["location_region"]],
        ["Volume exact (3D)", f"{analysis['volume_ml']:.2f} mL"],
        ["Volume ABC/2", f"{analysis['volume_abc2_ml']:.2f} mL"],
        ["Axes A × B × C", f"{dims['a_mm']:.1f} × {dims['b_mm']:.1f} × {dims['c_mm']:.1f} mm"],
        ["Déviation ligne médiane", f"{analysis['midline_shift_mm']:.1f} mm"],
        ["Densité / Signal", intensity_line],
        ["Score ICH (Hemphill)", f"{analysis['ich_score']} / 6 (mort. 30j ≈ {analysis['estimated_30d_mortality_pct']:.0f}%)"],
    ]
    fazekas = analysis.get("fazekas_score")
    if fazekas and fazekas.get("available"):
        kpi_rows.append(
            [
                "Score de Fazekas (FLAIR)",
                f"{fazekas['global_grade']}/3 (PVWMH {fazekas['pvwmh_grade']}/3, DWMH {fazekas['dwmh_grade']}/3, total {fazekas['total_score']}/6)",
            ]
        )
    kpi_tbl = Table(kpi_rows, colWidths=[45 * mm, 63 * mm])
    kpi_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("PADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )

    if key_slice_arr is not None:
        overlay_for_key = analysis.get("midline_overlay", {}).get(str(analysis["key_slice_index"]))
        png_buf = _render_key_slice_png(
            key_slice_arr,
            key_mask_arr,
            case_info["modality"],
            case_info["default_window_width"],
            case_info["default_window_level"],
            overlay_for_key,
        )
        rl_img = RLImage(png_buf, width=62 * mm, height=62 * mm)
        img_caption = Paragraph(
            f"Coupe clé n°{analysis['key_slice_index'] + 1}/{case_info['num_slices']} — Masque IA & ligne médiane",
            ParagraphStyle("Cap", parent=styles["Normal"], fontSize=7.5, alignment=1, textColor=colors.HexColor("#475569")),
        )
        side_tbl = Table([[kpi_tbl, [rl_img, Spacer(1, 2), img_caption]]], colWidths=[110 * mm, 68 * mm])
        side_tbl.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
        story.append(side_tbl)
    else:
        story.append(kpi_tbl)

    # Subtypes table
    story.append(Paragraph("Classification des sous-types d'hémorragie intracrânienne", h2_style))
    st_rows = [["Code", "Sous-type", "Probabilité", "Statut", "Volume (mL)"]]
    for st in analysis["subtypes"]:
        st_rows.append(
            [
                st["code"],
                st["label_fr"],
                f"{round(st['probability'] * 100)} %",
                "Présent" if st["present"] else "Absent",
                f"{st['volume_ml']:.2f} mL",
            ]
        )
    st_tbl = Table(st_rows, colWidths=[18 * mm, 78 * mm, 26 * mm, 26 * mm, 30 * mm])
    st_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0369a1")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("PADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(st_tbl)

    # Chronic / old MRI incidents table (if detected)
    chronic_findings = analysis.get("chronic_findings") or []
    if chronic_findings:
        story.append(Paragraph("Anciens incidents & Séquelles chroniques détectés (IRM)", h2_style))
        cf_rows = [["Type", "Marqueur chronique", "Localisation", "Taille / Vol.", "Coupe"]]
        for cf in chronic_findings:
            cf_rows.append(
                [
                    cf["code"],
                    cf["label_fr"],
                    cf["location_fr"],
                    f"{cf['diameter_mm']:.1f} mm ({cf['volume_ml']:.2f} mL)",
                    f"#{cf['peak_slice_index'] + 1}",
                ]
            )
        cf_tbl = Table(cf_rows, colWidths=[18 * mm, 52 * mm, 54 * mm, 36 * mm, 18 * mm])
        cf_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4f46e5")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 7.8),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(cf_tbl)

    # Clinical synthesis sections
    sections = report["sections"]
    for heading, key in [
        ("1. Technique", "technique"),
        ("2. Résultats radiologiques", "resultats"),
        ("3. Quantification & Morphométrie", "quantification"),
        ("4. Conclusion", "conclusion"),
        ("5. Points de vigilance & Recommandations", "recommandations"),
    ]:
        story.append(Paragraph(heading, h2_style))
        story.append(Paragraph(_escape_rl(sections.get(key, "")), body_style))

    if report.get("clinician_notes", "").strip():
        story.append(Paragraph("Annotations du médecin lecteur", h2_style))
        story.append(Paragraph(_escape_rl(report["clinician_notes"].strip()), body_style))

    story.append(Spacer(1, 10))
    story.append(Paragraph(_escape_rl(CLINICAL_DISCLAIMER), disclaimer_style))

    doc.build(story)
    return buf.getvalue()
