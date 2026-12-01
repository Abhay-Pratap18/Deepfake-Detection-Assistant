"""
PDF Report Generator — Deepfake Detection Assistant
Generates publication-quality downloadable analysis reports using ReportLab.
Uses the project palette: Powder Blue (#A8C9C8), Racing Orange (#F45B0B), and Charcoal (#1A242B).
"""
from __future__ import annotations

import io
from datetime import datetime
from typing import Any

try:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import (
        HRFlowable,
        KeepTogether,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False


def generate_pdf(record: dict[str, Any]) -> bytes | None:
    """
    Generate a styled PDF report for a completed analysis.
    Returns bytes of the PDF document.
    """
    if not REPORTLAB_AVAILABLE:
        return None

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=0.75 * inch,
        leftMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
    )

    # Color Palette definitions
    powder_blue = colors.HexColor("#A8C9C8")
    powder_blue_tint = colors.HexColor("#EBF3F3")
    racing_orange = colors.HexColor("#F45B0B")
    dark_charcoal = colors.HexColor("#1A242B")
    muted_charcoal = colors.HexColor("#536471")
    light_border = colors.HexColor("#D2E4E3")
    pure_white = colors.white

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=dark_charcoal,
        alignment=TA_LEFT,
    )

    subtitle_style = ParagraphStyle(
        "DocSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=14,
        textColor=racing_orange,
        alignment=TA_LEFT,
    )

    section_heading = ParagraphStyle(
        "SectionHead",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=dark_charcoal,
        spaceBefore=10,
        spaceAfter=4,
    )

    normal_text = ParagraphStyle(
        "NormalText",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13,
        textColor=dark_charcoal,
    )

    muted_text = ParagraphStyle(
        "MutedText",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=11,
        textColor=muted_charcoal,
    )

    disclaimer_style = ParagraphStyle(
        "DisclaimerText",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=12,
        textColor=dark_charcoal,
    )

    story = []

    # 1. Header Banner
    story.append(Paragraph("DEEPFAKE DETECTION ASSISTANT", subtitle_style))
    story.append(Spacer(1, 4))
    story.append(Paragraph("AI Media Forensic Analysis Report", title_style))
    story.append(Spacer(1, 4))
    story.append(
        Paragraph(
            "An AI-based verification system for detecting synthetic and manipulated content.",
            muted_text,
        )
    )
    story.append(Spacer(1, 10))

    # Decorative HR with Racing Orange accent
    story.append(HRFlowable(width="100%", thickness=2.5, color=racing_orange, spaceBefore=0, spaceAfter=14))

    # 2. Executive Summary / Metadata Table
    aid = record.get("id", "N/A")
    itype = str(record.get("type", "Unknown")).upper()
    iname = record.get("input_name", "Untitled")
    pred = record.get("prediction") or "Inconclusive / Pending"
    score = record.get("score")
    score_display = f"{score:.1f}%" if score is not None else "N/A"
    created = record.get("created_at") or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    mready = "Ready (Trained Model)" if record.get("model_ready") else "Heuristic / Setup Pending"

    meta_data = [
        [
            Paragraph("<b>Analysis Reference ID:</b>", normal_text),
            Paragraph(f"<code>{aid}</code>", normal_text),
            Paragraph("<b>Analysis Modality:</b>", normal_text),
            Paragraph(f"<b>{itype} DETECTION</b>", normal_text),
        ],
        [
            Paragraph("<b>Input Target / File:</b>", normal_text),
            Paragraph(str(iname)[:40] + ("..." if len(str(iname)) > 40 else ""), normal_text),
            Paragraph("<b>Date & Time:</b>", normal_text),
            Paragraph(str(created), normal_text),
        ],
        [
            Paragraph("<b>Classification Result:</b>", normal_text),
            Paragraph(f"<b><font color='{racing_orange.hexval()}'>{pred}</font></b>", normal_text),
            Paragraph("<b>Confidence / Probability:</b>", normal_text),
            Paragraph(f"<b>{score_display}</b>", normal_text),
        ],
        [
            Paragraph("<b>Model Status:</b>", normal_text),
            Paragraph(mready, normal_text),
            Paragraph("<b>Verification Engine:</b>", normal_text),
            Paragraph("Local Sandbox Inspection", normal_text),
        ],
    ]

    t_meta = Table(meta_data, colWidths=[1.6 * inch, 2.0 * inch, 1.6 * inch, 1.8 * inch])
    t_meta.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), powder_blue_tint),
            ("BOX", (0, 0), (-1, -1), 1, powder_blue),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, light_border),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ])
    )
    story.append(t_meta)
    story.append(Spacer(1, 14))

    # 3. Processing Details Section
    details = record.get("details") or "No additional diagnostic telemetry recorded."
    story.append(Paragraph("Diagnostic Telemetry & Processing Details", section_heading))
    story.append(HRFlowable(width="100%", thickness=0.8, color=powder_blue, spaceBefore=2, spaceAfter=8))

    details_table_data = [
        [
            Paragraph("<b>Inspection Summary:</b>", normal_text),
            Paragraph(str(details), normal_text),
        ]
    ]

    # Specific modality technical notes
    if itype == "TEXT":
        details_table_data.append([
            Paragraph("<b>Feature Space:</b>", normal_text),
            Paragraph(
                "Linguistic burstiness, type-token ratio (lexical diversity), sentence uniformity, "
                "syntactic regularity, and formal phrasing markers.",
                normal_text,
            ),
        ])
    elif itype == "VIDEO":
        details_table_data.append([
            Paragraph("<b>Vision Pipeline:</b>", normal_text),
            Paragraph(
                "OpenCV video frame sampling, Haar-Cascade frontal facial extraction with margin bounding, "
                "PyTorch EfficientNet-B0 224x224 RGB tensor inference with temporal aggregation.",
                normal_text,
            ),
        ])
    elif itype == "IMAGE":
        details_table_data.append([
            Paragraph("<b>Vision Pipeline:</b>", normal_text),
            Paragraph(
                "Facial region cropping, ImageNet normalization, PyTorch deep neural feature inference.",
                normal_text,
            ),
        ])

    t_details = Table(details_table_data, colWidths=[1.8 * inch, 5.2 * inch])
    t_details.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), pure_white),
            ("BOX", (0, 0), (-1, -1), 0.8, light_border),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, light_border),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ])
    )
    story.append(t_details)
    story.append(Spacer(1, 14))

    # 4. Architecture & Methodology
    story.append(Paragraph("Architecture & Methodology Overview", section_heading))
    story.append(HRFlowable(width="100%", thickness=0.8, color=powder_blue, spaceBefore=2, spaceAfter=8))

    model_desc = {
        "TEXT": (
            "<b>Text AI Detection Engine:</b> Employs computational linguistics analyzing stylistic distribution. "
            "Because large language models generate statistically uniform token distributions, human text characteristically exhibits "
            "higher burstiness and varied sentence lengths. While highly informative, probabilistic text detectors are sensitive "
            "to text length and formal academic writing styles."
        ),
        "VIDEO": (
            "<b>Video Deepfake Classifier:</b> Evaluates video sequences by sampling temporal frames and isolating localized facial "
            "sub-regions where GAN or diffusion artifacts are concentrated. An EfficientNet-B0 backbone fine-tuned for binary classification "
            "(Class 0: Real, Class 1: Fake) with temporal consensus aggregation assesses artifacts across sampled frames."
        ),
        "IMAGE": (
            "<b>Dual-Suite Image Analyzer:</b> Combines full-frame generative AI synthesis detection (evaluating global diffusion "
            "and spectral artifacts) with specialized facial crop analysis (detecting face swaps, blending boundaries, and facial landmark manipulation)."
        ),
    }.get(itype, "Multi-modal AI detection architecture.")

    story.append(Paragraph(model_desc, normal_text))
    story.append(Spacer(1, 14))

    # 5. Ethical Guidelines, Limitations & Legal Disclaimer
    story.append(Paragraph("Forensic Limitations & Legal Disclaimer", section_heading))
    story.append(HRFlowable(width="100%", thickness=0.8, color=powder_blue, spaceBefore=2, spaceAfter=8))

    disclaimer_box_data = [
        [
            Paragraph(
                "<b>CRITICAL NOTICE:</b> This report is generated by an academic, university-level AI research assistant "
                "intended for educational, forensic screening, and diagnostic evaluation purposes only.<br/><br/>"
                "• <b>Probabilistic Nature:</b> Neural networks and statistical classifiers generate estimations based on trained distributions. "
                "False positive and false negative results can occur due to unfamiliar compression, lighting, translation, or unseen generative techniques.<br/>"
                "• <b>Non-Certification:</b> This document does not constitute a certified legal or judicial proof of forgery or authenticity.<br/>"
                "• <b>Due Diligence:</b> Content determinations should never rely exclusively on automated software without independent corroboration.",
                disclaimer_style,
            )
        ]
    ]

    t_disc = Table(disclaimer_box_data, colWidths=[7.0 * inch])
    t_disc.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FDF3EE")),  # Very light orange tint
            ("BOX", (0, 0), (-1, -1), 1.2, racing_orange),
            ("TOPPADDING", (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ])
    )
    story.append(t_disc)
    story.append(Spacer(1, 16))

    # Footer note
    story.append(
        Paragraph(
            f"Generated on {datetime.now().strftime('%Y-%m-%d at %H:%M:%S')} UTC · Deepfake Detection Assistant v2.0 · University Project",
            muted_text,
        )
    )

    doc.build(story)
    return buffer.getvalue()
