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

