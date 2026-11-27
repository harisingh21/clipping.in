"""ReportLab A4 PDF invoice generator for dynamic pay-per-publish billing."""

from datetime import datetime
import os

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from app.config import INVOICES_DIR, RATE_PER_CLIP_INR


def generate_invoice_pdf(
    invoice_number: str,
    published_clips: list,
    output_dir: str = INVOICES_DIR,
) -> tuple[str, float]:
    """Generate an A4 PDF invoice for published highlight clips and return (pdf_path, total_amount)."""
    os.makedirs(output_dir, exist_ok=True)
    pdf_path = os.path.join(output_dir, f"{invoice_number}.pdf")

    c = canvas.Canvas(pdf_path, pagesize=A4)
    _, height = A4

    # Header
    c.setFont("Helvetica-Bold", 18)
    c.drawString(50, height - 60, "DYNAMIC PAY-PER-PUBLISH INVOICE")

    c.setFont("Helvetica", 11)
    c.drawString(50, height - 85, f"Brand: clipping.in | Invoice Number: {invoice_number}")
    c.drawString(50, height - 102, f"Generated Date: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}")
    c.drawString(50, height - 119, f"Billing Model: Rs. {RATE_PER_CLIP_INR:.2f} INR per Published Highlight Clip")

    # Table Header
    y = height - 160
    c.setFont("Helvetica-Bold", 11)
    c.drawString(50, y, "Clip ID")
    c.drawString(120, y, "File Name")
    c.drawString(360, y, "Duration")
    c.drawString(460, y, "Amount (INR)")
    c.line(50, y - 5, 540, y - 5)

    # Line Items
    c.setFont("Helvetica", 10)
    y -= 25
    total_amount = 0.0

    for clip in published_clips:
        if y < 90:
            c.showPage()
            y = height - 60
            c.setFont("Helvetica", 10)
        dur = round(clip.end_sec - clip.start_sec, 1)
        c.drawString(50, y, f"#{clip.id}")
        c.drawString(120, y, os.path.basename(clip.clip_path))
        c.drawString(360, y, f"{dur}s")
        c.drawString(460, y, f"Rs. {RATE_PER_CLIP_INR:.2f}")
        total_amount += RATE_PER_CLIP_INR
        y -= 20

    # Total
    c.line(50, y - 5, 540, y - 5)
    c.setFont("Helvetica-Bold", 12)
    c.drawString(340, y - 28, f"TOTAL DUE: Rs. {total_amount:.2f}")

    c.save()
    return pdf_path, round(total_amount, 2)
