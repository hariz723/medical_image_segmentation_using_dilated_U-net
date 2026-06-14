#!/usr/bin/env python3
import os
import argparse
from datetime import datetime
from PIL import Image as PILImage, ImageDraw
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage, KeepTogether
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfgen import canvas

class NumberedCanvas(canvas.Canvas):
    """
    Custom canvas to handle two-pass rendering for accurate total page count
    and consistent clinical header/footer decorations.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pages = []

    def showPage(self):
        self.pages.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        page_count = len(self.pages)
        for page in self.pages:
            self.__dict__.update(page)
            self.draw_page_decorations(page_count)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        
        # Primary Brand Color: Deep Navy (#1e3b8a)
        primary_color = colors.HexColor("#1e3b8a")
        gray_color = colors.HexColor("#9ca3af")
        light_gray = colors.HexColor("#e5e7eb")
        
        # Top Header Accent Line
        self.setStrokeColor(primary_color)
        self.setLineWidth(1.5)
        self.line(54, 732, 558, 732)
        
        # Footer Line
        self.setStrokeColor(light_gray)
        self.setLineWidth(0.5)
        self.line(54, 52, 558, 52)
        
        # Footer text: Disclaimer & Confidentiality
        self.setFont("Helvetica-Bold", 7)
        self.setFillColor(colors.HexColor("#ef4444")) # Accent Red
        self.drawString(54, 40, "CONFIDENTIAL")
        
        self.setFont("Helvetica", 7)
        self.setFillColor(colors.HexColor("#4b5563"))
        disclaimer = "  |  CLINICAL DECISION SUPPORT ONLY. Prepared by MED-QUANT AI. Final diagnosis requires certified medical review."
        self.drawString(110, 40, disclaimer)
        
        # Page numbering
        page_num_str = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(558, 40, page_num_str)
        
        self.restoreState()


def create_simulated_overlay(source_path, save_path, region_type):
    """
    Generates a realistic red semi-translucent segmentation overlay
    on the source scan image using Pillow.
    """
    try:
        img = PILImage.open(source_path).convert("RGBA")
        overlay = PILImage.new("RGBA", img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        
        width, height = img.size
        
        # Draw lesion coordinates modeled from app.js coordinates
        if "fetal" in region_type.lower() or "baby" in region_type.lower():
            # Oval representing fetal head circumference
            cx, cy = width * 0.5, height * 0.5
            rx, ry = width * 0.3, height * 0.22
            draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(239, 68, 68, 90), outline=(239, 68, 68, 180), width=2)
        elif "prostate" in region_type.lower():
            # Concentric localized area in lower center
            cx, cy = width * 0.5, height * 0.6
            r = width * 0.15
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(239, 68, 68, 100), outline=(239, 68, 68, 200), width=2)
        else:
            # Brain Tumor (Default): top-left quadrant region
            cx, cy = width * 0.35, height * 0.40
            r = width * 0.22
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(239, 68, 68, 110), outline=(239, 68, 68, 220), width=2)
            
        combined = PILImage.alpha_composite(img, overlay).convert("RGB")
        combined.save(save_path, "JPEG", quality=90)
        return True
    except Exception as e:
        print(f"Warning: Failed to create overlay image: {e}")
        return False


def generate_txt_report(region, size, severity, recommendation, output_path, dice_score="96.5%", latency="180 ms", threshold="0.50"):
    """
    Generates a structured plain text file version of the medical report.
    """
    txt_path = os.path.splitext(output_path)[0] + ".txt"
    now_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    report_id = f"MQ-{datetime.now().strftime('%Y%m%d')}-092"
    
    content = f"""==================================================
      MED-QUANT CLINICAL DIAGNOSTIC REPORT
==================================================
REPORT ID: {report_id}
GENERATED: {now_str}
--------------------------------------------------
PATIENT INFORMATION
Patient Name: John Doe (Anonymous Scan)
Patient ID: PT-883921-X
Referring Clinician: Dr. Sarah Jenkins, MD
Modality / Scan Type: MRI ({region})
--------------------------------------------------
1. DIAGNOSTIC QUANTIFICATION SUMMARY
Detected Region: {region}
Tumor Size / Damage Area: {size}
Clinical Severity: {severity}
--------------------------------------------------
2. MODEL TELEMETRY & METRICS
Dice Similarity Coefficient: {dice_score}
Confidence Threshold: {threshold}
Inference Latency: {latency}
--------------------------------------------------
3. CLINICAL RECOMMENDATION
{recommendation}
==================================================
"""
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f"Successfully generated TXT report at: {txt_path}")


def generate_pdf_report(region, size, severity, recommendation, output_path, scan_img_path=None, overlay_img_path=None, dice_score="96.5%", latency="180 ms", threshold="0.50"):
    """
    Compiles a beautifully formatted ReportLab PDF containing clinical data and scan images.
    """
    # 1. Setup Document Template
    doc = SimpleDocTemplate(
        output_path,
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=75,
        bottomMargin=75
    )
    
    # 2. Styling Config
    styles = getSampleStyleSheet()
    
    # Custom Palette
    color_navy = colors.HexColor("#0f172a")     # Very dark navy
    color_blue = colors.HexColor("#1e3a8a")     # Royal navy blue
    color_dark_gray = colors.HexColor("#374151") # Text color
    
    # Severity Color Mapping
    severity_lower = severity.lower()
    if "severe" in severity_lower or "critical" in severity_lower:
        badge_bg = colors.HexColor("#fee2e2")
        badge_text = colors.HexColor("#991b1b")
    elif "moderate" in severity_lower or "progression" in severity_lower:
        badge_bg = colors.HexColor("#fef3c7")
        badge_text = colors.HexColor("#92400e")
    else:
        badge_bg = colors.HexColor("#d1fae5")
        badge_text = colors.HexColor("#065f46")
        
    # Typography Styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=20,
        leading=24,
        textColor=color_navy
    )
    
    subtitle_style = ParagraphStyle(
        'DocSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#4b5563")
    )
    
    section_title_style = ParagraphStyle(
        'SectionTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=11,
        leading=14,
        textColor=color_blue,
        spaceAfter=6
    )
    
    body_style = ParagraphStyle(
        'BodyTextDark',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=13,
        textColor=color_dark_gray
    )
    
    body_bold_style = ParagraphStyle(
        'BodyBoldText',
        parent=body_style,
        fontName='Helvetica-Bold'
    )
    
    meta_label_style = ParagraphStyle(
        'MetaLabel',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#6b7280")
    )
    
    meta_val_style = ParagraphStyle(
        'MetaValue',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8,
        leading=11,
        textColor=color_navy
    )

    recommendation_box_style = ParagraphStyle(
        'RecommendationText',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=10,
        leading=14,
        textColor=badge_text
    )

    story = []

    # --- HEADER SECTION (Letterhead) ---
    header_data = [
        [
            Paragraph("MED-QUANT DIAGNOSTIC LABS", title_style),
            Paragraph(f"<b>REPORT ID:</b> MQ-{datetime.now().strftime('%Y%m%d')}-092<br/><b>GENERATED:</b> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", meta_val_style)
        ],
        [
            Paragraph("AI-Powered Clinical Quantification & Segmentation Systems", subtitle_style),
            ""
        ]
    ]
    header_table = Table(header_data, colWidths=[330, 174])
    header_table.setStyle(TableStyle([
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ('ALIGN', (1,0), (1,0), 'RIGHT'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 0),
        ('TOPPADDING', (0,0), (-1,-1), 0),
    ]))
    story.append(header_table)
    story.append(Spacer(1, 15))

    # --- PATIENT AND METADATA GRID ---
    meta_data = [
        [
            Paragraph("PATIENT INFORMATION", meta_label_style), "",
            Paragraph("ANALYSIS METADATA", meta_label_style), ""
        ],
        [
            Paragraph("Patient Name:", body_style), Paragraph("John Doe (Anonymous Scan)", body_bold_style),
            Paragraph("Software Engine:", body_style), Paragraph("MED-QUANT Segmenter v1.2", body_bold_style)
        ],
        [
            Paragraph("Patient ID:", body_style), Paragraph("PT-883921-X", body_bold_style),
            Paragraph("Neural Architecture:", body_style), Paragraph("Dilated 1-to-Many U-Net", body_bold_style)
        ],
        [
            Paragraph("Referring Clinician:", body_style), Paragraph("Dr. Sarah Jenkins, MD", body_bold_style),
            Paragraph("Modality / Scan Type:", body_style), Paragraph(f"MRI ({region})", body_bold_style)
        ]
    ]
    
    meta_table = Table(meta_data, colWidths=[90, 160, 110, 144])
    meta_table.setStyle(TableStyle([
        ('LINEBELOW', (0,0), (1,0), 1, colors.HexColor("#1e3a8a")),
        ('LINEBELOW', (2,0), (3,0), 1, colors.HexColor("#1e3a8a")),
        ('BOTTOMPADDING', (0,0), (-1,0), 4),
        ('TOPPADDING', (0,1), (-1,-1), 3),
        ('BOTTOMPADDING', (0,1), (-1,-1), 3),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#f8fafc")),
        ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor("#e2e8f0")),
        ('INNERGRID', (0,0), (-1,-1), 0.25, colors.HexColor("#f1f5f9")),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 15))

    # --- SECTION 1: SCAN ANALYSIS RESULTS ---
    story.append(Paragraph("1. DIAGNOSTIC QUANTIFICATION SUMMARY", section_title_style))
    
    # Textual description
    narrative_text = (
        f"The AI Segmentation engine was executed successfully on the submitted scan. "
        f"The system detected a localized lesion zone in the target anatomical region. "
        f"Calculated parameters indicate an estimated physical lesion area of <b>{size}</b>. "
        f"Model telemetry demonstrates excellent overlap correlation, with a Dice Similarity Coefficient of <b>{dice_score}</b>."
    )
    story.append(Paragraph(narrative_text, body_style))
    story.append(Spacer(1, 8))

    # Findings Table
    severity_paragraph = Paragraph(f"<font color='{badge_text.hexval()}'><b>{severity.upper()}</b></font>", body_bold_style)
    
    findings_data = [
        [Paragraph("QUANTIFIED PARAMETER", meta_label_style), Paragraph("VALUE / ESTIMATE", meta_label_style), Paragraph("CLINICAL SIGNIFICANCE", meta_label_style)],
        [Paragraph("Target Scan Region", body_style), Paragraph(region, body_bold_style), Paragraph("Detected anatomical region of interest.", body_style)],
        [Paragraph("Segmented Lesion Area", body_style), Paragraph(size, body_bold_style), Paragraph("Physical area of segmented abnormal tissue.", body_style)],
        [Paragraph("Clinical Severity", body_style), severity_paragraph, Paragraph("Severity classification based on lesion size ratio.", body_style)]
    ]
    
    findings_table = Table(findings_data, colWidths=[140, 120, 244])
    findings_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#f1f5f9")),
        ('LINEBELOW', (0,0), (-1,0), 1, colors.HexColor("#cbd5e1")),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#e2e8f0")),
        ('TOPPADDING', (0,0), (-1,-1), 5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ]))
    story.append(findings_table)
    story.append(Spacer(1, 15))

    # --- SECTION 2: IMAGES VISUALIZATION ---
    story.append(Paragraph("2. ANATOMICAL SEGMENTATION MAPS", section_title_style))
    
    # Process images if paths are provided or defaults can be located
    temp_files = []
    
    # Check scan image
    if scan_img_path is None or not os.path.exists(scan_img_path):
        # Look in default input paths
        possible_defaults = [
            "input/medical_scan_mockup.jpg",
            "/home/hari/projects/medical_image_segmentation_using_dilated_U-net/input/medical_scan_mockup.jpg"
        ]
        for p in possible_defaults:
            if os.path.exists(p):
                scan_img_path = p
                break
                
    # If we have a scan image, we can build the side-by-side view
    image_table = None
    if scan_img_path and os.path.exists(scan_img_path):
        # Determine overlay path
        if overlay_img_path is None or not os.path.exists(overlay_img_path):
            overlay_img_path = "temp_overlay_report.jpg"
            created = create_simulated_overlay(scan_img_path, overlay_img_path, region)
            if created:
                temp_files.append(overlay_img_path)
            else:
                overlay_img_path = scan_img_path # Fallback to same image
                
        # Resize images to fit ReportLab flowable beautifully (approx 210x210 pt)
        try:
            rl_img_src = RLImage(scan_img_path, width=210, height=210)
            rl_img_ovr = RLImage(overlay_img_path, width=210, height=210)
            
            img_grid = [
                [rl_img_src, rl_img_ovr],
                [Paragraph("<b>[A] Source Diagnostic Scan</b>", body_style), Paragraph("<b>[B] Segmented Lesion Overlay (Red)</b>", body_style)]
            ]
            
            image_table = Table(img_grid, colWidths=[250, 254])
            image_table.setStyle(TableStyle([
                ('ALIGN', (0,0), (-1,-1), 'CENTER'),
                ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
                ('TOPPADDING', (0,0), (-1,-1), 4),
                ('BOTTOMPADDING', (0,0), (-1,-1), 4),
                ('BOX', (0,0), (0,0), 1, colors.HexColor("#e2e8f0")),
                ('BOX', (1,0), (1,0), 1, colors.HexColor("#e2e8f0")),
            ]))
        except Exception as img_err:
            image_table = Paragraph(f"<i>Image rendering error: {img_err}</i>", body_style)
    else:
        image_table = Paragraph("<i>No diagnostic scans were available or uploaded for visual inclusion.</i>", body_style)
        
    story.append(image_table)
    story.append(Spacer(1, 15))

    # --- SECTION 3: CLINICAL RECOMMENDATION ---
    story.append(Paragraph("3. CLINICAL RECOMMENDATION & DECISION SUPPORT", section_title_style))
    
    rec_text = (
        f"<b>PRIMARY RECOMMENDATION:</b><br/>"
        f"{recommendation}"
    )
    
    rec_box_data = [[Paragraph(rec_text, recommendation_box_style)]]
    rec_box_table = Table(rec_box_data, colWidths=[504])
    rec_box_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), badge_bg),
        ('BOX', (0,0), (-1,-1), 1.5, badge_text),
        ('TOPPADDING', (0,0), (-1,-1), 10),
        ('BOTTOMPADDING', (0,0), (-1,-1), 10),
        ('LEFTPADDING', (0,0), (-1,-1), 12),
        ('RIGHTPADDING', (0,0), (-1,-1), 12),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ]))
    
    story.append(rec_box_table)
    story.append(Spacer(1, 15))

    # --- SECTION 4: TELEMETRY & SIGN OFF ---
    telemetry_data = [
        [
            Paragraph(f"<b>MODEL TELEMETRY:</b> Latency: {latency} | Conf. Threshold: {threshold} | Dice Similarity: {dice_score}", meta_val_style),
            Paragraph("Reviewed By: ____________________________________", meta_val_style)
        ],
        [
            Paragraph("Report generated dynamically on server request.", meta_val_style),
            Paragraph("Authorized Signature & Date / Stamp", meta_val_style)
        ]
    ]
    telemetry_table = Table(telemetry_data, colWidths=[250, 254])
    telemetry_table.setStyle(TableStyle([
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ('ALIGN', (1,0), (1,-1), 'RIGHT'),
        ('TOPPADDING', (0,0), (-1,-1), 2),
        ('BOTTOMPADDING', (0,0), (-1,-1), 2),
    ]))
    
    # Group the recommendation and telemetry block together to prevent breaks
    story.append(KeepTogether(telemetry_table))

    # Build the document
    doc.build(story, canvasmaker=NumberedCanvas)
    
    # Cleanup temp files
    for temp in temp_files:
        try:
            if os.path.exists(temp):
                os.remove(temp)
        except Exception:
            pass
            
    print(f"Successfully generated PDF report at: {output_path}")
    
    # Generate companion TXT report next to the PDF
    generate_txt_report(
        region=region,
        size=size,
        severity=severity,
        recommendation=recommendation,
        output_path=output_path,
        dice_score=dice_score,
        latency=latency,
        threshold=threshold
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate clinical medical reports in PDF format.")
    parser.add_argument("--region", default="Brain Tumor", help="Target anatomical region scanned.")
    parser.add_argument("--size", default="18.5 cm²", help="Size of the detected region/tumor.")
    parser.add_argument("--severity", default="Moderate", help="Severity level of the condition.")
    parser.add_argument("--recommendation", default="Consult Neurologist for further evaluation.", help="Clinical recommendation.")
    parser.add_argument("--scan_img", default=None, help="Path to the source scan image.")
    parser.add_argument("--overlay_img", default=None, help="Path to the segmented overlay image.")
    parser.add_argument("--output", default="medical_report.pdf", help="Output PDF file path.")
    parser.add_argument("--dice", default="96.54%", help="Dice similarity coefficient.")
    parser.add_argument("--latency", default="180 ms", help="Model run-time latency.")
    parser.add_argument("--threshold", default="0.50", help="Binarization confidence threshold.")
    
    args = parser.parse_args()
    
    generate_pdf_report(
        region=args.region,
        size=args.size,
        severity=args.severity,
        recommendation=args.recommendation,
        output_path=args.output,
        scan_img_path=args.scan_img,
        overlay_img_path=args.overlay_img,
        dice_score=args.dice,
        latency=args.latency,
        threshold=args.threshold
    )
