"""
Automated Geospatial PDF Audit Report Generator
Generates publication-quality change detection audit reports with KPI tables,
imagery snapshots, activity distributions, and feature inventories using ReportLab.
"""

import os
import cv2
import numpy as np
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

class PDFReportGenerator:
    """
    Generates professional PDF change detection audit certificates.
    """
    @staticmethod
    def generate_report(output_pdf_path: str, metadata: dict, stats: dict, 
                        img_t1: np.ndarray, img_t2: np.ndarray, change_overlay: np.ndarray):
        
        doc = SimpleDocTemplate(
            output_pdf_path,
            pagesize=letter,
            rightMargin=36,
            leftMargin=36,
            topMargin=36,
            bottomMargin=36
        )

        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "DocTitle",
            parent=styles["Heading1"],
            fontSize=20,
            leading=24,
            textColor=colors.HexColor("#0f172a"),
            fontName="Helvetica-Bold"
        )
        subtitle_style = ParagraphStyle(
            "DocSubtitle",
            parent=styles["Normal"],
            fontSize=10,
            leading=14,
            textColor=colors.HexColor("#64748b")
        )
        h2_style = ParagraphStyle(
            "SectionH2",
            parent=styles["Heading2"],
            fontSize=13,
            leading=16,
            textColor=colors.HexColor("#1e293b"),
            fontName="Helvetica-Bold",
            spaceBefore=10,
            spaceAfter=6
        )
        body_style = ParagraphStyle(
            "DocBody",
            parent=styles["Normal"],
            fontSize=9,
            leading=13,
            textColor=colors.HexColor("#334155")
        )
        callout_style = ParagraphStyle(
            "Callout",
            parent=styles["Normal"],
            fontSize=9.5,
            leading=14,
            textColor=colors.HexColor("#0369a1"),
            backColor=colors.HexColor("#f0f9ff"),
            borderColor=colors.HexColor("#0284c7"),
            borderWidth=1,
            borderPadding=8,
            spaceBefore=6,
            spaceAfter=8
        )

        elements = []

        # Header Title
        elements.append(Paragraph("🛰️ SATELLITE HUMAN ACTIVITY CHANGE DETECTION", title_style))
        elements.append(Paragraph(f"Official Geospatial AI Audit Report | AOI: {metadata.get('name', 'Survey Region')}", subtitle_style))
        elements.append(Spacer(1, 10))

        # Metadata Table
        meta_data = [
            [
                Paragraph(f"<b>Survey Area:</b> {metadata.get('name', 'N/A')}", body_style),
                Paragraph(f"<b>Period:</b> {metadata.get('date_t1', '2020')} → {metadata.get('date_t2', '2026')}", body_style)
            ],
            [
                Paragraph(f"<b>Sensor:</b> {metadata.get('sensor', 'Sentinel-2 MSI / Optical')}", body_style),
                Paragraph(f"<b>GSD Resolution:</b> {metadata.get('gsd_meters', 10.0)}m / pixel", body_style)
            ],
            [
                Paragraph(f"<b>AI Engine:</b> Siamese U-Net + Spectral Fusion", body_style),
                Paragraph(f"<b>Overall Confidence:</b> <b>{stats['core_answers']['confidence']['overall_confidence_pct']}%</b>", body_style)
            ]
        ]
        meta_table = Table(meta_data, colWidths=[260, 260])
        meta_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
            ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#cbd5e1")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        elements.append(meta_table)
        elements.append(Spacer(1, 10))

        # Executive Summary Callout
        briefing = stats.get("ai_executive_briefing", "Analysis complete.")
        elements.append(Paragraph(f"<b>AI Executive Assessment:</b><br/>{briefing}", callout_style))
        elements.append(Spacer(1, 8))

        # 4 Core KPI Summary Cards (Table Grid)
        how_much = stats["core_answers"]["how_much"]
        kpi_data = [
            [
                Paragraph(f"<font size='14' color='#2563eb'><b>{how_much['total_changed_km2']} km²</b></font><br/><font size='8' color='#64748b'>Total Changed Area</font>", body_style),
                Paragraph(f"<font size='14' color='#7c3aed'><b>{how_much['new_buildings_count']}</b></font><br/><font size='8' color='#64748b'>New Buildings / Structures</font>", body_style),
                Paragraph(f"<font size='14' color='#d97706'><b>+{how_much['road_network_added_km']} km</b></font><br/><font size='8' color='#64748b'>Road Infrastructure</font>", body_style),
                Paragraph(f"<font size='14' color='#dc2626'><b>{how_much['deforestation_ha']} ha</b></font><br/><font size='8' color='#64748b'>Vegetation Loss</font>", body_style),
                Paragraph(f"<font size='14' color='#16a34a'><b>{stats['core_answers']['confidence']['overall_confidence_pct']}%</b></font><br/><font size='8' color='#64748b'>AI Confidence</font>", body_style),
            ]
        ]
        kpi_table = Table(kpi_data, colWidths=[104, 104, 104, 104, 104])
        kpi_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f1f5f9")),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#94a3b8")),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
            ("TOPPADDING", (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ]))
        elements.append(kpi_table)
        elements.append(Spacer(1, 10))

        # Composite Snapshot Image Generation
        temp_dir = os.path.dirname(output_pdf_path)
        comp_img_path = os.path.join(temp_dir, "temp_pdf_composite.jpg")
        
        # Stitch T1, T2, and Change Overlay horizontally
        h, w = 180, 240
        t1_thumb = cv2.resize(img_t1, (w, h))
        t2_thumb = cv2.resize(img_t2, (w, h))
        over_thumb = cv2.resize(change_overlay, (w, h))
        
        # Add labels on top of thumbnails
        cv2.putText(t1_thumb, "T1 (Past)", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(t2_thumb, "T2 (Present)", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(over_thumb, "AI Change Map", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        composite = np.hstack([t1_thumb, t2_thumb, over_thumb])
        cv2.imwrite(comp_img_path, cv2.cvtColor(composite, cv2.COLOR_RGB2BGR))

        elements.append(Paragraph("<b>Bi-Temporal Satellite Imagery & AI Change Map</b>", h2_style))
        elements.append(RLImage(comp_img_path, width=520, height=130))
        elements.append(Spacer(1, 10))

        # Activity Breakdown Table
        elements.append(Paragraph("<b>Human Activity Classification Inventory</b>", h2_style))
        breakdown_rows = [["Activity Category", "Count", "Area (m²)", "Area (ha)", "% of Change", "Confidence"]]
        for item in stats["core_answers"]["what"]["breakdown"]:
            breakdown_rows.append([
                item["category"],
                str(item["count"]),
                f"{item['area_sqm']:,}",
                f"{item['area_ha']}",
                f"{item['pct_of_change']}%",
                f"{item['confidence_pct']}%"
            ])
            
        breakdown_table = Table(breakdown_rows, colWidths=[170, 50, 80, 70, 75, 75])
        breakdown_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("ALIGN", (1, 0), (-1, -1), "CENTER"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        elements.append(breakdown_table)

        doc.build(elements)
        return output_pdf_path
