"""
PDF Report Generator using ReportLab
Generates professional evaluation reports with charts and formatting
"""

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, Image, KeepTogether
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT, TA_JUSTIFY
from reportlab.graphics.shapes import Drawing
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.charts.piecharts import Pie
from datetime import datetime
from typing import List, Dict
from io import BytesIO
import os


def create_bar_chart(data: List[tuple], title: str, width=400, height=200):
    """Create a bar chart for scores"""
    drawing = Drawing(width, height)

    chart = VerticalBarChart()
    chart.x = 50
    chart.y = 50
    chart.width = width - 100
    chart.height = height - 100

    # Prepare data
    chart.data = [[score for _, score in data]]
    chart.categoryAxis.categoryNames = [name[:15] + '...' if len(name) > 15 else name for name, _ in data]

    # Styling
    chart.bars[0].fillColor = colors.HexColor('#4472C4')
    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = 10
    chart.valueAxis.valueStep = 2

    # Title
    from reportlab.graphics.shapes import String
    title_string = String(width/2, height-20, title)
    title_string.fontName = 'Helvetica-Bold'
    title_string.fontSize = 12
    title_string.textAnchor = 'middle'

    drawing.add(chart)
    drawing.add(title_string)

    return drawing


def create_pie_chart(data: List[tuple], title: str, width=300, height=200):
    """Create a pie chart for distribution"""
    drawing = Drawing(width, height)

    pie = Pie()
    pie.x = 50
    pie.y = 20
    pie.width = 150
    pie.height = 150

    pie.data = [value for _, value in data]
    pie.labels = [name for name, _ in data]

    # Colors
    pie.slices.strokeWidth = 0.5
    colors_list = [
        colors.HexColor('#4472C4'),
        colors.HexColor('#ED7D31'),
        colors.HexColor('#A5A5A5'),
        colors.HexColor('#FFC000'),
        colors.HexColor('#5B9BD5'),
        colors.HexColor('#70AD47'),
    ]

    for i, color in enumerate(colors_list[:len(data)]):
        pie.slices[i].fillColor = color

    drawing.add(pie)

    # Title
    from reportlab.graphics.shapes import String
    title_string = String(width/2, height-20, title)
    title_string.fontName = 'Helvetica-Bold'
    title_string.fontSize = 11
    title_string.textAnchor = 'middle'
    drawing.add(title_string)

    return drawing


def generate_pdf_report(results: List, timestamp: str, output_path: str = None) -> bytes:
    """
    Generate a professional PDF report for LLM evaluation results.

    Args:
        results: List of JourneyEvaluation objects
        timestamp: Timestamp string for the report
        output_path: Optional path to save the PDF file

    Returns:
        bytes: PDF file as bytes
    """

    # Create PDF buffer
    buffer = BytesIO()

    # Create document
    if output_path:
        doc = SimpleDocTemplate(
            output_path,
            pagesize=letter,
            rightMargin=0.75*inch,
            leftMargin=0.75*inch,
            topMargin=1*inch,
            bottomMargin=0.75*inch
        )
    else:
        doc = SimpleDocTemplate(
            buffer,
            pagesize=letter,
            rightMargin=0.75*inch,
            leftMargin=0.75*inch,
            topMargin=1*inch,
            bottomMargin=0.75*inch
        )

    # Container for PDF elements
    story = []

    # Styles
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        textColor=colors.HexColor('#1F4E78'),
        spaceAfter=30,
        alignment=TA_CENTER,
        fontName='Helvetica-Bold'
    )

    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=16,
        textColor=colors.HexColor('#2E75B6'),
        spaceAfter=12,
        spaceBefore=12,
        fontName='Helvetica-Bold'
    )

    subheading_style = ParagraphStyle(
        'CustomSubHeading',
        parent=styles['Heading3'],
        fontSize=12,
        textColor=colors.HexColor('#4472C4'),
        spaceAfter=6,
        fontName='Helvetica-Bold'
    )

    body_style = ParagraphStyle(
        'CustomBody',
        parent=styles['Normal'],
        fontSize=10,
        spaceAfter=6,
        alignment=TA_LEFT
    )

    # ========================================================================
    # TITLE PAGE
    # ========================================================================

    story.append(Spacer(1, 1.5*inch))
    story.append(Paragraph("SOVA Assessment", title_style))
    story.append(Paragraph("LLM-as-a-Judge Evaluation Report", heading_style))
    story.append(Spacer(1, 0.2*inch))

    # Assessment type box
    assessment_info = f"""
    <b>Assessment Type:</b> SOVA (Systematic Objective Validation Assessment)<br/>
    <b>Evaluation Method:</b> LLM-as-a-Judge + Pairwise Comparisons<br/>
    <b>Report Generated:</b> {datetime.now().strftime('%B %d, %Y at %I:%M %p')}<br/>
    <b>Models Evaluated:</b> {len(results)}
    """
    story.append(Paragraph(assessment_info, body_style))
    story.append(Spacer(1, 0.4*inch))

    # Methodology box
    method_data = [
        ["Evaluation Component", "Weight", "Description"],
        ["LLM-as-a-Judge", "70%", "Combined G-Eval + Custom Metrics"],
        ["  • G-Eval Metrics", "35%", "7 dimensions (CoT reasoning)"],
        ["  • Custom Metrics", "35%", "11 metrics (calibrated prompts)"],
        ["Pairwise Comparisons", "30%", "Head-to-head matchups"],
        ["Total", "100%", ""]
    ]

    method_table = Table(method_data, colWidths=[2.5*inch, 1*inch, 2.5*inch])
    method_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#4472C4')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (0, -1), 'LEFT'),
        ('ALIGN', (1, 0), (1, -1), 'CENTER'),
        ('ALIGN', (2, 0), (2, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('BACKGROUND', (0, -1), (-1, -1), colors.HexColor('#D9E1F2')),
        ('FONTNAME', (0, -1), (-1, -1), 'Helvetica-Bold'),
        ('GRID', (0, 0), (-1, -1), 1, colors.grey),
        ('ROWBACKGROUNDS', (0, 1), (-1, -2), [colors.white, colors.lightgrey]),
        ('LEFTPADDING', (0, 2), (0, 3), 20),  # Indent sub-items
    ]))

    story.append(method_table)
    story.append(PageBreak())

    # ========================================================================
    # EXECUTIVE SUMMARY
    # ========================================================================

    story.append(Paragraph("Executive Summary", heading_style))
    story.append(Spacer(1, 0.2*inch))

    # Sort results
    results_sorted = sorted(results, key=lambda x: x.overall_score, reverse=True)
    scores = [r.overall_score for r in results]

    # Summary statistics
    summary_data = [
        ["Metric", "Value"],
        ["Total Models Evaluated", str(len(results))],
        ["Average Score", f"{sum(scores)/len(scores):.2f}/10"],
        ["Highest Score", f"{max(scores):.2f}/10"],
        ["Lowest Score", f"{min(scores):.2f}/10"],
        ["Score Range", f"{max(scores) - min(scores):.2f} points"],
    ]

    summary_table = Table(summary_data, colWidths=[3*inch, 2*inch])
    summary_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2E75B6')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('BACKGROUND', (0, 1), (-1, -1), colors.white),
        ('GRID', (0, 0), (-1, -1), 1, colors.grey),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.lightgrey]),
    ]))

    story.append(summary_table)
    story.append(Spacer(1, 0.3*inch))

    # Winner highlight
    winner = results_sorted[0]
    winner_name = winner.model_id.split('/')[-1] if '/' in winner.model_id else winner.model_id

    winner_text = f"""
    <b>🏆 Overall Winner:</b> {winner_name}<br/>
    <b>Final Score:</b> {winner.overall_score:.2f}/10<br/>
    <b>Pairwise Win Rate:</b> {winner.pairwise_win_rate*100:.1f}%<br/>
    <b>Recommendation:</b> {winner.deployment_recommendation}
    """

    winner_para = Paragraph(winner_text, body_style)
    story.append(winner_para)

    story.append(Spacer(1, 0.3*inch))

    # Overall scores bar chart
    chart_data = [(r.model_id.split('/')[-1] if '/' in r.model_id else r.model_id, r.overall_score)
                  for r in results_sorted]
    story.append(create_bar_chart(chart_data, "Overall Model Scores", width=500, height=250))

    story.append(PageBreak())

    # ========================================================================
    # DETAILED MODEL RANKINGS
    # ========================================================================

    story.append(Paragraph("Detailed Model Rankings", heading_style))
    story.append(Spacer(1, 0.2*inch))

    for rank, result in enumerate(results_sorted, 1):
        medal = {1: "🥇", 2: "🥈", 3: "🥉"}.get(rank, f"{rank}.")
        model_short = result.model_id.split('/')[-1] if '/' in result.model_id else result.model_id

        # Model header
        model_elements = []

        model_title = f"{medal} Rank {rank}: {model_short}"
        model_elements.append(Paragraph(model_title, subheading_style))
        model_elements.append(Spacer(1, 0.1*inch))

        # Score breakdown table
        score_data = [
            ["Score Component", "Value", "Weight"],
            ["Overall Score", f"{result.overall_score:.2f}/10", "100%"],
            ["LLM-as-a-Judge Score", f"{(result.overall_automated.automated_score * 0.5) + (result.overall_llm_metrics.weighted_score * 0.5):.2f}/10", "70%"],
            ["  - G-Eval Metrics", f"{result.overall_automated.automated_score:.2f}/10", "35%"],
            ["  - Custom Metrics", f"{result.overall_llm_metrics.weighted_score:.2f}/10", "35%"],
            ["Pairwise Performance", f"{result.pairwise_win_rate*10:.2f}/10", "30%"],
            ["Pairwise Record", f"{result.pairwise_wins}W-{result.pairwise_losses}L-{result.pairwise_ties}T", f"{result.pairwise_win_rate*100:.1f}%"],
        ]

        score_table = Table(score_data, colWidths=[3*inch, 1.5*inch, 1*inch])
        score_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#4472C4')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTNAME', (0, 1), (-1, 1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('ALIGN', (1, 0), (-1, -1), 'CENTER'),
            ('ALIGN', (0, 0), (0, -1), 'LEFT'),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.lightgrey]),
            ('LEFTPADDING', (0, 3), (0, 4), 20),  # Indent sub-items
        ]))

        model_elements.append(score_table)
        model_elements.append(Spacer(1, 0.15*inch))

        # G-Eval Metrics
        auto = result.overall_automated
        auto_data = [
            ["G-Eval Metric (LLM Judge)", "Score"],
            ["Response Relevance", f"{auto.response_relevance:.1f}/10"],
            ["Specificity Score", f"{auto.specificity_score:.1f}/10"],
            ["Lexical Diversity", f"{auto.lexical_diversity:.1f}/10"],
            ["Repetition Penalty", f"{auto.repetition_penalty:.1f}/10"],
            ["Conciseness", f"{auto.conciseness_score:.1f}/10"],
            ["Natural Flow", f"{auto.natural_flow_score:.1f}/10"],
            ["Hallucination Check", f"{auto.hallucination_score:.2f}/10"],
        ]

        auto_table = Table(auto_data, colWidths=[3.5*inch, 1.5*inch])
        auto_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#70AD47')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('ALIGN', (1, 0), (-1, -1), 'CENTER'),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.lightgrey]),
        ]))

        model_elements.append(auto_table)
        model_elements.append(Spacer(1, 0.15*inch))

        # Custom Metrics
        llm = result.overall_llm_metrics
        llm_data = [
            ["Custom Metric (LLM Judge)", "Score"],
            ["Context Understanding", f"{llm.contextual_understanding:.1f}/10"],
            ["Instruction Adherence", f"{llm.instruction_adherence:.1f}/10"],
            ["Conversational Naturalness", f"{llm.conversational_naturalness:.1f}/10"],
            ["Empathy & Tone", f"{llm.empathy_tone:.1f}/10"],
            ["Actionability", f"{llm.actionability:.1f}/10"],
            ["Factual Accuracy", f"{llm.factual_accuracy:.1f}/10"],
            ["Robustness", f"{llm.robustness:.1f}/10"],
            ["Controllability", f"{llm.controllability:.1f}/10"],
        ]

        llm_table = Table(llm_data, colWidths=[3.5*inch, 1.5*inch])
        llm_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#ED7D31')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('ALIGN', (1, 0), (-1, -1), 'CENTER'),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.lightgrey]),
        ]))

        model_elements.append(llm_table)
        model_elements.append(Spacer(1, 0.15*inch))

        # Strengths and Weaknesses
        strengths_text = "<b>✅ Top Strengths:</b><br/>" + "<br/>".join(
            [f"  • {s}" for s in result.top_strengths[:3]]
        )
        model_elements.append(Paragraph(strengths_text, body_style))
        model_elements.append(Spacer(1, 0.1*inch))

        weaknesses_text = "<b>⚠️ Top Weaknesses:</b><br/>" + "<br/>".join(
            [f"  • {w}" for w in result.top_weaknesses[:3]]
        )
        model_elements.append(Paragraph(weaknesses_text, body_style))

        # Keep model details together
        story.extend([KeepTogether(model_elements)])

        # Page break after each model except the last
        if rank < len(results_sorted):
            story.append(PageBreak())

    # ========================================================================
    # CONCLUSION
    # ========================================================================

    story.append(PageBreak())
    story.append(Paragraph("Conclusion & Recommendations", heading_style))
    story.append(Spacer(1, 0.2*inch))

    conclusion_text = f"""
    <b>Assessment Summary:</b><br/>
    This SOVA (Systematic Objective Validation Assessment) evaluated {len(results)} models using
    LLM-as-a-Judge methodology combining G-Eval metrics, custom metrics, and pairwise comparisons.<br/><br/>

    <b>Winner:</b> {winner_name} achieved the highest overall score of {winner.overall_score:.2f}/10,
    with a pairwise win rate of {winner.pairwise_win_rate*100:.1f}%.<br/><br/>

    <b>Recommendation:</b> {winner.deployment_recommendation}<br/><br/>

    <b>Methodology Highlights:</b><br/>
    • LLM-as-a-Judge Approach: 70% of final score<br/>
      - G-Eval Metrics (35%): Chain-of-thought evaluation across 7 dimensions<br/>
      - Custom Metrics (35%): Calibrated prompts across 11 metrics<br/>
    • Pairwise Comparisons (30%): Head-to-head matchups for validation<br/><br/>

    <b>Next Steps:</b><br/>
    1. Review detailed G-Eval and custom metrics for each model<br/>
    2. Consider deployment of the winning model<br/>
    3. Investigate specific weaknesses for improvement opportunities<br/>
    4. Run additional evaluations on edge cases if needed
    """

    story.append(Paragraph(conclusion_text, body_style))

    # ========================================================================
    # BUILD PDF
    # ========================================================================

    # Build the PDF
    doc.build(story)

    # Return bytes if no output path
    if not output_path:
        pdf_bytes = buffer.getvalue()
        buffer.close()
        return pdf_bytes
    else:
        return None


if __name__ == "__main__":
    print("PDF Report Generator - ReportLab")
    print("=" * 80)
    print("\nThis module generates professional PDF reports for LLM evaluations.")
    print("\nUsage:")
    print("  from report_generator import generate_pdf_report")
    print("  generate_pdf_report(results, timestamp, output_path='report.pdf')")
    print("\nRequirements:")
    print("  pip install reportlab")
