from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
import markdown

def export_to_pdf(filename, articles, topic):
    doc = SimpleDocTemplate(filename)
    styles = getSampleStyleSheet()
    elements = [Paragraph(f"Briefing Report on {topic}", styles['Title']), Spacer(1, 20)]

    for art in articles:
        elements.append(Paragraph(f"<b>{art['title']}</b>", styles['Heading2']))
        elements.append(Paragraph(f"Source: {art['source']} | <a href='{art['url']}'>Link</a>", styles['Normal']))
        elements.append(Paragraph(f"Sentiment: {art['sentiment']}", styles['Normal']))
        elements.append(Paragraph(art['summary'], styles['BodyText']))
        elements.append(Spacer(1, 12))

    doc.build(elements)

def export_to_md(filename, articles, topic):
    with open(filename, "w", encoding="utf-8") as f:
        f.write(f"# Briefing Report on {topic}\n\n")
        for art in articles:
            f.write(f"## {art['title']}\n")
            f.write(f"**Source:** {art['source']} | [Link]({art['url']})\n\n")
            f.write(f"**Sentiment:** {art['sentiment']}\n\n")
            f.write(f"{art['summary']}\n\n---\n")
