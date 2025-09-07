from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch
from reportlab.graphics.shapes import Drawing
from reportlab.graphics.charts.piecharts import Pie
import markdown
import json
import pandas as pd
from typing import List, Dict, Union
from datetime import datetime
from io import BytesIO
import base64
import numpy as np

class NumpyAwareEncoder(json.JSONEncoder):
    """A JSON encoder that can handle NumPy data types."""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyAwareEncoder, self).default(obj)

class EnhancedExporter:
    """Advanced exporter with multiple formats and visualizations"""
    
    def __init__(self):
        self.styles = getSampleStyleSheet()
        self._create_custom_styles()

    def _create_custom_styles(self):
        """Create custom styles for better formatting"""
        # Title style
        self.styles.add(ParagraphStyle(
            name='CustomTitle',
            parent=self.styles['Title'],
            fontSize=24,
            spaceAfter=30,
            textColor=colors.HexColor("#000080"), # Navy Blue
            alignment=1  # Center alignment
        ))
        
        # Subtitle style
        self.styles.add(ParagraphStyle(
            name='Subtitle',
            parent=self.styles['Heading2'],
            fontSize=16,
            textColor=colors.HexColor("#006400"), # Dark Green
            spaceAfter=12
        ))
        
        # Metadata style
        self.styles.add(ParagraphStyle(
            name='Metadata',
            parent=self.styles['Normal'],
            fontSize=10,
            textColor=colors.grey,
            spaceAfter=6
        ))

        # Article Title Style
        self.styles.add(ParagraphStyle(
            name='ArticleTitle',
            parent=self.styles['Heading3'],
            fontSize=14,
            textColor=colors.HexColor("#4682B4"), # Steel Blue
            spaceBefore=12
        ))

    def export_to_pdf(self, filename: str, articles: List[Dict], topic: str, 
                      include_analytics: bool = True) -> Union[str, bytes]:
        """Export to PDF with enhanced formatting and analytics"""
        buffer = BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=A4, topMargin=inch, bottomMargin=inch)
        elements = []
        
        # Title page
        elements.append(Paragraph("📰 Intelligence Briefing Report", self.styles['CustomTitle']))
        elements.append(Paragraph(f"Topic: {topic}", self.styles['Subtitle']))
        elements.append(Paragraph(f"Generated on: {datetime.now().strftime('%B %d, %Y at %I:%M %p')}", self.styles['Metadata']))
        elements.append(Paragraph(f"Total Articles Analyzed: {len(articles)}", self.styles['Metadata']))
        elements.append(Spacer(1, 30))
        
        # Analytics section
        if include_analytics and articles:
            elements.extend(self._create_analytics_section(articles))
        
        # Articles section
        elements.append(Paragraph("📄 Article Summaries", self.styles['Heading1']))
        elements.append(Spacer(1, 12))
        
        for i, article in enumerate(articles, 1):
            elements.extend(self._create_article_section(article, i))
        
        # Build PDF
        doc.build(elements)
        
        pdf_bytes = buffer.getvalue()
        buffer.close()
        
        # This allows saving to file or returning bytes for download link
        if isinstance(filename, str):
            with open(filename, 'wb') as f:
                f.write(pdf_bytes)
            return filename
        else:
            return pdf_bytes

    def _create_analytics_section(self, articles: List[Dict]) -> List:
        """Create analytics section for PDF"""
        elements = []
        
        elements.append(Paragraph("📊 Analytics Overview", self.styles['Heading1']))
        elements.append(Spacer(1, 12))
        
        # Aggregate data from articles
        sentiment_counts = {}
        total_words = 0
        sources = set()
        topics = {}
        
        for article in articles:
            sentiment = article.get('sentiment', 'Neutral')
            sentiment_counts[sentiment] = sentiment_counts.get(sentiment, 0) + 1
            total_words += article.get('word_count', 0)
            sources.add(article.get('source', 'Unknown'))
            for topic_data in article.get('topics', []):
                topic = topic_data['topic']
                topics[topic] = topics.get(topic, 0) + 1
        
        # Create pie chart for sentiment
        if sentiment_counts:
            elements.append(Paragraph("Sentiment Distribution", self.styles['Heading3']))
            pie = self._create_sentiment_pie_chart(sentiment_counts)
            elements.append(pie)
            elements.append(Spacer(1, 12))
            
        # Create table for key stats
        stats_data = [
            ['Metric', 'Value'],
            ['Total Words Analyzed', f"{total_words:,}"],
            ['Unique Sources', str(len(sources))],
            ['Dominant Topic', max(topics, key=topics.get) if topics else "N/A"]
        ]
        stats_table = self._create_stats_table(stats_data)
        elements.append(stats_table)
        elements.append(Spacer(1, 30))
        
        return elements

    def _create_sentiment_pie_chart(self, sentiment_counts: Dict) -> Drawing:
        """Creates a Pie Chart for sentiment distribution."""
        drawing = Drawing(300, 150)
        data = list(sentiment_counts.values())
        labels = list(sentiment_counts.keys())
        
        pie = Pie()
        pie.x = 65
        pie.y = 10
        pie.width = 130
        pie.height = 130
        pie.data = data
        pie.labels = labels
        pie.sideLabels = True
        pie.slices.strokeWidth = 0.5
        # Custom colors for sentiments
        color_map = {'Positive': colors.green, 'Negative': colors.red, 'Neutral': colors.blue}
        for i, label in enumerate(labels):
            pie.slices[i].fillColor = color_map.get(label, colors.grey)

        drawing.add(pie)
        return drawing

    def _create_stats_table(self, data: List[List]) -> Table:
        """Creates a styled table for statistical data."""
        table = Table(data, colWidths=[2.5 * inch, 2.5 * inch])
        style = TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ])
        table.setStyle(style)
        return table

    def _create_article_section(self, article: Dict, index: int) -> List:
        """Create a formatted section for a single article."""
        elements = []
        
        title = article.get('title', 'No Title')
        source = article.get('source', 'Unknown Source')
        url = article.get('url', '#')
        summary = article.get('summary', 'Summary not available.')
        sentiment = article.get('sentiment', 'N/A')
        topics = ", ".join([t['topic'] for t in article.get('topics', [])[:2]])

        elements.append(Paragraph(f"{index}. {title}", self.styles['ArticleTitle']))
        elements.append(Paragraph(f"<b>Source:</b> {source} | <b>Sentiment:</b> {sentiment} | <b>Topics:</b> {topics}", self.styles['Normal']))
        elements.append(Paragraph(f'<a href="{url}" color="blue">{url}</a>', self.styles['Normal']))
        elements.append(Spacer(1, 6))
        elements.append(Paragraph(summary, self.styles['BodyText']))
        elements.append(Spacer(1, 18))
        
        return elements

    def export_to_excel(self, articles: List[Dict]) -> bytes:
        """Export data to an in-memory Excel file."""
        df = pd.DataFrame(articles)
        # Clean up complex columns for Excel
        for col in ['key_entities', 'topics']:
            if col in df.columns:
                df[col] = df[col].apply(lambda x: json.dumps(x, cls=NumpyAwareEncoder) if isinstance(x, (list, dict)) else x)


        output = BytesIO()
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            df.to_excel(writer, index=False, sheet_name='Analyzed_Articles')
        return output.getvalue()

    def export_to_markdown(self, articles: List[Dict], topic: str) -> str:
        """Export data to a Markdown string."""
        md = [f"# News Analysis Report: {topic}\n\n"]
        for i, article in enumerate(articles, 1):
            md.append(f"## {i}. {article.get('title', 'No Title')}\n")
            md.append(f"**Source:** {article.get('source', 'N/A')} | **Sentiment:** {article.get('sentiment', 'N/A')}\n")
            md.append(f"**Link:** [{article.get('url', '#')}]({article.get('url', '#')})\n\n")
            md.append(f"> {article.get('summary', 'No summary available.')}\n\n---\n")
        return "".join(md)

    def export_to_json(self, articles: List[Dict]) -> str:
        """Export data to a JSON string."""
        return json.dumps(articles, indent=4, cls=NumpyAwareEncoder)
        
    def create_download_link(self, data: Union[str, bytes], filename: str, link_text: str) -> str:
        """Generate a download link for Streamlit."""
        if isinstance(data, str):
            data = data.encode()
        
        b64 = base64.b64encode(data).decode()
        return f'<a href="data:application/octet-stream;base64,{b64}" download="{filename}">{link_text}</a>'