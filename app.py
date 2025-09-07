import streamlit as st
import os
import asyncio
import plotly.express as px
import pandas as pd
from datetime import datetime, timedelta
from dotenv import load_dotenv
import logging

# Import our enhanced modules
from modules.data_fetcher import MultiSourceNewsFetcher, scrape_articles_enhanced
from modules.summarizer import HuggingFaceSummarizer
from modules.exporter import EnhancedExporter

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

# Configuration
st.set_page_config(
    page_title="🤖 AI Intelligence Briefing Agent",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-container {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .article-card {
        border: 1px solid #ddd;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
        background: #f9f9f9;
    }
    .sentiment-positive { color: #28a745; font-weight: bold; }
    .sentiment-negative { color: #dc3545; font-weight: bold; }
    .sentiment-neutral { color: #6c757d; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

def initialize_session_state():
    """Initialize session state variables"""
    if "articles" not in st.session_state:
        st.session_state.articles = []
    if "processed_articles" not in st.session_state:
        st.session_state.processed_articles = []

@st.cache_resource
def load_summarizer():
    """Load and cache the Hugging Face summarizer"""
    return HuggingFaceSummarizer()

@st.cache_resource
def load_news_fetcher():
    """Load and cache the news fetcher"""
    news_api_key = os.getenv("NEWS_API_KEY")
    return MultiSourceNewsFetcher(news_api_key)

def create_analytics_dashboard(articles):
    """Create analytics dashboard with visualizations"""
    if not articles:
        st.info("No articles to analyze yet.")
        return
    
    df = pd.DataFrame(articles)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Sentiment Distribution")
        sentiment_counts = df['sentiment'].value_counts()
        fig_sentiment = px.pie(
            sentiment_counts,
            values=sentiment_counts.values,
            names=sentiment_counts.index,
            color=sentiment_counts.index,
            color_discrete_map={
                'Positive': '#28a745', 'Negative': '#dc3545', 'Neutral': '#6c757d'
            }
        )
        fig_sentiment.update_layout(height=300)
        st.plotly_chart(fig_sentiment, use_container_width=True)
    
    with col2:
        st.subheader("📰 Source Distribution")
        source_counts = df['source'].value_counts().nlargest(10)
        fig_sources = px.bar(
            source_counts,
            x=source_counts.values,
            y=source_counts.index,
            orientation='h'
        )
        fig_sources.update_layout(height=300, yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig_sources, use_container_width=True)
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Articles", len(df))
    col2.metric("Avg Readability", f"{df['readability_score'].mean():.1f}")
    col3.metric("Avg Word Count", f"{int(df['word_count'].mean())}")
    col4.metric("Unique Sources", df['source'].nunique())

def display_article_card(article, index):
    """Display a single article in card format"""
    with st.container(border=True):
        col1, col2 = st.columns([4, 1])
        with col1:
            st.subheader(f"{index}. {article.get('title', 'Unknown Title')}")
            st.caption(f"Source: {article.get('source', 'Unknown')} | Words: {article.get('word_count', 'N/A')} | Readability: {article.get('readability_score', 'N/A')}")
        
        with col2:
            sentiment = article.get('sentiment', 'Neutral')
            st.markdown(f'<p class="sentiment-{sentiment.lower()}">Sentiment: {sentiment}</p>', unsafe_allow_html=True)
            if article.get('sentiment_score', 0) != 0:
                st.caption(f"Score: {article['sentiment_score']:.3f}")
        
        with st.expander("📝 AI Summary"):
            st.write(article.get('summary', 'No summary available'))
        
        col1, col2 = st.columns(2)
        with col1:
            if article.get('key_entities'):
                entities = [entity['text'] for entity in article['key_entities'][:5]]
                st.caption(f"🏷️ Key Entities: {', '.join(entities)}")
        with col2:
            if article.get('topics'):
                topics = [f"{topic['topic']} ({topic['confidence']:.2f})" for topic in article['topics'][:3]]
                st.caption(f"📂 Topics: {', '.join(topics)}")
        
        if article.get('url'):
            st.markdown(f"[🔗 Read Full Article]({article['url']})", unsafe_allow_html=True)

def main():
    """Main application"""
    initialize_session_state()
    
    try:
        summarizer = load_summarizer()
        news_fetcher = load_news_fetcher()
        exporter = EnhancedExporter()
    except Exception as e:
        st.error(f"Error loading models: {e}")
        st.stop()
    
    st.markdown('<h1 class="main-header">🤖 AI Intelligence Briefing Agent</h1>', unsafe_allow_html=True)
    st.markdown("*Powered by Hugging Face Transformers - Fetch, analyze, and summarize news with advanced AI*")
    
    with st.sidebar:
        st.header("🔧 Configuration")
        topic = st.text_input("🔍 Enter Topic:", value="Artificial Intelligence")
        
        with st.expander("⚙️ Advanced Options"):
            num_articles = st.slider("📊 Number of Articles:", 3, 20, 4)
            source_type = st.selectbox("📰 Source Type:", ["all", "newsapi", "rss"])
            from_date = st.date_input("📅 From Date", datetime.now() - timedelta(days=7))
            to_date = st.date_input("📅 To Date", datetime.now())
        
        with st.expander("🤖 AI Model Settings"):
            model_choice = st.selectbox("🧠 Summarization Model:", summarizer.get_available_models(), index=1)
            summary_length = st.selectbox("📏 Summary Length:", ["short", "medium", "long"], index=1)
            include_entities = st.checkbox("🏷️ Extract Key Entities", value=True)
        
        st.markdown("---")
        generate_btn = st.button("🚀 Generate Intelligence Briefing", type="primary", use_container_width=True)
    
    if generate_btn:
        with st.spinner(f"🔍 Fetching and analyzing articles about '{topic}'..."):
            try:
                progress_bar = st.progress(0, text="Fetching articles...")
                articles = news_fetcher.get_news_articles(topic, num_articles, from_date, to_date, source_type)
                
                if not articles:
                    st.error("No articles found for the given topic and date range.")
                    return
                
                progress_bar.progress(25, text=f"Scraping content from {len(articles)} articles...")
                # --- FIX: Use asyncio.run() to call the async function ---
                scraped_data = asyncio.run(scrape_articles_enhanced(articles))
                
                progress_bar.progress(50, text="Generating AI summaries and analysis...")
                processed_articles = []
                for i, article in enumerate(articles):
                    if article['url'] in scraped_data:
                        scraped_info = scraped_data[article['url']]
                        summary_data = summarizer.generate_summary(
                            scraped_info['content'], model_choice, summary_length, include_entities
                        )
                        processed_articles.append({**article, **summary_data, 'word_count': scraped_info['word_count']})
                    progress_bar.progress(50 + int((i + 1) / len(articles) * 50))

                progress_bar.empty()
                st.session_state.processed_articles = processed_articles
                st.success(f"✅ Successfully analyzed {len(processed_articles)} articles!")
            except Exception as e:
                st.error(f"❌ Error generating briefing: {e}")
                logger.error(f"Error in main processing: {e}", exc_info=True)
    
    if st.session_state.processed_articles:
        tab1, tab2, tab3 = st.tabs(["📰 Articles", "📊 Analytics", "📥 Export"])
        
        with tab1:
            st.subheader(f"Intelligence Briefing: {topic}")
            # Filtering and sorting logic can be added here as before
            for i, article in enumerate(st.session_state.processed_articles, 1):
                display_article_card(article, i)
        
        with tab2:
            st.subheader("Analytics Dashboard")
            create_analytics_dashboard(st.session_state.processed_articles)
        
        with tab3:
            st.subheader("Export Options")
            
            # --- FIX: Rebuilt Export Logic ---
            include_analytics_pdf = st.checkbox("Include Analytics in PDF", value=True)
            
            col1, col2 = st.columns(2)
            with col1:
                # PDF Download
                pdf_bytes = exporter.export_to_pdf(None, st.session_state.processed_articles, topic, include_analytics=include_analytics_pdf)
                pdf_filename = f"briefing_{topic.replace(' ', '_')}.pdf"
                st.download_button("📄 Download as PDF", data=pdf_bytes, file_name=pdf_filename, mime="application/pdf", use_container_width=True)

                # Markdown Download
                md_string = exporter.export_to_markdown(st.session_state.processed_articles, topic)
                md_filename = f"briefing_{topic.replace(' ', '_')}.md"
                st.download_button("📝 Download as Markdown", data=md_string, file_name=md_filename, mime="text/markdown", use_container_width=True)
                
            with col2:
                # Excel Download
                excel_bytes = exporter.export_to_excel(st.session_state.processed_articles)
                excel_filename = f"briefing_{topic.replace(' ', '_')}.xlsx"
                st.download_button("📊 Download as Excel", data=excel_bytes, file_name=excel_filename, mime="application/vnd.ms-excel", use_container_width=True)

                # JSON Download
                json_string = exporter.export_to_json(st.session_state.processed_articles)
                json_filename = f"briefing_{topic.replace(' ', '_')}.json"
                st.download_button("🔧 Download as JSON", data=json_string, file_name=json_filename, mime="application/json", use_container_width=True)

if __name__ == "__main__":
    main()