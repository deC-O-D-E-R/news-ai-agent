import streamlit as st
import os, asyncio
from dotenv import load_dotenv
from modules.data_fetcher import get_news_articles, scrape_articles
from modules.summarizer import generate_summary
from modules.exporter import export_to_pdf, export_to_md

load_dotenv()
NEWS_API_KEY = os.getenv("NEWS_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

st.set_page_config(page_title="Intelligent Briefing Agent", layout="wide")

st.title("📰 Intelligent Briefing Agent 🤖")
st.markdown("Fetch, analyze, summarize, and export the latest news intelligently.")

st.sidebar.header("Controls")
topic = st.sidebar.text_input("Enter a topic:", value="Artificial Intelligence")
num_articles = st.sidebar.slider("Number of articles:", 3, 15, 5)
from_date = st.sidebar.date_input("From date")
to_date = st.sidebar.date_input("To date")
model_choice = st.sidebar.selectbox("Choose LLM Model:", ["gpt-3.5-turbo", "gpt-4"])
summary_length = st.sidebar.selectbox("Summary Length:", ["short", "medium", "long"])
generate_btn = st.sidebar.button("Generate Briefing")

if "articles" not in st.session_state:
    st.session_state.articles = []

if generate_btn:
    with st.spinner(f"Fetching and summarizing articles on '{topic}'..."):
        urls_data = get_news_articles(topic, NEWS_API_KEY, num_articles, from_date, to_date)
        urls = [art["url"] for art in urls_data]
        scraped_data = asyncio.run(scrape_articles(urls))

        processed = []
        for art in urls_data:
            summary_data = generate_summary(scraped_data[art["url"]], OPENAI_API_KEY, model_choice, summary_length)
            processed.append({
                "title": art["title"],
                "url": art["url"],
                "source": art["source"],
                "summary": summary_data["summary"],
                "sentiment": summary_data["sentiment"]
            })
        st.session_state.articles = processed
        st.success("Briefing generated!")

if st.session_state.articles:
    for article in st.session_state.articles:
        st.subheader(article['title'])
        st.markdown(f"**Source:** {article['source']} | [Link]({article['url']})")
        st.markdown(f"**Sentiment:** {article['sentiment']}")
        with st.expander("View AI Summary"):
            st.write(article['summary'])
        st.markdown("---")

    if st.button("📥 Export to PDF"):
        export_to_pdf("briefing.pdf", st.session_state.articles, topic)
        st.success("Exported to briefing.pdf")

    if st.button("📥 Export to Markdown"):
        export_to_md("briefing.md", st.session_state.articles, topic)
        st.success("Exported to briefing.md")
