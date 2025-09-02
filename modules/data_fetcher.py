import aiohttp
import asyncio
import requests
from newsapi import NewsApiClient
from bs4 import BeautifulSoup
import os
import streamlit as st

@st.cache_data(show_spinner=False)
def get_news_articles(topic: str, api_key: str, num_articles: int = 10, from_date=None, to_date=None) -> list:
    try:
        newsapi = NewsApiClient(api_key=api_key)
        all_articles = newsapi.get_everything(
            q=topic,
            language='en',
            sort_by='relevancy',
            page_size=num_articles,
            from_param=from_date,
            to=to_date
        )
        if all_articles['status'] == 'ok' and len(all_articles['articles']) > 0:
            return [
                {
                    "title": article['title'],
                    "url": article['url'],
                    "source": article['source']['name']
                }
                for article in all_articles['articles']
            ]
        else:
            return []
    except Exception as e:
        print(f"NewsAPI Error: {e}")
        return []

async def fetch(session, url):
    headers = {'User-Agent': 'Mozilla/5.0'}
    try:
        async with session.get(url, headers=headers, timeout=10) as response:
            if response.status != 200:
                return ""
            html = await response.text()
            soup = BeautifulSoup(html, 'lxml')
            paragraphs = soup.find_all('p')
            if not paragraphs:
                main_content = soup.find('main') or soup.find('article') or soup.find('body')
                return main_content.get_text(separator=' ', strip=True) if main_content else ""
            return ' '.join(p.get_text() for p in paragraphs)
    except Exception as e:
        print(f"Scraping error for {url}: {e}")
        return ""

async def scrape_articles(urls: list) -> dict:
    async with aiohttp.ClientSession() as session:
        tasks = [fetch(session, url) for url in urls]
        results = await asyncio.gather(*tasks)
    return {url: text for url, text in zip(urls, results)}
