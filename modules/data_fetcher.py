import aiohttp
import asyncio
import requests
from newsapi import NewsApiClient
from bs4 import BeautifulSoup
import os
import streamlit as st
import feedparser
from typing import List, Dict, Optional
import json
from datetime import datetime, timedelta
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MultiSourceNewsFetcher:
    """Enhanced news fetcher supporting multiple sources and RSS feeds"""
    
    def __init__(self, news_api_key: str):
        self.news_api_key = news_api_key
        self.newsapi = NewsApiClient(api_key=news_api_key) if news_api_key else None
        self.rss_feeds = {
            'tech': [
                'https://techcrunch.com/feed/',
                'https://feeds.feedburner.com/oreilly/radar',
                'https://www.wired.com/feed/rss'
            ],
            'business': [
                'https://feeds.bloomberg.com/markets/news.rss',
                'https://www.reuters.com/business/feed'
            ],
            'science': [
                'https://feeds.nature.com/nature/rss/current',
                'https://www.sciencedaily.com/rss/all.xml'
            ]
        }

    @st.cache_data(show_spinner=False)
    def get_news_articles(_self, topic: str, num_articles: int = 10, 
                         from_date=None, to_date=None, source_type='all') -> List[Dict]:
        """Fetch articles from multiple sources"""
        articles = []
        
        # NewsAPI articles
        if _self.newsapi and source_type in ['all', 'newsapi']:
            articles.extend(_self._get_newsapi_articles(topic, num_articles, from_date, to_date))
        
        # RSS feed articles
        if source_type in ['all', 'rss']:
            articles.extend(_self._get_rss_articles(topic, num_articles))
        
        # Remove duplicates based on title similarity
        articles = _self._remove_duplicates(articles)
        
        return articles[:num_articles]

    def _get_newsapi_articles(self, topic: str, num_articles: int, 
                             from_date=None, to_date=None) -> List[Dict]:
        """Fetch articles from NewsAPI"""
        try:
            all_articles = self.newsapi.get_everything(
                q=topic,
                language='en',
                sort_by='relevancy',
                page_size=min(num_articles, 100),
                from_param=from_date,
                to=to_date
            )
            
            if all_articles['status'] == 'ok' and len(all_articles['articles']) > 0:
                return [
                    {
                        "title": article['title'],
                        "url": article['url'],
                        "source": article['source']['name'],
                        "published_at": article['publishedAt'],
                        "description": article['description'] or "",
                        "source_type": "NewsAPI"
                    }
                    for article in all_articles['articles']
                    if article['title'] and article['url']
                ]
            return []
        except Exception as e:
            logger.error(f"NewsAPI Error: {e}")
            return []

    def _get_rss_articles(self, topic: str, num_articles: int) -> List[Dict]:
        """Fetch articles from RSS feeds"""
        articles = []
        topic_lower = topic.lower()
        
        # Determine which RSS feeds to use based on topic
        relevant_feeds = []
        for category, feeds in self.rss_feeds.items():
            if any(keyword in topic_lower for keyword in [category, 'ai', 'tech', 'business', 'science']):
                relevant_feeds.extend(feeds)
        
        if not relevant_feeds:
            relevant_feeds = self.rss_feeds['tech']  # Default to tech feeds
        
        for feed_url in relevant_feeds[:3]:  # Limit to 3 feeds to avoid overload
            try:
                feed = feedparser.parse(feed_url)
                for entry in feed.entries[:5]:  # Limit entries per feed
                    if topic_lower in entry.title.lower() or topic_lower in entry.get('summary', '').lower():
                        articles.append({
                            "title": entry.title,
                            "url": entry.link,
                            "source": feed.feed.get('title', 'RSS Feed'),
                            "published_at": entry.get('published', ''),
                            "description": entry.get('summary', ''),
                            "source_type": "RSS"
                        })
            except Exception as e:
                logger.error(f"RSS Feed Error for {feed_url}: {e}")
                continue
        
        return articles

    def _remove_duplicates(self, articles: List[Dict]) -> List[Dict]:
        """Remove duplicate articles based on title similarity"""
        unique_articles = []
        seen_titles = set()
        
        for article in articles:
            title = article['title'].lower().strip()
            # Simple deduplication - in production, you might use more sophisticated methods
            title_words = set(title.split())
            is_duplicate = False
            
            for seen_title in seen_titles:
                seen_words = set(seen_title.split())
                if len(title_words.intersection(seen_words)) / len(title_words.union(seen_words)) > 0.7:
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                unique_articles.append(article)
                seen_titles.add(title)
        
        return unique_articles

async def fetch_with_retry(session: aiohttp.ClientSession, url: str, max_retries: int = 3) -> str:
    """Fetch URL content with retry mechanism"""
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
    }
    
    for attempt in range(max_retries):
        try:
            async with session.get(url, headers=headers, timeout=15) as response:
                if response.status == 200:
                    html = await response.text()
                    soup = BeautifulSoup(html, 'lxml')
                    
                    # Try different content extraction methods
                    content = extract_article_content(soup)
                    return content if content else ""
                
                elif response.status == 429:  # Rate limited
                    wait_time = 2 ** attempt
                    await asyncio.sleep(wait_time)
                    continue
                else:
                    return ""
        except asyncio.TimeoutError:
            if attempt < max_retries - 1:
                await asyncio.sleep(2 ** attempt)
                continue
            return ""
        except Exception as e:
            logger.error(f"Scraping error for {url} (attempt {attempt + 1}): {e}")
            if attempt < max_retries - 1:
                await asyncio.sleep(1)
                continue
            return ""
    
    return ""

def extract_article_content(soup: BeautifulSoup) -> str:
    """Enhanced content extraction with multiple fallback methods"""
    # Method 1: Look for article-specific tags
    content_selectors = [
        'article',
        '[role="article"]',
        '.article-body',
        '.entry-content',
        '.post-content',
        '.content',
        'main'
    ]
    
    for selector in content_selectors:
        elements = soup.select(selector)
        if elements:
            content = elements[0].get_text(separator=' ', strip=True)
            if len(content) > 100:  # Minimum content length
                return content
    
    # Method 2: Extract all paragraphs
    paragraphs = soup.find_all('p')
    if paragraphs:
        content = ' '.join(p.get_text(strip=True) for p in paragraphs)
        if len(content) > 100:
            return content
    
    # Method 3: Fallback to body
    body = soup.find('body')
    if body:
        return body.get_text(separator=' ', strip=True)
    
    return ""

async def scrape_articles_enhanced(articles: List[Dict]) -> Dict[str, Dict]:
    """Enhanced article scraping with better error handling and metadata"""
    connector = aiohttp.TCPConnector(limit=10, limit_per_host=5)
    timeout = aiohttp.ClientTimeout(total=30, connect=10)
    
    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        semaphore = asyncio.Semaphore(5)  # Limit concurrent requests
        
        async def scrape_single(article):
            async with semaphore:
                url = article['url']
                content = await fetch_with_retry(session, url)
                return {
                    'url': url,
                    'content': content,
                    'title': article['title'],
                    'source': article['source'],
                    'description': article.get('description', ''),
                    'published_at': article.get('published_at', ''),
                    'source_type': article.get('source_type', 'Unknown'),
                    'word_count': len(content.split()) if content else 0
                }
        
        tasks = [scrape_single(article) for article in articles]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Filter out exceptions and return successful results
        return {
            result['url']: result for result in results 
            if not isinstance(result, Exception) and result['content']
        }