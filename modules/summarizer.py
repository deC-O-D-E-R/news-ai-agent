import torch
from transformers import (
    AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForSequenceClassification,
    pipeline, BartTokenizer, BartForConditionalGeneration
)
from textblob import TextBlob
import streamlit as st
from typing import Dict, List, Optional
import numpy as np
import logging
import re
from datetime import datetime

logger = logging.getLogger(__name__)

class HuggingFaceSummarizer:
    """Advanced summarizer using multiple Hugging Face models"""
    
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.models = {}
        self.tokenizers = {}
        self.pipelines = {}
        self._load_models()

    @st.cache_resource
    def _load_models(_self):
        """Load and cache models"""
        try:
            # Load summarization models
            _self.models['facebook/bart-large-cnn'] = BartForConditionalGeneration.from_pretrained(
                'facebook/bart-large-cnn'
            ).to(_self.device)
            _self.tokenizers['facebook/bart-large-cnn'] = BartTokenizer.from_pretrained(
                'facebook/bart-large-cnn'
            )
            
            # Alternative summarization model (smaller, faster)
            _self.models['sshleifer/distilbart-cnn-12-6'] = AutoModelForSeq2SeqLM.from_pretrained(
                'sshleifer/distilbart-cnn-12-6'
            ).to(_self.device)
            _self.tokenizers['sshleifer/distilbart-cnn-12-6'] = AutoTokenizer.from_pretrained(
                'sshleifer/distilbart-cnn-12-6'
            )
            
            # Sentiment analysis pipeline
            _self.pipelines['sentiment'] = pipeline(
                "sentiment-analysis",
                model="cardiffnlp/twitter-roberta-base-sentiment-latest",
                device=0 if _self.device == "cuda" else -1
            )
            
            # Topic classification pipeline
            _self.pipelines['classification'] = pipeline(
                "zero-shot-classification",
                model="facebook/bart-large-mnli",
                device=0 if _self.device == "cuda" else -1
            )
            
            # NER pipeline for entity extraction
            _self.pipelines['ner'] = pipeline(
                "ner",
                model="dbmdz/bert-large-cased-finetuned-conll03-english",
                aggregation_strategy="simple",
                device=0 if _self.device == "cuda" else -1
            )
            
            logger.info(f"Models loaded successfully on {_self.device}")
            
        except Exception as e:
            logger.error(f"Error loading models: {e}")
            # Fallback to basic models
            _self.pipelines['sentiment'] = pipeline("sentiment-analysis")
            _self.pipelines['summarization'] = pipeline(
                "summarization", 
                model="sshleifer/distilbart-cnn-6-6"
            )

    def preprocess_text(self, text: str) -> str:
        """Clean and preprocess text for better summarization"""
        if not text:
            return ""
        
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove very short sentences (likely navigation/ads)
        sentences = text.split('.')
        sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
        text = '. '.join(sentences)
        
        return text.strip()

    def generate_summary(self, article_text: str, model_name: str = "facebook/bart-large-cnn",
                        summary_length: str = "medium", include_entities: bool = True) -> Dict:
        """Generate comprehensive summary with multiple AI insights"""
        
        if not article_text:
            return self._empty_result()
        
        article_text = self.preprocess_text(article_text)
        
        if len(article_text.split()) < 50:
            return self._empty_result("Article too short for meaningful analysis")
        
        result = {
            "summary": "",
            "sentiment": "Neutral",
            "sentiment_score": 0.0,
            "key_entities": [],
            "topics": [],
            "readability_score": 0.0,
            "word_count": len(article_text.split()),
            "model_used": model_name,
            "processing_time": 0
        }
        
        start_time = datetime.now()
        
        try:
            # Generate summary
            summary = self._generate_summary_text(article_text, model_name, summary_length)
            result["summary"] = summary
            
            # Analyze sentiment
            sentiment_data = self._analyze_sentiment(summary)
            result.update(sentiment_data)
            
            # Extract entities if requested
            if include_entities:
                result["key_entities"] = self._extract_entities(article_text)
            
            # Classify topics
            result["topics"] = self._classify_topics(summary)
            
            # Calculate readability
            result["readability_score"] = self._calculate_readability(summary)
            
            # Calculate processing time
            result["processing_time"] = (datetime.now() - start_time).total_seconds()
            
        except Exception as e:
            logger.error(f"Error in generate_summary: {e}")
            result["summary"] = f"Error generating summary: {str(e)}"
        
        return result

    def _generate_summary_text(self, text: str, model_name: str, length: str) -> str:
        """Generate summary text using specified model"""
        
        # Determine summary length parameters
        length_configs = {
            "short": {"max_length": 80, "min_length": 30, "chunk_size": 512},
            "medium": {"max_length": 150, "min_length": 80, "chunk_size": 1024},
            "long": {"max_length": 250, "min_length": 150, "chunk_size": 1024}
        }
        
        config = length_configs.get(length, length_configs["medium"])
        
        try:
            if model_name in self.models:
                return self._use_local_model(text, model_name, config)
            else:
                return self._use_pipeline_model(text, config)
        except Exception as e:
            logger.error(f"Error in summarization: {e}")
            return self._fallback_summary(text, config["max_length"])

    def _use_local_model(self, text: str, model_name: str, config: Dict) -> str:
        """Use locally loaded model for summarization"""
        model = self.models[model_name]
        tokenizer = self.tokenizers[model_name]
        
        # Split text into chunks if too long
        chunks = self._split_text_into_chunks(text, config["chunk_size"])
        summaries = []
        
        for chunk in chunks:
            inputs = tokenizer.encode(
                chunk, 
                return_tensors="pt", 
                max_length=config["chunk_size"], 
                truncation=True
            ).to(self.device)
            
            with torch.no_grad():
                summary_ids = model.generate(
                    inputs,
                    max_length=config["max_length"],
                    min_length=config["min_length"],
                    length_penalty=2.0,
                    num_beams=4,
                    early_stopping=True,
                    no_repeat_ngram_size=3
                )
            
            summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
            summaries.append(summary)
        
        # If multiple chunks, combine summaries
        if len(summaries) > 1:
            combined_text = " ".join(summaries)
            return self._generate_final_summary(combined_text, config)
        
        return summaries[0] if summaries else ""

    def _use_pipeline_model(self, text: str, config: Dict) -> str:
        """Use pipeline for summarization"""
        if 'summarization' not in self.pipelines:
            self.pipelines['summarization'] = pipeline("summarization")
        
        summarizer = self.pipelines['summarization']
        
        chunks = self._split_text_into_chunks(text, 1024)
        summaries = []
        
        for chunk in chunks:
            summary = summarizer(
                chunk,
                max_length=config["max_length"],
                min_length=config["min_length"],
                do_sample=False
            )
            summaries.append(summary[0]['summary_text'])
        
        return " ".join(summaries)

    def _split_text_into_chunks(self, text: str, chunk_size: int) -> List[str]:
        """Split text into chunks while preserving sentence boundaries"""
        words = text.split()
        chunks = []
        current_chunk = []
        
        for word in words:
            current_chunk.append(word)
            if len(current_chunk) >= chunk_size:
                # Find the last sentence boundary
                chunk_text = " ".join(current_chunk)
                last_period = chunk_text.rfind('.')
                
                if last_period > chunk_size * 0.7:  # At least 70% of chunk size
                    chunks.append(chunk_text[:last_period + 1])
                    remaining = chunk_text[last_period + 1:].strip()
                    current_chunk = remaining.split() if remaining else []
                else:
                    chunks.append(chunk_text)
                    current_chunk = []
        
        if current_chunk:
            chunks.append(" ".join(current_chunk))
        
        return chunks

    def _analyze_sentiment(self, text: str) -> Dict:
        """Analyze sentiment with detailed scoring"""
        try:
            # Use Hugging Face model
            if 'sentiment' in self.pipelines:
                result = self.pipelines['sentiment'](text)[0]
                
                # Convert to standard format
                label = result['label'].upper()
                score = result['score']
                
                # Map labels to standard format
                if 'POSITIVE' in label or 'POS' in label:
                    sentiment = "Positive"
                    sentiment_score = score
                elif 'NEGATIVE' in label or 'NEG' in label:
                    sentiment = "Negative"
                    sentiment_score = -score
                else:
                    sentiment = "Neutral"
                    sentiment_score = 0.0
                
                return {
                    "sentiment": sentiment,
                    "sentiment_score": round(sentiment_score, 3)
                }
        except Exception as e:
            logger.error(f"Error in sentiment analysis: {e}")
        
        # Fallback to TextBlob
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity
        
        if polarity > 0.1:
            sentiment = "Positive"
        elif polarity < -0.1:
            sentiment = "Negative"
        else:
            sentiment = "Neutral"
        
        return {
            "sentiment": sentiment,
            "sentiment_score": round(polarity, 3)
        }

    def _extract_entities(self, text: str) -> List[Dict]:
        """Extract named entities from text"""
        try:
            if 'ner' in self.pipelines:
                entities = self.pipelines['ner'](text)
                
                # Group and deduplicate entities
                entity_dict = {}
                for entity in entities:
                    entity_text = entity['word']
                    entity_type = entity['entity_group']
                    
                    if entity_text not in entity_dict:
                        entity_dict[entity_text] = {
                            'text': entity_text,
                            'type': entity_type,
                            'confidence': entity['score']
                        }
                    else:
                        # Keep the one with higher confidence
                        if entity['score'] > entity_dict[entity_text]['confidence']:
                            entity_dict[entity_text]['confidence'] = entity['score']
                
                # Return sorted by confidence
                entities_list = list(entity_dict.values())
                entities_list.sort(key=lambda x: x['confidence'], reverse=True)
                
                return entities_list[:10]  # Return top 10 entities
        
        except Exception as e:
            logger.error(f"Error in entity extraction: {e}")
        
        return []

    def _classify_topics(self, text: str) -> List[Dict]:
        """Classify text into topics"""
        candidate_labels = [
            "technology", "business", "politics", "science", "health",
            "sports", "entertainment", "environment", "education", "finance"
        ]
        
        try:
            if 'classification' in self.pipelines:
                result = self.pipelines['classification'](text, candidate_labels)
                
                return [
                    {"topic": label, "confidence": round(score, 3)}
                    for label, score in zip(result['labels'][:3], result['scores'][:3])
                ]
        except Exception as e:
            logger.error(f"Error in topic classification: {e}")
        
        return []

    def _calculate_readability(self, text: str) -> float:
        """Calculate readability score (Flesch Reading Ease approximation)"""
        try:
            blob = TextBlob(text)
            sentences = len(blob.sentences)
            words = len(blob.words)
            
            if sentences == 0 or words == 0:
                return 0.0
            
            # Count syllables (approximation)
            syllables = sum(max(1, len([c for c in word if c.lower() in 'aeiouy'])) 
                          for word in blob.words)
            
            # Flesch Reading Ease formula
            score = 206.835 - (1.015 * words / sentences) - (84.6 * syllables / words)
            return round(max(0, min(100, score)), 1)
        
        except Exception:
            return 0.0

    def _generate_final_summary(self, text: str, config: Dict) -> str:
        """Generate final summary from combined text"""
        try:
            if 'summarization' not in self.pipelines:
                self.pipelines['summarization'] = pipeline("summarization")
            
            result = self.pipelines['summarization'](
                text,
                max_length=config["max_length"],
                min_length=config["min_length"],
                do_sample=False
            )
            
            return result[0]['summary_text']
        except Exception:
            return text[:config["max_length"]] + "..."

    def _fallback_summary(self, text: str, max_length: int) -> str:
        """Generate fallback summary using simple sentence extraction"""
        sentences = text.split('.')
        sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
        
        # Select first few sentences that fit within max_length
        summary = ""
        for sentence in sentences[:5]:
            if len(summary + sentence) < max_length * 4:  # Approximate word count
                summary += sentence + ". "
            else:
                break
        
        return summary.strip()

    def _empty_result(self, message: str = "No content available") -> Dict:
        """Return empty result structure"""
        return {
            "summary": message,
            "sentiment": "Neutral",
            "sentiment_score": 0.0,
            "key_entities": [],
            "topics": [],
            "readability_score": 0.0,
            "word_count": 0,
            "model_used": "None",
            "processing_time": 0
        }

    def get_available_models(self) -> List[str]:
        """Get list of available summarization models"""
        return [
            "facebook/bart-large-cnn",
            "sshleifer/distilbart-cnn-12-6",
            "sshleifer/distilbart-cnn-6-6",
            "google/pegasus-xsum"
        ]