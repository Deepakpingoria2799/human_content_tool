"""Text preprocessing and cleaning utilities."""
import re
import html
from typing import Dict, List, Tuple
from bs4 import BeautifulSoup
from langdetect import detect, LangDetectException


class TextPreprocessor:
    """Handles text cleaning, segmentation, and metadata extraction."""
    
    def __init__(self):
        self.html_cleaner = BeautifulSoup("", "html.parser")
    
    def clean_text(self, text: str) -> str:
        """
        Clean text by removing HTML tags, emojis, and special symbols.
        
        Args:
            text: Raw text input
            
        Returns:
            Cleaned text
        """
        # Remove HTML tags
        text = BeautifulSoup(text, "html.parser").get_text()
        
        # Decode HTML entities
        text = html.unescape(text)
        
        # Remove emojis and special symbols (keep basic punctuation)
        text = re.sub(r'[^\w\s\.\,\!\?\;\:\-\(\)\[\]\"\']', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Strip leading/trailing whitespace
        text = text.strip()
        
        return text
    
    def segment_blog(self, text: str) -> Dict[str, str]:
        """
        Segment blog into intro, body, and conclusion.
        
        Args:
            text: Full blog content
            
        Returns:
            Dictionary with 'intro', 'body', 'conclusion' keys
        """
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        
        if len(paragraphs) == 0:
            return {"intro": "", "body": text, "conclusion": ""}
        
        # First paragraph as intro
        intro = paragraphs[0] if paragraphs else ""
        
        # Last paragraph as conclusion (if more than 1 paragraph)
        if len(paragraphs) > 2:
            conclusion = paragraphs[-1]
            body = '\n\n'.join(paragraphs[1:-1])
        elif len(paragraphs) == 2:
            conclusion = paragraphs[-1]
            body = ""
        else:
            conclusion = ""
            body = ""
        
        return {
            "intro": intro,
            "body": body if body else text,
            "conclusion": conclusion
        }
    
    def extract_metadata(self, text: str) -> Dict[str, any]:
        """
        Extract metadata from text.
        
        Args:
            text: Text content
            
        Returns:
            Dictionary with metadata
        """
        words = text.split()
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        
        avg_sentence_length = len(words) / len(sentences) if sentences else 0
        
        return {
            "word_count": len(words),
            "sentence_count": len(sentences),
            "paragraph_count": len(paragraphs),
            "avg_sentence_length": round(avg_sentence_length, 2),
            "char_count": len(text)
        }
    
    def detect_language(self, text: str) -> str:
        """
        Detect language of text.
        
        Args:
            text: Text content
            
        Returns:
            Language code (e.g., 'en', 'es')
        """
        try:
            return detect(text)
        except LangDetectException:
            return "unknown"
    
    def chunk_text(self, text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
        """
        Chunk text for vector storage with overlapping chunks.
        
        Args:
            text: Text to chunk
            chunk_size: Size of each chunk in words
            overlap: Number of overlapping words between chunks
            
        Returns:
            List of text chunks
        """
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), chunk_size - overlap):
            chunk = ' '.join(words[i:i + chunk_size])
            if chunk.strip():
                chunks.append(chunk)
        
        return chunks
    
    def preprocess_blog(self, text: str, title: str = "", keywords: str = "") -> Dict:
        """
        Complete preprocessing pipeline for a blog.
        
        Args:
            text: Raw blog content
            title: Blog title (optional)
            keywords: Blog keywords (optional)
            
        Returns:
            Dictionary with processed blog data
        """
        # Clean text
        cleaned_text = self.clean_text(text)
        
        # Segment blog
        segments = self.segment_blog(cleaned_text)
        
        # Extract metadata
        metadata = self.extract_metadata(cleaned_text)
        
        # Detect language
        language = self.detect_language(cleaned_text)
        
        # Create chunks for vector storage
        chunks = self.chunk_text(cleaned_text)
        
        return {
            "title": title,
            "keywords": keywords,
            "content": cleaned_text,
            "intro": segments["intro"],
            "body": segments["body"],
            "conclusion": segments["conclusion"],
            "metadata": metadata,
            "language": language,
            "chunks": chunks
        }

