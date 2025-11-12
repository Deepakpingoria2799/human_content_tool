"""Analyze writing style and extract metrics."""
from typing import Dict, List
import numpy as np
from textblob import TextBlob
from sentence_transformers import SentenceTransformer
from ..utils.config import Config


class StyleAnalyzer:
    """Extracts writing style metrics and generates embeddings."""
    
    def __init__(self):
        self.embedding_model = SentenceTransformer(Config.EMBEDDING_MODEL)
    
    def calculate_style_metrics(self, text: str) -> Dict:
        """
        Calculate writing style metrics.
        
        Args:
            text: Text content
            
        Returns:
            Dictionary with style metrics
        """
        blob = TextBlob(text)
        sentences = blob.sentences
        
        # Sentence lengths
        sentence_lengths = [len(s.words) for s in sentences if s.words]
        avg_sentence_length = np.mean(sentence_lengths) if sentence_lengths else 0
        
        # Vocabulary diversity (unique words / total words)
        words = blob.words
        unique_words = set(word.lower() for word in words)
        vocabulary_diversity = len(unique_words) / len(words) if words else 0
        
        # Tone polarity
        polarity = blob.sentiment.polarity  # -1 to 1
        subjectivity = blob.sentiment.subjectivity  # 0 to 1
        
        # Word length distribution
        word_lengths = [len(word) for word in words]
        avg_word_length = np.mean(word_lengths) if word_lengths else 0
        
        return {
            "avg_sentence_length": round(avg_sentence_length, 2),
            "vocabulary_diversity": round(vocabulary_diversity, 3),
            "polarity": round(polarity, 3),
            "subjectivity": round(subjectivity, 3),
            "avg_word_length": round(avg_word_length, 2),
            "sentence_count": len(sentences),
            "word_count": len(words)
        }
    
    def generate_embedding(self, text: str) -> np.ndarray:
        """
        Generate embedding for text using sentence transformers.
        
        Args:
            text: Text content
            
        Returns:
            Numpy array embedding
        """
        embedding = self.embedding_model.encode(text, convert_to_numpy=True)
        return embedding
    
    def compute_average_tone_embedding(self, texts: List[str]) -> np.ndarray:
        """
        Compute average tone embedding from multiple texts.
        
        Args:
            texts: List of text contents
            
        Returns:
            Average embedding vector
        """
        embeddings = [self.generate_embedding(text) for text in texts]
        avg_embedding = np.mean(embeddings, axis=0)
        return avg_embedding
    
    def cosine_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        Calculate cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding
            embedding2: Second embedding
            
        Returns:
            Cosine similarity score (0-1)
        """
        dot_product = np.dot(embedding1, embedding2)
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        similarity = dot_product / (norm1 * norm2)
        return float(similarity)
    
    def analyze_blog(self, blog: Dict) -> Dict:
        """
        Complete style analysis for a blog.
        
        Args:
            blog: Blog dictionary with 'content' key
            
        Returns:
            Dictionary with style metrics and embedding
        """
        content = blog.get('content', '')
        
        # Calculate metrics
        metrics = self.calculate_style_metrics(content)
        
        # Generate embedding
        embedding = self.generate_embedding(content)
        
        return {
            **metrics,
            "embedding": embedding.tolist()  # Convert to list for JSON serialization
        }

