"""Tone embedding generation and similarity matching."""
import numpy as np
from typing import List, Dict
from sentence_transformers import SentenceTransformer
from ..utils.config import Config


class ToneEmbedder:
    """Generates embeddings for tone matching."""
    
    def __init__(self):
        self.model = SentenceTransformer(Config.EMBEDDING_MODEL)
    
    def generate_embedding(self, text: str) -> np.ndarray:
        """
        Generate embedding for text.
        
        Args:
            text: Text content
            
        Returns:
            Embedding vector
        """
        return self.model.encode(text, convert_to_numpy=True)
    
    def compute_average_embedding(self, texts: List[str]) -> np.ndarray:
        """
        Compute average embedding from multiple texts.
        
        Args:
            texts: List of text contents
            
        Returns:
            Average embedding vector
        """
        embeddings = [self.generate_embedding(text) for text in texts]
        return np.mean(embeddings, axis=0)
    
    def cosine_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        Calculate cosine similarity between embeddings.
        
        Args:
            embedding1: First embedding
            embedding2: Second embedding
            
        Returns:
            Similarity score (0-1)
        """
        dot_product = np.dot(embedding1, embedding2)
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return float(dot_product / (norm1 * norm2))
    
    def match_tone(self, generated_text: str, reference_embeddings: List[np.ndarray]) -> float:
        """
        Match tone of generated text against reference embeddings.
        
        Args:
            generated_text: Generated blog content
            reference_embeddings: List of reference tone embeddings
            
        Returns:
            Average similarity score
        """
        generated_embedding = self.generate_embedding(generated_text)
        
        similarities = [
            self.cosine_similarity(generated_embedding, ref_emb)
            for ref_emb in reference_embeddings
        ]
        
        return float(np.mean(similarities)) if similarities else 0.0

