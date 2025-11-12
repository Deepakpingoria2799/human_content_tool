"""Tone matching and style verification."""
from typing import List, Dict
import numpy as np
from ..models.tone_embedder import ToneEmbedder
from ..utils.config import Config


class ToneValidator:
    """Validates tone matching between generated and reference content."""
    
    def __init__(self):
        self.tone_embedder = ToneEmbedder()
    
    def validate_tone(self, generated_text: str, reference_embeddings: List[np.ndarray]) -> Dict:
        """
        Validate tone similarity between generated text and references.
        
        Args:
            generated_text: Generated blog content
            reference_embeddings: List of reference tone embeddings
            
        Returns:
            Dictionary with validation results
        """
        if not reference_embeddings:
            return {
                "similarity": 0.0,
                "is_valid": False,
                "message": "No reference embeddings provided"
            }
        
        # Generate embedding for generated text
        generated_embedding = self.tone_embedder.generate_embedding(generated_text)
        
        # Calculate similarities
        similarities = [
            self.tone_embedder.cosine_similarity(generated_embedding, ref_emb)
            for ref_emb in reference_embeddings
        ]
        
        avg_similarity = float(np.mean(similarities))
        max_similarity = float(np.max(similarities))
        min_similarity = float(np.min(similarities))
        
        # Check against threshold
        threshold = Config.TONE_SIMILARITY_THRESHOLD
        is_valid = avg_similarity >= threshold
        
        return {
            "similarity": round(avg_similarity, 3),
            "max_similarity": round(max_similarity, 3),
            "min_similarity": round(min_similarity, 3),
            "threshold": threshold,
            "is_valid": is_valid,
            "message": "Tone matches reference" if is_valid else "Tone does not match reference"
        }
    
    def should_regenerate(self, similarity: float) -> bool:
        """
        Determine if content should be regenerated based on similarity.
        
        Args:
            similarity: Tone similarity score
            
        Returns:
            True if regeneration is needed
        """
        return similarity < Config.TONE_SIMILARITY_THRESHOLD

