"""Perplexity and burstiness evaluation."""
import re
import numpy as np
from typing import Dict, List


class PerplexityEvaluator:
    """Evaluates perplexity and burstiness metrics."""
    
    def __init__(self):
        pass
    
    def calculate_burstiness(self, text: str) -> float:
        """
        Calculate burstiness (sentence length variance).
        Higher burstiness = more natural, human-like writing.
        
        Args:
            text: Text to analyze
            
        Returns:
            Burstiness score
        """
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        if len(sentences) < 2:
            return 0.0
        
        sentence_lengths = [len(s.split()) for s in sentences]
        
        if not sentence_lengths:
            return 0.0
        
        mean_length = np.mean(sentence_lengths)
        std_length = np.std(sentence_lengths)
        
        if mean_length == 0:
            return 0.0
        
        # Burstiness = coefficient of variation
        burstiness = std_length / mean_length
        
        return round(float(burstiness), 3)
    
    def calculate_sentence_variance(self, text: str) -> Dict:
        """
        Calculate sentence length statistics.
        
        Args:
            text: Text to analyze
            
        Returns:
            Dictionary with sentence statistics
        """
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        if not sentences:
            return {
                "mean_length": 0,
                "std_length": 0,
                "min_length": 0,
                "max_length": 0,
                "variance": 0
            }
        
        sentence_lengths = [len(s.split()) for s in sentences]
        
        return {
            "mean_length": round(float(np.mean(sentence_lengths)), 2),
            "std_length": round(float(np.std(sentence_lengths)), 2),
            "min_length": int(np.min(sentence_lengths)),
            "max_length": int(np.max(sentence_lengths)),
            "variance": round(float(np.var(sentence_lengths)), 2)
        }
    
    def evaluate(self, text: str) -> Dict:
        """
        Complete perplexity and burstiness evaluation.
        
        Args:
            text: Text to evaluate
            
        Returns:
            Dictionary with evaluation metrics
        """
        burstiness = self.calculate_burstiness(text)
        sentence_stats = self.calculate_sentence_variance(text)
        
        # Natural writing typically has burstiness > 0.5
        is_natural = burstiness > 0.5
        
        return {
            "burstiness": burstiness,
            "is_natural": is_natural,
            "sentence_stats": sentence_stats,
            "naturalness_score": min(burstiness * 2, 1.0)  # Normalize to 0-1
        }

