"""AI detection scoring using RoBERTa-based model."""
import re
from typing import Dict, Optional
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import numpy as np


class AIDetector:
    """Detects AI-generated content using RoBERTa-based model."""
    
    def __init__(self, model_name: str = "roberta-base"):
        """
        Initialize RoBERTa-based AI detector.
        
        Args:
            model_name: HuggingFace model name (default: roberta-base)
                       Can use "roberta-base" or specialized models like
                       "microsoft/DialoGPT-medium" or custom fine-tuned models
        """
        self.model_name = model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = None
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load RoBERTa model and tokenizer."""
        try:
            # Use RoBERTa for feature extraction and combine with heuristics
            # This approach uses RoBERTa embeddings to get text features
            # and combines them with heuristic analysis for better accuracy
            from transformers import RobertaModel, RobertaTokenizer
            
            try:
                self.tokenizer = RobertaTokenizer.from_pretrained("roberta-base")
                # Use base model for embeddings, not classification
                # We'll extract embeddings and use them with heuristics
                self.model = RobertaModel.from_pretrained("roberta-base")
                self.model.to(self.device)
                self.model.eval()
                print("RoBERTa model loaded successfully")
            except Exception as e:
                print(f"Warning: Could not load RoBERTa model: {e}")
                print("Falling back to heuristic-based detection")
                self.model = None
                self.tokenizer = None
        except Exception as e:
            print(f"Error loading model: {e}")
            self.model = None
            self.tokenizer = None
    
    def _detect_with_roberta(self, text: str) -> Dict:
        """
        Detect AI content using RoBERTa embeddings combined with heuristics.
        
        Args:
            text: Text to analyze
            
        Returns:
            Dictionary with detection scores
        """
        # Get heuristic scores first
        heuristic_scores = self._detect_with_heuristics(text)
        
        if not self.model or not self.tokenizer:
            # Return heuristic scores if model not loaded
            return heuristic_scores
        
        try:
            # Split text into chunks if too long (RoBERTa has 512 token limit)
            max_length = 512
            chunks = []
            words = text.split()
            
            # Split into chunks of approximately 400 words each
            chunk_size = 400
            for i in range(0, len(words), chunk_size):
                chunk = " ".join(words[i:i+chunk_size])
                chunks.append(chunk)
            
            if not chunks:
                return heuristic_scores
            
            # Get embeddings for each chunk
            all_embeddings = []
            for chunk in chunks:
                inputs = self.tokenizer(
                    chunk,
                    return_tensors="pt",
                    truncation=True,
                    max_length=max_length,
                    padding=True
                ).to(self.device)
                
                with torch.no_grad():
                    outputs = self.model(**inputs)
                    # Use [CLS] token embedding (first token)
                    embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                    all_embeddings.append(embeddings[0])
            
            # Calculate variance in embeddings (AI text tends to have lower variance)
            if len(all_embeddings) > 1:
                embeddings_array = np.array(all_embeddings)
                variance = np.var(embeddings_array, axis=0).mean()
                
                # Normalize variance to 0-1 scale (lower variance = more AI-like)
                # This is a heuristic - AI text tends to be more uniform
                variance_score = min(1.0, max(0.0, 1.0 - (variance / 10.0)))
            else:
                variance_score = 0.5
            
            # Combine RoBERTa-based score with heuristic scores
            # Weight: 60% RoBERTa variance, 40% heuristics
            roberta_ai_score = variance_score
            heuristic_ai_score = heuristic_scores["ai_score"]
            
            # Weighted combination
            combined_ai_score = (roberta_ai_score * 0.6 + heuristic_ai_score * 0.4)
            combined_ai_score = max(0.0, min(1.0, combined_ai_score))
            combined_human_score = 1 - combined_ai_score
            
            # Convert to percentages
            ai_score_percent = round(combined_ai_score * 100, 2)
            human_score_percent = round(combined_human_score * 100, 2)
            
            return {
                "ai_score": round(combined_ai_score, 4),  # 0-1 scale for backward compatibility
                "ai_score_percent": ai_score_percent,  # 0-100 scale
                "human_score": round(combined_human_score, 4),  # 0-1 scale
                "human_score_percent": human_score_percent,  # 0-100 scale
                "is_likely_ai": combined_ai_score > 0.5,
                "model": "roberta-base+heuristics",
                "roberta_score": round(roberta_ai_score, 4),
                "heuristic_score": round(heuristic_ai_score, 4)
            }
        except Exception as e:
            print(f"Error in RoBERTa detection: {e}")
            # Fallback to heuristics
            return heuristic_scores
    
    def _detect_with_heuristics(self, text: str) -> Dict:
        """
        Fallback heuristic-based detection method.
        
        Args:
            text: Text to analyze
            
        Returns:
            Dictionary with detection scores
        """
        from collections import Counter
        import math
        
        words = text.lower().split()
        if len(words) < 2:
            return {
                "ai_score": 0.0,
                "ai_score_percent": 0.0,
                "human_score": 1.0,
                "human_score_percent": 100.0,
                "is_likely_ai": False,
                "model": "heuristic"
            }
        
        # Calculate bigram probabilities
        bigrams = [(words[i], words[i+1]) for i in range(len(words)-1)]
        bigram_counts = Counter(bigrams)
        total_bigrams = len(bigrams)
        
        # Calculate entropy
        entropy = 0.0
        for count in bigram_counts.values():
            prob = count / total_bigrams
            if prob > 0:
                entropy -= prob * math.log2(prob)
        
        # Analyze repetition
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        repetition_score = 0.0
        if len(sentences) >= 2:
            sentence_starts = [s.split()[0:3] for s in sentences if s.split()]
            start_counts = Counter(tuple(s) for s in sentence_starts)
            total = len(sentence_starts)
            repeated = sum(1 for count in start_counts.values() if count > 1)
            repetition_score = repeated / total if total > 0 else 0.0
        
        # Vocabulary diversity
        unique_words = set(words)
        diversity = len(unique_words) / len(words) if words else 0.0
        diversity_score = 1 - diversity if diversity < 0.5 else diversity * 0.5
        
        # Normalize entropy
        max_entropy = math.log2(len(set(bigrams))) if bigrams else 1.0
        perplexity_score = 1 - (entropy / max_entropy) if max_entropy > 0 else 0.5
        
        # Weighted average
        ai_prob = (perplexity_score * 0.4 + repetition_score * 0.3 + diversity_score * 0.3)
        ai_prob = max(0.0, min(1.0, ai_prob))  # Clamp to [0, 1]
        human_prob = 1 - ai_prob
        
        # Convert to percentages
        ai_score_percent = round(ai_prob * 100, 2)
        human_score_percent = round(human_prob * 100, 2)
        
        return {
            "ai_score": round(ai_prob, 4),
            "ai_score_percent": ai_score_percent,
            "human_score": round(human_prob, 4),
            "human_score_percent": human_score_percent,
            "is_likely_ai": ai_prob > 0.5,
            "model": "heuristic"
        }
    
    def detect(self, text: str) -> Dict:
        """
        Detect AI-generated content using RoBERTa model.
        
        Args:
            text: Text to analyze
            
        Returns:
            Dictionary with AI detection scores:
            - ai_score: 0-1 scale (for backward compatibility)
            - ai_score_percent: 0-100 scale (percentage)
            - human_score: 0-1 scale
            - human_score_percent: 0-100 scale (percentage)
            - is_likely_ai: boolean
            - model: model name used
        """
        if not text or len(text.strip()) == 0:
            return {
                "ai_score": 0.0,
                "ai_score_percent": 0.0,
                "human_score": 1.0,
                "human_score_percent": 100.0,
                "is_likely_ai": False,
                "model": "none"
            }
        
        # Use RoBERTa-based detection
        return self._detect_with_roberta(text)

