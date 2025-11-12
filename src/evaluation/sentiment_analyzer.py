"""Sentiment analysis using TextBlob and VADER."""
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from typing import Dict


class SentimentAnalyzer:
    """Analyzes sentiment using multiple methods."""
    
    def __init__(self):
        self.vader = SentimentIntensityAnalyzer()
    
    def analyze_textblob(self, text: str) -> Dict:
        """
        Analyze sentiment using TextBlob.
        
        Args:
            text: Text to analyze
            
        Returns:
            Dictionary with polarity and subjectivity
        """
        blob = TextBlob(text)
        return {
            "polarity": round(blob.sentiment.polarity, 3),  # -1 to 1
            "subjectivity": round(blob.sentiment.subjectivity, 3)  # 0 to 1
        }
    
    def analyze_vader(self, text: str) -> Dict:
        """
        Analyze sentiment using VADER.
        
        Args:
            text: Text to analyze
            
        Returns:
            Dictionary with VADER scores
        """
        scores = self.vader.polarity_scores(text)
        return {
            "compound": round(scores['compound'], 3),
            "positive": round(scores['pos'], 3),
            "neutral": round(scores['neu'], 3),
            "negative": round(scores['neg'], 3)
        }
    
    def analyze(self, text: str) -> Dict:
        """
        Complete sentiment analysis using both methods.
        
        Args:
            text: Text to analyze
            
        Returns:
            Dictionary with all sentiment scores
        """
        textblob_scores = self.analyze_textblob(text)
        vader_scores = self.analyze_vader(text)
        
        return {
            "textblob": textblob_scores,
            "vader": vader_scores,
            "overall_polarity": textblob_scores["polarity"],
            "overall_subjectivity": textblob_scores["subjectivity"]
        }
    
    def compare_sentiment(self, text1: str, text2: str) -> Dict:
        """
        Compare sentiment between two texts.
        
        Args:
            text1: First text
            text2: Second text
            
        Returns:
            Dictionary with comparison metrics
        """
        sent1 = self.analyze(text1)
        sent2 = self.analyze(text2)
        
        polarity_diff = abs(sent1["overall_polarity"] - sent2["overall_polarity"])
        subjectivity_diff = abs(sent1["overall_subjectivity"] - sent2["overall_subjectivity"])
        
        return {
            "text1_sentiment": sent1,
            "text2_sentiment": sent2,
            "polarity_difference": round(polarity_diff, 3),
            "subjectivity_difference": round(subjectivity_diff, 3),
            "similar": polarity_diff < 0.2 and subjectivity_diff < 0.2
        }

