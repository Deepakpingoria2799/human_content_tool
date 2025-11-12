"""Evaluation endpoints."""
from fastapi import APIRouter, HTTPException
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.evaluation.sentiment_analyzer import SentimentAnalyzer
from src.evaluation.ai_detector import AIDetector
from src.evaluation.perplexity_eval import PerplexityEvaluator
from src.evaluation.tone_validator import ToneValidator
from src.evaluation.seochecker import SEOChecker
from src.storage.database import Database

from api.schemas import EvaluationRequest, EvaluationResponse, SEOAnalysisResponse

router = APIRouter(prefix="/api/evaluate", tags=["evaluation"])

# Initialize components
sentiment_analyzer = SentimentAnalyzer()
ai_detector = AIDetector()
perplexity_eval = PerplexityEvaluator()
tone_validator = ToneValidator()
seo_checker = SEOChecker()
db = Database()


@router.post("", response_model=EvaluationResponse)
async def evaluate_content(request: EvaluationRequest):
    """Evaluate content for sentiment, AI detection, SEO, and tone."""
    try:
        # Sentiment analysis
        sentiment = sentiment_analyzer.analyze(request.content)
        
        # AI detection
        ai_detection = ai_detector.detect(request.content)
        
        # Perplexity evaluation
        perplexity = perplexity_eval.evaluate(request.content)
        
        # Tone validation (if reference embeddings provided)
        tone_validation = None
        if request.reference_embeddings:
            ref_embeddings = [np.array(emb) for emb in request.reference_embeddings]
            tone_validation = tone_validator.validate_tone(request.content, ref_embeddings)
        
        # SEO analysis
        seo_analysis = seo_checker.calculate_seo_score(
            request.content,
            request.keywords or "",
            request.title or ""
        )
        
        # Overall scores - use percentage format if available
        ai_score = ai_detection.get("ai_score_percent")
        human_score = ai_detection.get("human_score_percent")
        if ai_score is None:
            # Convert 0-1 scale to percentage
            ai_score_01 = ai_detection.get("ai_score", 0.0) or 0.0
            ai_score = ai_score_01 * 100
        if human_score is None:
            human_score_01 = ai_detection.get("human_score", 0.0) or 0.0
            human_score = human_score_01 * 100
        
        overall_scores = {
            "sentiment_polarity": sentiment.get("overall_polarity", 0.0),
            "ai_score": ai_detection.get("ai_score", 0.0),  # 0-1 scale for backward compatibility
            "ai_score_percent": ai_score,  # 0-100 scale
            "human_score": ai_detection.get("human_score", 0.0),  # 0-1 scale
            "human_score_percent": human_score,  # 0-100 scale
            "naturalness": perplexity.get("naturalness_score", 0.0),
            "seo_score": seo_analysis.get("overall_score", 0.0)
        }
        
        if tone_validation:
            overall_scores["tone_similarity"] = tone_validation.get("similarity", 0.0)
        
        return EvaluationResponse(
            sentiment=sentiment,
            ai_detection=ai_detection,
            perplexity=perplexity,
            tone_validation=tone_validation,
            seo_analysis=seo_analysis,
            overall_scores=overall_scores
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/seo", response_model=SEOAnalysisResponse)
async def evaluate_seo(content: str, keywords: str = "", title: str = ""):
    """Evaluate SEO score for content."""
    try:
        seo_analysis = seo_checker.calculate_seo_score(content, keywords, title)
        return SEOAnalysisResponse(**seo_analysis)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/scores/{blog_id}", response_model=EvaluationResponse)
async def get_evaluation_scores(blog_id: int):
    """Get evaluation scores for a generated blog."""
    blog = db.get_generated_blog(blog_id)
    if not blog:
        raise HTTPException(status_code=404, detail="Blog not found")
    
    content = blog.get("content", "")
    
    # Re-evaluate (or return stored scores)
    sentiment = sentiment_analyzer.analyze(content)
    ai_detection = ai_detector.detect(content)
    perplexity = perplexity_eval.evaluate(content)
    seo_analysis = seo_checker.calculate_seo_score(content, blog.get("keywords", ""))
    
    overall_scores = {
        "sentiment_polarity": blog.get("sentiment_score", 0.0),
        "ai_score": blog.get("ai_detection_score", 0.0),
        "human_score": 1.0 - blog.get("ai_detection_score", 0.0),
        "naturalness": perplexity.get("naturalness_score", 0.0),
        "seo_score": blog.get("seo_score", 0.0),
        "tone_similarity": blog.get("tone_similarity", 0.0)
    }
    
    return EvaluationResponse(
        sentiment=sentiment,
        ai_detection=ai_detection,
        perplexity=perplexity,
        tone_validation={"similarity": blog.get("tone_similarity", 0.0)} if blog.get("tone_similarity") else None,
        seo_analysis=seo_analysis,
        overall_scores=overall_scores
    )

