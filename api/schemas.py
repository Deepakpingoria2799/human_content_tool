"""Pydantic models for API requests and responses."""
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime


class UploadRequest(BaseModel):
    """Request model for blog upload."""
    title: Optional[str] = None
    keywords: Optional[str] = None
    content: Optional[str] = None


class UploadResponse(BaseModel):
    """Response model for blog upload."""
    success: bool
    blog_id: Optional[int] = None
    message: str


class GenerateRequest(BaseModel):
    """Request model for blog generation."""
    topic: str = Field(..., description="Blog topic")
    keywords: str = Field(default="", description="Target keywords")
    custom_instructions: Optional[str] = Field(None, description="Custom generation instructions")


class GenerateResponse(BaseModel):
    """Response model for blog generation."""
    success: bool
    blog_id: Optional[int] = None
    content: Optional[str] = None
    word_count: Optional[int] = None
    message: str


class EvaluationRequest(BaseModel):
    """Request model for content evaluation."""
    content: str = Field(..., description="Content to evaluate")
    keywords: Optional[str] = Field(None, description="Target keywords for SEO")
    title: Optional[str] = Field(None, description="Content title")
    reference_embeddings: Optional[List[List[float]]] = Field(None, description="Reference tone embeddings")


class EvaluationResponse(BaseModel):
    """Response model for content evaluation."""
    sentiment: Dict[str, Any]
    ai_detection: Dict[str, Any]
    perplexity: Dict[str, Any]
    tone_validation: Optional[Dict[str, Any]] = None
    seo_analysis: Dict[str, Any]
    overall_scores: Dict[str, float]


class BlogResponse(BaseModel):
    """Response model for blog data."""
    id: int
    topic: Optional[str] = None
    title: Optional[str] = None
    keywords: Optional[str] = None
    content: str
    sentiment_score: Optional[float] = None
    ai_detection_score: Optional[float] = None
    perplexity: Optional[float] = None
    tone_similarity: Optional[float] = None
    seo_score: Optional[float] = None
    created_at: Optional[datetime] = None


class SEOAnalysisResponse(BaseModel):
    """Response model for SEO analysis."""
    overall_score: float
    keyword_analysis: Dict[str, Any]
    heading_analysis: Dict[str, Any]
    readability: Dict[str, Any]
    length_analysis: Dict[str, Any]
    meta_analysis: Dict[str, Any]
    component_scores: Dict[str, float]
    grade: str


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    database: str
    vector_store: str

