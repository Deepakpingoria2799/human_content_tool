"""Configuration management for the blog content generator."""
import os
from dotenv import load_dotenv
from typing import Optional

load_dotenv()


class Config:
    """Application configuration."""
    
    # Google Gemini API
    GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash") 
    
    # PostgreSQL Database
    DB_HOST: str = os.getenv("DB_HOST", "localhost")
    DB_PORT: int = int(os.getenv("DB_PORT", "5432"))
    DB_NAME: str = os.getenv("DB_NAME", "blog_generator")
    DB_USER: str = os.getenv("DB_USER", "postgres")
    DB_PASSWORD: str = os.getenv("DB_PASSWORD", "1234") 
    
    # FastAPI
    API_HOST: str = os.getenv("API_HOST", "localhost")
    API_PORT: int = int(os.getenv("API_PORT", "8000"))
    
    # Streamlit
    STREAMLIT_SERVER_PORT: int = int(os.getenv("STREAMLIT_SERVER_PORT", "8501"))
    
    # Vector Database
    CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./data/vector_db")
    
    # Embedding Model
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    
    # Generation Parameters
    TEMPERATURE: float = 0.8
    TOP_P: float = 0.9
    TOP_K: int = 40
    MAX_OUTPUT_TOKENS: int = 4096  # Increased for 1200-1500 word blogs
    
    # RAG Configuration
    RETRIEVAL_TOP_K: int = 5
    SIMILARITY_THRESHOLD: float = 0.7
    
    # Validation Thresholds
    TONE_SIMILARITY_THRESHOLD: float = 0.7
    AI_DETECTION_THRESHOLD: float = 0.1
    SENTIMENT_ALIGNMENT_THRESHOLD: float = 0.2
    SEO_SCORE_THRESHOLD: float = 70.0
    
    @classmethod
    def get_db_url(cls) -> str:
        """Get PostgreSQL database connection URL."""
        return f"postgresql://{cls.DB_USER}:{cls.DB_PASSWORD}@{cls.DB_HOST}:{cls.DB_PORT}/{cls.DB_NAME}"
    
    @classmethod
    def validate(cls) -> bool:
        """Validate that required configuration is present."""
        if not cls.GOOGLE_API_KEY:
            raise ValueError("GOOGLE_API_KEY is required")
        if not cls.DB_PASSWORD:
            raise ValueError("DB_PASSWORD is required")
        return True

