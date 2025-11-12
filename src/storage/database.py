"""PostgreSQL database operations."""
import psycopg2
from psycopg2.extras import RealDictCursor, execute_values
from psycopg2.pool import SimpleConnectionPool
from typing import List, Dict, Optional, Any
import json
import numpy as np
from ..utils.config import Config


def convert_to_python_type(value):
    """
    Convert numpy types to native Python types for database compatibility.
    
    Args:
        value: Value that might be numpy type
        
    Returns:
        Native Python type (float, int, str, None)
    """
    if value is None:
        return None
    
    # Check for numpy integer types (compatible with NumPy 2.0)
    if isinstance(value, (np.integer, np.intc, np.intp, np.int8,
                          np.int16, np.int32, np.int64, np.uint8, np.uint16,
                          np.uint32, np.uint64)):
        return int(value)
    
    # Check for numpy floating types (compatible with NumPy 2.0)
    # np.float_ was removed in NumPy 2.0, use np.float64 instead
    if isinstance(value, (np.floating, np.float16, np.float32, np.float64)):
        return float(value)
    
    # Handle numpy arrays
    if isinstance(value, np.ndarray):
        return value.tolist()
    
    # Handle numpy boolean
    if isinstance(value, np.bool_):
        return bool(value)
    
    # Try to convert if it's a numpy scalar type
    try:
        if hasattr(value, 'item'):
            return value.item()
    except (AttributeError, ValueError):
        pass
    
    return value


class Database:
    """PostgreSQL database connection and CRUD operations."""
    
    def __init__(self):
        self.pool = None
        self._create_pool()
    
    def _create_pool(self):
        """Create connection pool."""
        try:
            self.pool = SimpleConnectionPool(
                minconn=1,
                maxconn=20,
                host=Config.DB_HOST,
                port=Config.DB_PORT,
                database=Config.DB_NAME,
                user=Config.DB_USER,
                password=Config.DB_PASSWORD
            )
        except psycopg2.Error as e:
            print(f"Error creating connection pool: {e}")
            raise
    
    def get_connection(self):
        """Get a connection from the pool."""
        if self.pool is None:
            self._create_pool()
        return self.pool.getconn()
    
    def return_connection(self, conn):
        """Return a connection to the pool."""
        if self.pool:
            self.pool.putconn(conn)
    
    # User Blogs Operations
    def insert_user_blog(self, title: str, keywords: str, content: str, 
                        style_metrics: Dict, tone_embedding: List[float]) -> int:
        """Insert a user blog and return its ID."""
        conn = self.get_connection()
        try:
            cursor = conn.cursor()
            
            # Check if vector type exists (pgvector installed)
            cursor.execute("""
                SELECT EXISTS (
                    SELECT 1 FROM pg_type WHERE typname = 'vector'
                )
            """)
            has_vector = cursor.fetchone()[0]
            
            if has_vector:
                # Use vector type
                cursor.execute("""
                    INSERT INTO user_blogs (title, keywords, content, style_metrics, tone_embedding)
                    VALUES (%s, %s, %s, %s, %s::vector)
                    RETURNING id
                """, (title, keywords, content, json.dumps(style_metrics), str(tone_embedding)))
            else:
                # Use JSONB for storage
                cursor.execute("""
                    INSERT INTO user_blogs (title, keywords, content, style_metrics, tone_embedding)
                    VALUES (%s, %s, %s, %s, %s::jsonb)
                    RETURNING id
                """, (title, keywords, content, json.dumps(style_metrics), json.dumps(tone_embedding)))
            
            blog_id = cursor.fetchone()[0]
            conn.commit()
            return blog_id
        finally:
            self.return_connection(conn)
    
    def get_user_blog(self, blog_id: int) -> Optional[Dict]:
        """Get a user blog by ID."""
        conn = self.get_connection()
        try:
            cursor = conn.cursor(cursor_factory=RealDictCursor)
            cursor.execute("SELECT * FROM user_blogs WHERE id = %s", (blog_id,))
            result = cursor.fetchone()
            if result:
                return dict(result)
            return None
        finally:
            self.return_connection(conn)
    
    def get_all_user_blogs(self) -> List[Dict]:
        """Get all user blogs."""
        conn = self.get_connection()
        try:
            cursor = conn.cursor(cursor_factory=RealDictCursor)
            cursor.execute("SELECT * FROM user_blogs ORDER BY uploaded_at DESC")
            return [dict(row) for row in cursor.fetchall()]
        finally:
            self.return_connection(conn)
    
    # Training Sessions Operations
    def insert_training_session(self, model_id: str, prompt_template: str = None, 
                               metrics: Dict = None) -> int:
        """Insert a training session and return its ID."""
        conn = self.get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO training_sessions (model_id, prompt_template, metrics)
                VALUES (%s, %s, %s)
                RETURNING id
            """, (model_id, prompt_template, json.dumps(metrics) if metrics else None))
            
            session_id = cursor.fetchone()[0]
            conn.commit()
            return session_id
        finally:
            self.return_connection(conn)
    
    def get_training_sessions(self, model_id: str = None) -> List[Dict]:
        """Get training sessions, optionally filtered by model_id."""
        conn = self.get_connection()
        try:
            cursor = conn.cursor(cursor_factory=RealDictCursor)
            if model_id:
                cursor.execute(
                    "SELECT * FROM training_sessions WHERE model_id = %s ORDER BY created_at DESC",
                    (model_id,)
                )
            else:
                cursor.execute("SELECT * FROM training_sessions ORDER BY created_at DESC")
            return [dict(row) for row in cursor.fetchall()]
        finally:
            self.return_connection(conn)
    
    # Generated Blogs Operations
    def insert_generated_blog(self, topic: str, keywords: str, content: str,
                             sentiment_score: float = None, 
                             sentiment_polarity: float = None,
                             sentiment_subjectivity: float = None,
                             sentiment_status: str = None,
                             ai_detection_score: float = None,
                             ai_score_percent: float = None,
                             human_score_percent: float = None,
                             perplexity: float = None, 
                             tone_similarity: float = None,
                             seo_score: float = None) -> int:
        """Insert a generated blog and return its ID."""
        conn = self.get_connection()
        try:
            cursor = conn.cursor()
            
            # Convert all numpy types to native Python types
            sentiment_score = convert_to_python_type(sentiment_score)
            sentiment_polarity = convert_to_python_type(sentiment_polarity)
            sentiment_subjectivity = convert_to_python_type(sentiment_subjectivity)
            ai_detection_score = convert_to_python_type(ai_detection_score)
            ai_score_percent = convert_to_python_type(ai_score_percent)
            human_score_percent = convert_to_python_type(human_score_percent)
            perplexity = convert_to_python_type(perplexity)
            # Ensure tone_similarity is not None (default to 0.0)
            tone_similarity = convert_to_python_type(tone_similarity) if tone_similarity is not None else 0.0
            seo_score = convert_to_python_type(seo_score)
            
            cursor.execute("""
                INSERT INTO generated_blogs 
                (topic, keywords, content, sentiment_score, sentiment_polarity, 
                 sentiment_subjectivity, sentiment_status, ai_detection_score,
                 ai_score_percent, human_score_percent, perplexity, tone_similarity, seo_score)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id
            """, (topic, keywords, content, sentiment_score, sentiment_polarity,
                  sentiment_subjectivity, sentiment_status, ai_detection_score,
                  ai_score_percent, human_score_percent, perplexity, tone_similarity, seo_score))
            
            blog_id = cursor.fetchone()[0]
            conn.commit()
            return blog_id
        finally:
            self.return_connection(conn)
    
    def get_generated_blog(self, blog_id: int) -> Optional[Dict]:
        """Get a generated blog by ID."""
        conn = self.get_connection()
        try:
            cursor = conn.cursor(cursor_factory=RealDictCursor)
            cursor.execute("SELECT * FROM generated_blogs WHERE id = %s", (blog_id,))
            result = cursor.fetchone()
            if result:
                return dict(result)
            return None
        finally:
            self.return_connection(conn)
    
    def get_all_generated_blogs(self, limit: int = 100) -> List[Dict]:
        """Get all generated blogs."""
        conn = self.get_connection()
        try:
            cursor = conn.cursor(cursor_factory=RealDictCursor)
            cursor.execute(
                "SELECT * FROM generated_blogs ORDER BY created_at DESC LIMIT %s",
                (limit,)
            )
            return [dict(row) for row in cursor.fetchall()]
        finally:
            self.return_connection(conn)
    
    # Vector similarity search for tone matching
    def find_similar_tone_blogs(self, tone_embedding: List[float], limit: int = 5) -> List[Dict]:
        """Find blogs with similar tone using vector similarity."""
        conn = self.get_connection()
        try:
            cursor = conn.cursor(cursor_factory=RealDictCursor)
            
            # Check if vector type exists
            cursor.execute("""
                SELECT EXISTS (
                    SELECT 1 FROM pg_type WHERE typname = 'vector'
                )
            """)
            has_vector = cursor.fetchone()[0]
            
            if has_vector:
                # Use vector similarity search
                cursor.execute("""
                    SELECT id, title, content, 
                           1 - (tone_embedding <=> %s::vector) as similarity
                    FROM user_blogs
                    WHERE tone_embedding IS NOT NULL
                    ORDER BY tone_embedding <=> %s::vector
                    LIMIT %s
                """, (str(tone_embedding), str(tone_embedding), limit))
            else:
                # Fallback: return all blogs (similarity calculation would need to be done in Python)
                cursor.execute("""
                    SELECT id, title, content, 0.5 as similarity
                    FROM user_blogs
                    WHERE tone_embedding IS NOT NULL
                    LIMIT %s
                """, (limit,))
            
            return [dict(row) for row in cursor.fetchall()]
        finally:
            self.return_connection(conn)
    
    def close(self):
        """Close all connections in the pool."""
        if self.pool:
            self.pool.closeall()

