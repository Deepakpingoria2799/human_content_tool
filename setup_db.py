"""PostgreSQL database setup script."""
import psycopg2
from psycopg2.extensions import ISOLATION_LEVEL_AUTOCOMMIT
from pathlib import Path
from src.utils.config import Config


def setup_database():
    """Create database and run schema initialization."""
    
    # First, connect to postgres database to create our database
    try:
        conn = psycopg2.connect(
            host=Config.DB_HOST,
            port=Config.DB_PORT,
            user=Config.DB_USER,
            password=Config.DB_PASSWORD,
            database="postgres"
        )
        conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
        cursor = conn.cursor()
        
        # Check if database exists
        cursor.execute("SELECT 1 FROM pg_database WHERE datname = %s", (Config.DB_NAME,))
        exists = cursor.fetchone()
        
        if not exists:
            cursor.execute(f'CREATE DATABASE {Config.DB_NAME}')
            print(f"Database '{Config.DB_NAME}' created successfully.")
        else:
            print(f"Database '{Config.DB_NAME}' already exists.")
        
        cursor.close()
        conn.close()
        
    except psycopg2.Error as e:
        print(f"Error connecting to PostgreSQL: {e}")
        return False
    
    # Now connect to our database and run schema
    try:
        conn = psycopg2.connect(
            host=Config.DB_HOST,
            port=Config.DB_PORT,
            user=Config.DB_USER,
            password=Config.DB_PASSWORD,
            database=Config.DB_NAME
        )
        cursor = conn.cursor()
        
        # Try to enable pgvector extension
        pgvector_available = False
        try:
            cursor.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            conn.commit()
            pgvector_available = True
            print("pgvector extension enabled.")
        except psycopg2.Error as e:
            print(f"Warning: pgvector extension not available: {e}")
            print("Continuing with fallback schema (using TEXT for embeddings)...")
            conn.rollback()
        
        # Create tables
        # Training sessions table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS training_sessions (
                id SERIAL PRIMARY KEY,
                model_id VARCHAR(100) NOT NULL,
                prompt_template TEXT,
                optimization_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                metrics JSONB,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # User blogs table (with or without vector type)
        if pgvector_available:
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS user_blogs (
                    id SERIAL PRIMARY KEY,
                    title VARCHAR(500) NOT NULL,
                    keywords TEXT,
                    content TEXT NOT NULL,
                    style_metrics JSONB,
                    tone_embedding vector(384),
                    uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
        else:
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS user_blogs (
                    id SERIAL PRIMARY KEY,
                    title VARCHAR(500) NOT NULL,
                    keywords TEXT,
                    content TEXT NOT NULL,
                    style_metrics JSONB,
                    tone_embedding JSONB,
                    uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
        
        # Generated blogs table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS generated_blogs (
                id SERIAL PRIMARY KEY,
                topic VARCHAR(500) NOT NULL,
                keywords TEXT,
                content TEXT NOT NULL,
                sentiment_score FLOAT,
                sentiment_polarity FLOAT,
                sentiment_subjectivity FLOAT,
                sentiment_status VARCHAR(20),
                ai_detection_score FLOAT,
                ai_score_percent FLOAT,
                human_score_percent FLOAT,
                perplexity FLOAT,
                tone_similarity FLOAT DEFAULT 0.0,
                seo_score FLOAT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Add new columns to existing table if they don't exist (migration)
        try:
            cursor.execute("""
                DO $$ 
                BEGIN
                    IF NOT EXISTS (SELECT 1 FROM information_schema.columns 
                                   WHERE table_name='generated_blogs' AND column_name='sentiment_polarity') THEN
                        ALTER TABLE generated_blogs ADD COLUMN sentiment_polarity FLOAT;
                    END IF;
                    
                    IF NOT EXISTS (SELECT 1 FROM information_schema.columns 
                                   WHERE table_name='generated_blogs' AND column_name='sentiment_subjectivity') THEN
                        ALTER TABLE generated_blogs ADD COLUMN sentiment_subjectivity FLOAT;
                    END IF;
                    
                    IF NOT EXISTS (SELECT 1 FROM information_schema.columns 
                                   WHERE table_name='generated_blogs' AND column_name='sentiment_status') THEN
                        ALTER TABLE generated_blogs ADD COLUMN sentiment_status VARCHAR(20);
                    END IF;
                    
                    IF NOT EXISTS (SELECT 1 FROM information_schema.columns 
                                   WHERE table_name='generated_blogs' AND column_name='ai_score_percent') THEN
                        ALTER TABLE generated_blogs ADD COLUMN ai_score_percent FLOAT;
                    END IF;
                    
                    IF NOT EXISTS (SELECT 1 FROM information_schema.columns 
                                   WHERE table_name='generated_blogs' AND column_name='human_score_percent') THEN
                        ALTER TABLE generated_blogs ADD COLUMN human_score_percent FLOAT;
                    END IF;
                    
                    -- Set default for tone_similarity if null
                    UPDATE generated_blogs SET tone_similarity = 0.0 WHERE tone_similarity IS NULL;
                    
                    -- Set default for tone_similarity column if not already set
                    IF EXISTS (SELECT 1 FROM information_schema.columns 
                               WHERE table_name='generated_blogs' AND column_name='tone_similarity' 
                               AND is_nullable='YES') THEN
                        ALTER TABLE generated_blogs ALTER COLUMN tone_similarity SET DEFAULT 0.0;
                    END IF;
                END $$;
            """)
            print("Database migration completed - new columns added if needed.")
        except psycopg2.Error as e:
            print(f"Note: Migration check completed (some columns may already exist): {e}")
        
        # Create indexes
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_training_sessions_model ON training_sessions(model_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_training_sessions_date ON training_sessions(optimization_date)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_user_blogs_title ON user_blogs(title)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_user_blogs_uploaded ON user_blogs(uploaded_at)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_generated_blogs_topic ON generated_blogs(topic)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_generated_blogs_created ON generated_blogs(created_at)")
        
        # Vector similarity index (only if pgvector is available)
        if pgvector_available:
            try:
                cursor.execute("""
                    CREATE INDEX IF NOT EXISTS idx_user_blogs_tone_embedding ON user_blogs 
                    USING ivfflat (tone_embedding vector_cosine_ops) WITH (lists = 100)
                """)
            except psycopg2.Error:
                # Index creation might fail, but that's okay
                pass
        
        conn.commit()
        
        print("Schema initialized successfully.")
        if not pgvector_available:
            print("\nNote: pgvector is not installed. Vector similarity search will use JSONB storage.")
            print("To enable full vector search, install pgvector:")
            print("  Windows: Download from https://github.com/pgvector/pgvector/releases")
            print("  Or use: CREATE EXTENSION vector; (if available)")
        
        cursor.close()
        conn.close()
        
        return True
        
    except psycopg2.Error as e:
        print(f"Error setting up schema: {e}")
        return False


if __name__ == "__main__":
    print("Setting up PostgreSQL database...")
    if setup_database():
        print("Database setup completed successfully!")
    else:
        print("Database setup failed. Please check your PostgreSQL configuration.")

