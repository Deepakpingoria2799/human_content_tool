-- PostgreSQL schema for blog content generator
-- Requires pgvector extension for vector similarity search

-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Training sessions table
CREATE TABLE IF NOT EXISTS training_sessions (
    id SERIAL PRIMARY KEY,
    model_id VARCHAR(100) NOT NULL,
    prompt_template TEXT,
    optimization_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    metrics JSONB,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- User blogs table
CREATE TABLE IF NOT EXISTS user_blogs (
    id SERIAL PRIMARY KEY,
    title VARCHAR(500) NOT NULL,
    keywords TEXT,
    content TEXT NOT NULL,
    style_metrics JSONB,
    tone_embedding vector(384),  -- Dimension for all-MiniLM-L6-v2
    uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Generated blogs table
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
);

-- Indexes for better query performance
CREATE INDEX IF NOT EXISTS idx_training_sessions_model ON training_sessions(model_id);
CREATE INDEX IF NOT EXISTS idx_training_sessions_date ON training_sessions(optimization_date);
CREATE INDEX IF NOT EXISTS idx_user_blogs_title ON user_blogs(title);
CREATE INDEX IF NOT EXISTS idx_user_blogs_uploaded ON user_blogs(uploaded_at);
CREATE INDEX IF NOT EXISTS idx_generated_blogs_topic ON generated_blogs(topic);
CREATE INDEX IF NOT EXISTS idx_generated_blogs_created ON generated_blogs(created_at);

-- Vector similarity index for tone embeddings
CREATE INDEX IF NOT EXISTS idx_user_blogs_tone_embedding ON user_blogs 
USING ivfflat (tone_embedding vector_cosine_ops) WITH (lists = 100);

