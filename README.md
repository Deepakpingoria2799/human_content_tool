# Blog Content Generator

A modular, self-improving content generation system that learns writing tone, style, and structure from user-provided blogs using Gemini API, LangChain RAG orchestration, and PostgreSQL.

## Features

- **RAG-based Generation**: Uses LangChain to orchestrate retrieval-augmented generation with Gemini
- **Tone Learning**: Learns writing style from user blogs via vector embeddings
- **SEO Analysis**: Comprehensive SEO checking and optimization scoring
- **AI Detection**: Evaluates content for human-like quality
- **FastAPI Backend**: RESTful API for all operations
- **Streamlit Frontend**: User-friendly web interface

## Architecture

- **Data Layer**: Text preprocessing, style analysis, and blog loading
- **RAG Layer**: Vector store (ChromaDB) with LangChain orchestration
- **Model Core**: Gemini API integration via LangChain
- **Generation Engine**: RAG-based content generation
- **Evaluation Layer**: Sentiment, AI detection, SEO, and tone validation
- **Storage**: PostgreSQL with pgvector extension
- **API**: FastAPI backend
- **UI**: Streamlit frontend

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Set up PostgreSQL database:
```bash
python setup_db.py
```

3. Configure environment variables:
```bash
cp .env.example .env
# Edit .env with your credentials
```

4. Download NLTK data:
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('vader_lexicon')
```

5. Start FastAPI backend:
```bash
uvicorn api.main:app --reload
```

6. Start Streamlit frontend:
```bash
streamlit run ui/app.py
```

## Usage

1. Upload your existing blogs via the UI
2. System processes and stores them in vector database
3. Generate new content with topic and keywords
4. System retrieves similar blog contexts and generates content matching your style
5. View evaluation scores (sentiment, AI detection, SEO, tone)

## Project Structure

See `content-generator-architecture.plan.md` for detailed architecture documentation.

