# Quick Start Guide

## Prerequisites

1. **PostgreSQL** installed and running
2. **Python 3.8+** installed
3. **Google Gemini API Key** (get from https://makersuite.google.com/app/apikey)

## Setup Steps

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download NLTK Data

```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('vader_lexicon')
```

Or run:
```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('vader_lexicon')"
```

### 3. Configure Environment

Copy `.env.example` to `.env` and fill in your credentials:

```bash
cp .env.example .env
```

Edit `.env`:
- Set `GOOGLE_API_KEY` to your Gemini API key
- Configure PostgreSQL connection details
- Adjust other settings as needed

### 4. Set Up PostgreSQL Database

```bash
python setup_db.py
```

This will:
- Create the `blog_generator` database
- Set up tables with pgvector extension
- Create necessary indexes

### 5. Start the API Server

```bash
python run_api.py
```

Or:
```bash
uvicorn api.main:app --reload
```

The API will be available at `http://localhost:8000`
API documentation: `http://localhost:8000/docs`

### 6. Start the Streamlit UI

In a new terminal:
```bash
python run_ui.py
```

Or:
```bash
streamlit run ui/app.py
```

The UI will open in your browser at `http://localhost:8501`

## Usage Workflow

1. **Upload Blogs**: Go to the "Upload" tab and upload your existing blog files (.txt, .csv, .json)
2. **Optimize Prompts**: Go to the "Training" tab and click "Optimize Prompts" to analyze your blogs
3. **Generate Content**: Go to the "Generate" tab, enter a topic and keywords, then generate
4. **View Analytics**: Check the "Analytics" tab to see generated blogs and scores

## API Endpoints

- `POST /api/upload/file` - Upload blog file
- `POST /api/upload/text` - Upload blog as text
- `POST /api/generate` - Generate blog content
- `GET /api/generate/{id}` - Get generated blog
- `POST /api/evaluate` - Evaluate content
- `POST /api/training/optimize-prompt` - Optimize prompts
- `GET /api/health` - Health check

## Troubleshooting

### PostgreSQL Connection Error
- Ensure PostgreSQL is running
- Check credentials in `.env`
- Verify pgvector extension is installed: `CREATE EXTENSION vector;`

### Gemini API Error
- Verify your API key is correct
- Check API quota/limits
- Ensure internet connection

### Vector Store Error
- Check that `data/vector_db` directory exists and is writable
- Re-initialize if needed: delete `data/vector_db` and restart

## Next Steps

- Customize generation parameters in Settings tab
- Adjust validation thresholds based on your needs
- Add more blogs to improve style matching
- Review generated content and scores in Analytics tab

