"""Blog upload endpoints."""
from fastapi import APIRouter, UploadFile, File, HTTPException
from typing import List
import os
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.data.loader import BlogLoader
from src.data.style_analyzer import StyleAnalyzer
from src.rag.vector_store import VectorStore
from src.storage.database import Database
from api.schemas import UploadRequest, UploadResponse

router = APIRouter(prefix="/api/upload", tags=["upload"])

# Initialize components
blog_loader = BlogLoader()
style_analyzer = StyleAnalyzer()
vector_store = VectorStore()
db = Database()


@router.post("/file", response_model=UploadResponse)
async def upload_file(file: UploadFile = File(...)):
    """Upload a blog file (.txt, .csv, .json)."""
    try:
        # Save uploaded file temporarily
        upload_dir = Path("data/raw")
        upload_dir.mkdir(parents=True, exist_ok=True)
        
        file_path = upload_dir / file.filename
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)
        
        # Load blogs from file
        blogs = blog_loader.load_file(str(file_path))
        
        if not blogs:
            raise HTTPException(status_code=400, detail="No blogs found in file")
        
        blog_ids = []
        
        # Process each blog
        for blog in blogs:
            # Analyze style
            style_data = style_analyzer.analyze_blog(blog)
            
            # Store in database
            blog_id = db.insert_user_blog(
                title=blog.get("title", "Untitled"),
                keywords=blog.get("keywords", ""),
                content=blog.get("content", ""),
                style_metrics=style_data,
                tone_embedding=style_data.get("embedding", [])
            )
            
            # Store in vector database
            vector_store.add_blog_chunks(
                blog_id=str(blog_id),
                title=blog.get("title", "Untitled"),
                chunks=blog.get("chunks", [blog.get("content", "")]),
                metadata={
                    "keywords": blog.get("keywords", ""),
                    "uploaded_at": str(blog.get("uploaded_at", ""))
                }
            )
            
            blog_ids.append(blog_id)
        
        return UploadResponse(
            success=True,
            blog_id=blog_ids[0] if blog_ids else None,
            message=f"Successfully uploaded {len(blogs)} blog(s)"
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/text", response_model=UploadResponse)
async def upload_text(request: UploadRequest):
    """Upload blog content as text."""
    try:
        if not request.content:
            raise HTTPException(status_code=400, detail="Content is required")
        
        # Preprocess blog
        from src.data.preprocessor import TextPreprocessor
        preprocessor = TextPreprocessor()
        blog = preprocessor.preprocess_blog(
            request.content,
            title=request.title or "Untitled",
            keywords=request.keywords or ""
        )
        
        # Analyze style
        style_data = style_analyzer.analyze_blog(blog)
        
        # Store in database
        blog_id = db.insert_user_blog(
            title=blog.get("title", "Untitled"),
            keywords=blog.get("keywords", ""),
            content=blog.get("content", ""),
            style_metrics=style_data,
            tone_embedding=style_data.get("embedding", [])
        )
        
        # Store in vector database
        vector_store.add_blog_chunks(
            blog_id=str(blog_id),
            title=blog.get("title", "Untitled"),
            chunks=blog.get("chunks", [blog.get("content", "")]),
            metadata={
                "keywords": blog.get("keywords", ""),
            }
        )
        
        return UploadResponse(
            success=True,
            blog_id=blog_id,
            message="Blog uploaded successfully"
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

