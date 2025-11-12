"""Prompt optimization endpoints."""
from fastapi import APIRouter, HTTPException
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.models.prompt_optimizer import PromptOptimizer
from src.storage.database import Database

router = APIRouter(prefix="/api/training", tags=["training"])

# Initialize components
prompt_optimizer = PromptOptimizer()
db = Database()


@router.post("/optimize-prompt")
async def optimize_prompt():
    """Build optimized prompts from user blogs."""
    try:
        # Get all user blogs
        user_blogs = db.get_all_user_blogs()
        
        if not user_blogs:
            raise HTTPException(status_code=400, detail="No user blogs found. Upload blogs first.")
        
        # Convert to format expected by prompt optimizer
        blogs = [
            {
                "title": blog.get("title", ""),
                "content": blog.get("content", ""),
                "keywords": blog.get("keywords", "")
            }
            for blog in user_blogs
        ]
        
        # Create prompt template
        template = prompt_optimizer.create_prompt_template(blogs)
        
        # Store training session
        session_id = db.insert_training_session(
            model_id="gemini-pro",
            prompt_template=str(template),
            metrics={
                "blog_count": len(blogs),
                "style_instructions": template.get("style_instructions", "")
            }
        )
        
        return {
            "success": True,
            "session_id": session_id,
            "template": template,
            "message": f"Prompt optimized for {len(blogs)} blogs"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/prompts")
async def get_prompts():
    """Get saved prompt templates."""
    try:
        sessions = db.get_training_sessions()
        return {
            "sessions": sessions,
            "count": len(sessions)
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

