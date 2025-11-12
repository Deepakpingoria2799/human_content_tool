"""FastAPI application entry point."""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from api.routes import upload, generation, evaluation, training
from api.schemas import HealthResponse
from src.storage.database import Database
from src.rag.vector_store import VectorStore
from src.utils.config import Config

# Global resources
_db_instances = []
_vector_store_instances = []


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handle application startup and shutdown."""
    # Startup
    print("🚀 Starting Blog Content Generator API...")
    print(f"📡 Server running on http://{Config.API_HOST}:{Config.API_PORT}")
    print(f"📚 API Documentation: http://{Config.API_HOST}:{Config.API_PORT}/docs")
    
    yield
    
    # Shutdown
    print("\n🛑 Shutting down Blog Content Generator API...")
    
    # Close database connections
    try:
        for db in _db_instances:
            if hasattr(db, 'close'):
                db.close()
        print("✅ Database connections closed")
    except Exception as e:
        print(f"⚠️  Error closing database connections: {e}")
    
    # Cleanup vector store
    try:
        for vs in _vector_store_instances:
            if hasattr(vs, 'close'):
                vs.close()
        print("✅ Vector store connections closed")
    except Exception as e:
        print(f"⚠️  Error closing vector store: {e}")
    
    print("👋 Shutdown complete")


app = FastAPI(
    title="Blog Content Generator API",
    description="API for generating human-like blog content using RAG and Gemini",
    version="1.0.0",
    lifespan=lifespan
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify allowed origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(upload.router)
app.include_router(generation.router)
app.include_router(evaluation.router)
app.include_router(training.router)


@app.get("/", tags=["root"])
async def root():
    """Root endpoint."""
    return {
        "message": "Blog Content Generator API",
        "version": "1.0.0",
        "docs": "/docs"
    }


@app.get("/api/health", response_model=HealthResponse, tags=["health"])
async def health_check():
    """Health check endpoint."""
    db = None
    vector_store = None
    
    try:
        # Check database
        db = Database()
        conn = db.get_connection()
        db.return_connection(conn)
        db_status = "connected"
        if db not in _db_instances:
            _db_instances.append(db)
    except Exception as e:
        db_status = f"error: {str(e)}"
    
    try:
        # Check vector store
        vector_store = VectorStore()
        vector_store.get_collection_size()
        vector_status = "connected"
        if vector_store not in _vector_store_instances:
            _vector_store_instances.append(vector_store)
    except Exception as e:
        vector_status = f"error: {str(e)}"
    
    return HealthResponse(
        status="healthy" if db_status == "connected" and vector_status == "connected" else "degraded",
        database=db_status,
        vector_store=vector_status
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=Config.API_HOST, port=Config.API_PORT)

