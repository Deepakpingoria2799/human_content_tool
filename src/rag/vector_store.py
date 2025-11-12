"""Vector database setup and management using ChromaDB."""
import chromadb
from chromadb.config import Settings
from typing import List, Dict, Optional
from sentence_transformers import SentenceTransformer
from ..utils.config import Config
import os


class VectorStore:
    """ChromaDB vector store for blog embeddings."""
    
    def __init__(self, collection_name: str = "blog_embeddings"):
        self.collection_name = collection_name
        self.persist_dir = Config.CHROMA_PERSIST_DIR
        
        # Create persist directory if it doesn't exist
        os.makedirs(self.persist_dir, exist_ok=True)
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=self.persist_dir,
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        
        # Initialize embedding model
        self.embedding_model = SentenceTransformer(Config.EMBEDDING_MODEL)
    
    def add_blog(self, blog_id: str, title: str, content: str, metadata: Dict = None):
        """
        Add a blog to the vector store.
        
        Args:
            blog_id: Unique identifier for the blog
            title: Blog title
            content: Blog content (will be embedded)
            metadata: Additional metadata
        """
        # Generate embedding
        embedding = self.embedding_model.encode(content).tolist()
        
        # Prepare metadata
        doc_metadata = {
            "blog_id": blog_id,
            "title": title,
            **(metadata or {})
        }
        
        # Add to collection
        self.collection.add(
            ids=[blog_id],
            embeddings=[embedding],
            documents=[content],
            metadatas=[doc_metadata]
        )
    
    def add_blog_chunks(self, blog_id: str, title: str, chunks: List[str], metadata: Dict = None):
        """
        Add blog chunks to the vector store.
        
        Args:
            blog_id: Base identifier for the blog
            title: Blog title
            chunks: List of text chunks
            metadata: Additional metadata
        """
        # Generate embeddings for all chunks
        embeddings = self.embedding_model.encode(chunks).tolist()
        
        # Create IDs and metadata for each chunk
        ids = [f"{blog_id}_chunk_{i}" for i in range(len(chunks))]
        metadatas = [{
            "blog_id": blog_id,
            "title": title,
            "chunk_index": i,
            **(metadata or {})
        } for i in range(len(chunks))]
        
        # Add to collection
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=chunks,
            metadatas=metadatas
        )
    
    def search(self, query: str, top_k: int = 5, filter_metadata: Dict = None) -> List[Dict]:
        """
        Search for similar content.
        
        Args:
            query: Search query
            top_k: Number of results to return
            filter_metadata: Optional metadata filters
            
        Returns:
            List of search results with documents and metadata
        """
        # Generate query embedding
        query_embedding = self.embedding_model.encode(query).tolist()
        
        # Perform search
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=filter_metadata
        )
        
        # Format results
        formatted_results = []
        if results['ids'] and len(results['ids'][0]) > 0:
            for i in range(len(results['ids'][0])):
                formatted_results.append({
                    "id": results['ids'][0][i],
                    "document": results['documents'][0][i],
                    "metadata": results['metadatas'][0][i],
                    "distance": results['distances'][0][i] if 'distances' in results else None
                })
        
        return formatted_results
    
    def delete_blog(self, blog_id: str):
        """Delete a blog and its chunks from the vector store."""
        # Delete all chunks for this blog
        self.collection.delete(
            where={"blog_id": blog_id}
        )
    
    def get_collection_size(self) -> int:
        """Get the number of documents in the collection."""
        return self.collection.count()

