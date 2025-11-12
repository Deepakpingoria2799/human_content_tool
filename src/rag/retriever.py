"""LangChain retriever setup with vector store."""
from typing import List, Dict
try:
    from langchain_core.documents import Document
except ImportError:
    from langchain.schema import Document
try:
    from langchain_chroma import Chroma
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    # Fallback to old imports if new packages not available
    from langchain_community.vectorstores import Chroma
    from langchain_community.embeddings import HuggingFaceEmbeddings
from ..utils.config import Config
from .vector_store import VectorStore


class BlogRetriever:
    """LangChain retriever for blog context retrieval."""
    
    def __init__(self, vector_store: VectorStore, top_k: int = None):
        self.vector_store = vector_store
        self.top_k = top_k or Config.RETRIEVAL_TOP_K
        
        # Initialize embeddings for LangChain
        self.embeddings = HuggingFaceEmbeddings(
            model_name=Config.EMBEDDING_MODEL
        )
        
        # Create Chroma vector store for LangChain
        self.langchain_vectorstore = Chroma(
            client=vector_store.client,
            collection_name=vector_store.collection_name,
            embedding_function=self.embeddings
        )
        
        # Retriever will be created on demand
        self._retriever = None
    
    @property
    def retriever(self):
        """Get the retriever instance."""
        if self._retriever is None:
            self._retriever = self.langchain_vectorstore.as_retriever(
                search_kwargs={"k": self.top_k}
            )
        return self._retriever
    
    def retrieve_relevant_contexts(self, query: str) -> List[Document]:
        """
        Retrieve relevant blog contexts for a query.
        
        Args:
            query: Search query (topic/keywords)
            
        Returns:
            List of LangChain Document objects
        """
        # Use invoke method (LangChain 1.0+ interface)
        try:
            return self.retriever.invoke(query)
        except (AttributeError, TypeError):
            # Fallback: use vector store directly
            results = self.langchain_vectorstore.similarity_search(query, k=self.top_k)
            return results
    
    def retrieve_as_text(self, query: str) -> List[str]:
        """
        Retrieve relevant contexts as text strings.
        
        Args:
            query: Search query
            
        Returns:
            List of text strings
        """
        documents = self.retrieve_relevant_contexts(query)
        return [doc.page_content for doc in documents]
    
    def retrieve_with_metadata(self, query: str) -> List[Dict]:
        """
        Retrieve contexts with metadata.
        
        Args:
            query: Search query
            
        Returns:
            List of dictionaries with content and metadata
        """
        documents = self.retrieve_relevant_contexts(query)
        return [
            {
                "content": doc.page_content,
                "metadata": doc.metadata
            }
            for doc in documents
        ]

