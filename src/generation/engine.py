"""Main content generation engine using LangChain RAG."""
from typing import Dict, List, Optional
from ..rag.chain import RAGChain
from ..rag.retriever import BlogRetriever
from ..rag.vector_store import VectorStore
from ..models.gemini_client import GeminiClient
from ..models.prompt_optimizer import PromptOptimizer
from .prompt_builder import PromptBuilder


class GenerationEngine:
    """Orchestrates content generation using RAG."""
    
    def __init__(self, vector_store: VectorStore, gemini_client: GeminiClient):
        self.vector_store = vector_store
        self.gemini_client = gemini_client
        self.retriever = BlogRetriever(vector_store)
        self.rag_chain = RAGChain(self.retriever, gemini_client)
        self.prompt_optimizer = PromptOptimizer()
        self.prompt_builder = PromptBuilder()
    
    def generate_blog(self, topic: str, keywords: str = "", 
                     custom_instructions: str = "") -> Dict:
        """
        Generate a blog post using RAG.
        
        Args:
            topic: Blog topic
            keywords: Target keywords
            custom_instructions: Optional custom instructions
            
        Returns:
            Dictionary with generated content and metadata
        """
        # Generate using RAG chain
        if custom_instructions:
            result = self.rag_chain.generate_with_custom_prompt(
                topic, keywords, custom_instructions
            )
        else:
            result = self.rag_chain.generate(topic, keywords)
        
        # Extract content
        content = result["content"]
        
        # Get source documents for reference
        source_docs = result.get("source_documents", [])
        
        return {
            "topic": topic,
            "keywords": keywords,
            "content": content,
            "word_count": len(content.split()),
            "source_documents": source_docs
        }
    
    def generate_with_style_reference(self, topic: str, keywords: str,
                                      reference_blogs: List[Dict]) -> Dict:
        """
        Generate blog with explicit style reference blogs.
        
        Args:
            topic: Blog topic
            keywords: Target keywords
            reference_blogs: List of reference blog dictionaries
            
        Returns:
            Dictionary with generated content
        """
        # Build optimized prompt with style examples
        prompt = self.prompt_optimizer.build_optimized_prompt(
            reference_blogs, topic, keywords
        )
        
        # Generate using Gemini directly
        content = self.gemini_client.generate_text(prompt)
        
        return {
            "topic": topic,
            "keywords": keywords,
            "content": content,
            "word_count": len(content.split())
        }
    
    def regenerate_if_needed(self, content: str, tone_similarity: float,
                           threshold: float = 0.7) -> Optional[str]:
        """
        Regenerate content if tone similarity is below threshold.
        
        Args:
            content: Generated content
            tone_similarity: Calculated tone similarity score
            threshold: Minimum similarity threshold
            
        Returns:
            Regenerated content if needed, None otherwise
        """
        if tone_similarity < threshold:
            # Extract topic and keywords from original generation context
            # This would need to be stored during generation
            # For now, return None to indicate regeneration needed
            return None
        return content

