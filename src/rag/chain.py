"""LangChain RAG chain orchestration."""
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from typing import List, Dict
from ..models.gemini_client import GeminiClient
from .retriever import BlogRetriever
from ..utils.config import Config


class RAGChain:
    """LangChain RAG chain for content generation."""
    
    def __init__(self, retriever: BlogRetriever, gemini_client: GeminiClient):
        self.retriever = retriever
        self.gemini_client = gemini_client
        self.llm = gemini_client.get_llm()
        self._setup_chain()
    
    def _setup_chain(self):
        """Set up the RAG chain with prompt template using LCEL."""
        prompt_template = """You are an expert blog writer. Use the following context from similar blog posts to write a new blog post that matches their style, tone, and structure.

Context from similar blogs:
{context}

Task: Write a comprehensive blog post (1200-1500 words) about: {input}

CRITICAL: Write EXACTLY like a human expert would - with natural imperfections, varied pacing, and authentic voice.

MANDATORY HUMAN-LIKE WRITING RULES (Follow STRICTLY):

1. **EXTREME Sentence Variation** (MOST IMPORTANT):
   - Use MANY very short sentences (3-8 words): "This matters. A lot."
   - Mix with medium sentences (12-18 words)
   - Include some longer sentences (25-35 words) but NOT too many
   - NEVER use similar sentence lengths consecutively
   - Use fragments occasionally: "Here's why. And it matters."
   - Start sentences with different words: "But", "And", "However", "Actually", "Look", "See"

2. **Natural Imperfections** (REQUIRED):
   - Include occasional run-on sentences (humans do this)
   - Add parenthetical thoughts: (and this is important)
   - Use dashes for emphasis - like this
   - Include conversational asides: "You know what? This actually works."
   - Add rhetorical questions naturally: "Why does this matter? Let me explain."
   - Use contractions: "it's", "don't", "won't", "can't"

3. **Avoid AI Patterns COMPLETELY**:
   - NEVER start paragraphs with "The", "This", "It" repeatedly
   - NEVER use "Furthermore", "Additionally", "Moreover" more than once per 500 words
   - NEVER use "First, Second, Third" structure
   - NEVER use "In conclusion" or "To summarize"
   - Vary paragraph starts: Questions, statements, fragments, quotes
   - Break rules occasionally (humans do this)

4. **Conversational Elements** (MUST INCLUDE):
   - Use "I", "we", "you" naturally
   - Include personal opinions: "I think", "In my experience", "From what I've seen"
   - Add emphasis: "really", "actually", "honestly", "frankly"
   - Use casual phrases: "Here's the thing", "The bottom line", "Let's be honest"
   - Include examples from personal knowledge

5. **Vocabulary Variation**:
   - Use synonyms aggressively (don't repeat same words)
   - Mix formal and casual language
   - Use idioms and expressions naturally
   - Vary word choices even for same concepts

6. **Structure**:
   - Include proper headings (H2, H3) for SEO
   - Engaging hook-based introduction (2-3 paragraphs)
   - Detailed body with examples, anecdotes, or case studies
   - Natural conclusion with call-to-action
   - SEO-friendly keyword placement (1-2% density)

7. **Length**: Exactly 1200-1500 words

WRITE AS A HUMAN EXPERT WOULD - with natural variation, personality, occasional imperfections, and authentic voice. This content MUST pass AI detection tests.

Blog Post:"""
        
        # Create prompt template
        prompt = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "input"]
        )
        
        # Create RAG chain using LCEL (LangChain Expression Language)
        def format_docs(docs):
            """Format documents for the prompt."""
            if isinstance(docs, list):
                return "\n\n".join(doc.page_content if hasattr(doc, 'page_content') else str(doc) for doc in docs)
            return str(docs)
        
        # Create a retrieval function that uses our retriever
        def retrieve_context(query: str):
            """Retrieve context using our retriever."""
            return self.retriever.retrieve_relevant_contexts(query)
        
        # Build the chain: retrieve -> format -> prompt -> llm -> parse
        retrieval_chain = (
            {
                "context": RunnablePassthrough() | retrieve_context | format_docs,
                "input": RunnablePassthrough()
            }
            | prompt
            | self.llm
            | StrOutputParser()
        )
        
        self.qa_chain = retrieval_chain
    
    def generate(self, topic: str, keywords: str = "") -> Dict:
        """
        Generate blog content using RAG.
        
        Args:
            topic: Blog topic
            keywords: Target keywords
            
        Returns:
            Dictionary with generated content and source documents
        """
        query = f"{topic}. Keywords: {keywords}" if keywords else topic
        
        try:
            # Get source documents first to check if we have any
            source_docs = self.retriever.retrieve_relevant_contexts(query)
            
            # If no source documents, use direct generation without RAG
            if not source_docs or len(source_docs) == 0:
                # Fallback to direct generation
                prompt = f"""Write a comprehensive, engaging blog post (1200-1500 words) about: {topic}

Keywords to include: {keywords}

CRITICAL: Write in a NATURAL, HUMAN-LIKE style that will pass AI detection tests.

HUMAN-LIKE WRITING REQUIREMENTS:
1. **Sentence Variation**:
   - Mix very short sentences (5-10 words) with longer ones (20-30 words)
   - Use different sentence structures (declarative, interrogative, imperative)
   - Vary paragraph lengths (some 2-3 sentences, others 5-7 sentences)

2. **Natural Flow**:
   - Use varied transitions (not just "Furthermore", "Additionally", "Moreover")
   - Include occasional rhetorical questions
   - Add natural pauses and emphasis
   - Write with personality and voice

3. **Avoid AI Patterns**:
   - Don't start paragraphs with the same structure
   - Avoid formulaic "First, Second, Third" patterns
   - Don't overuse transition words
   - Include some conversational elements
   - Vary your vocabulary (use synonyms)

4. **Content Structure**:
   - Engaging hook-based introduction (2-3 paragraphs)
   - Proper headings (H2, H3) for SEO
   - Detailed body with examples, anecdotes, or case studies
   - Natural conclusion with call-to-action
   - SEO-friendly keyword placement (1-2% density)

5. **Writing Style**:
   - Write as if you're an expert sharing knowledge conversationally
   - Include occasional personal insights or opinions
   - Use natural language, not robotic or overly formal
   - Show enthusiasm and expertise naturally

6. **Length**: Exactly 1200-1500 words

Write as a human expert would - naturally, with variation, personality, and depth. Avoid any patterns that might seem AI-generated.

Blog Post:"""
                
                content = self.gemini_client.generate_text(prompt)
                
                return {
                    "content": content,
                    "source_documents": []
                }
            
            # Invoke the chain with RAG
            content = self.qa_chain.invoke(query)
            
            # Ensure content is not empty
            if not content or len(content.strip()) == 0:
                raise ValueError("RAG chain returned empty content")
            
            return {
                "content": content,
                "source_documents": [
                    {
                        "content": doc.page_content,
                        "metadata": doc.metadata
                    }
                    for doc in source_docs
                ]
            }
            
        except Exception as e:
            # Fallback to direct generation if RAG fails
            prompt = f"""Write a comprehensive, engaging blog post (1200-1500 words) about: {topic}

Keywords to include: {keywords}

CRITICAL: Write in a NATURAL, HUMAN-LIKE style that will pass AI detection tests.

HUMAN-LIKE WRITING REQUIREMENTS:
1. **Sentence Variation**:
   - Mix very short sentences (5-10 words) with longer ones (20-30 words)
   - Use different sentence structures (declarative, interrogative, imperative)
   - Vary paragraph lengths (some 2-3 sentences, others 5-7 sentences)

2. **Natural Flow**:
   - Use varied transitions (not just "Furthermore", "Additionally", "Moreover")
   - Include occasional rhetorical questions
   - Add natural pauses and emphasis
   - Write with personality and voice

3. **Avoid AI Patterns**:
   - Don't start paragraphs with the same structure
   - Avoid formulaic "First, Second, Third" patterns
   - Don't overuse transition words
   - Include some conversational elements
   - Vary your vocabulary (use synonyms)

4. **Content Structure**:
   - Engaging hook-based introduction (2-3 paragraphs)
   - Proper headings (H2, H3) for SEO
   - Detailed body with examples, anecdotes, or case studies
   - Natural conclusion with call-to-action
   - SEO-friendly keyword placement (1-2% density)

5. **Writing Style**:
   - Write as if you're an expert sharing knowledge conversationally
   - Include occasional personal insights or opinions
   - Use natural language, not robotic or overly formal
   - Show enthusiasm and expertise naturally

6. **Length**: Exactly 1200-1500 words

Write as a human expert would - naturally, with variation, personality, and depth. Avoid any patterns that might seem AI-generated.

Blog Post:"""
            
            content = self.gemini_client.generate_text(prompt)
            
            return {
                "content": content,
                "source_documents": []
            }
    
    def generate_with_custom_prompt(self, topic: str, keywords: str, 
                                    custom_instructions: str = "") -> Dict:
        """
        Generate content with custom instructions.
        
        Args:
            topic: Blog topic
            keywords: Target keywords
            custom_instructions: Additional instructions
            
        Returns:
            Dictionary with generated content
        """
        query = f"{topic}. Keywords: {keywords}. {custom_instructions}"
        
        try:
            # Get source documents first
            source_docs = self.retriever.retrieve_relevant_contexts(query)
            
            # If no source documents, use direct generation
            if not source_docs or len(source_docs) == 0:
                prompt = f"""Write a comprehensive, engaging blog post (1200-1500 words) about: {topic}

Keywords to include: {keywords}

{custom_instructions}

CRITICAL: Write in a NATURAL, HUMAN-LIKE style that will pass AI detection tests.

HUMAN-LIKE WRITING REQUIREMENTS:
1. **Sentence Variation**:
   - Mix very short sentences (5-10 words) with longer ones (20-30 words)
   - Use different sentence structures (declarative, interrogative, imperative)
   - Vary paragraph lengths (some 2-3 sentences, others 5-7 sentences)

2. **Natural Flow**:
   - Use varied transitions (not just "Furthermore", "Additionally", "Moreover")
   - Include occasional rhetorical questions
   - Add natural pauses and emphasis
   - Write with personality and voice

3. **Avoid AI Patterns**:
   - Don't start paragraphs with the same structure
   - Avoid formulaic "First, Second, Third" patterns
   - Don't overuse transition words
   - Include some conversational elements
   - Vary your vocabulary (use synonyms)

4. **Content Structure**:
   - Engaging hook-based introduction (2-3 paragraphs)
   - Proper headings (H2, H3) for SEO
   - Detailed body with examples, anecdotes, or case studies
   - Natural conclusion with call-to-action
   - SEO-friendly keyword placement (1-2% density)

5. **Writing Style**:
   - Write as if you're an expert sharing knowledge conversationally
   - Include occasional personal insights or opinions
   - Use natural language, not robotic or overly formal
   - Show enthusiasm and expertise naturally

6. **Length**: Exactly 1200-1500 words

Write as a human expert would - naturally, with variation, personality, and depth. Avoid any patterns that might seem AI-generated.

Blog Post:"""
                
                content = self.gemini_client.generate_text(prompt)
                
                return {
                    "content": content,
                    "source_documents": []
                }
            
            # Invoke the chain with RAG
            content = self.qa_chain.invoke(query)
            
            if not content or len(content.strip()) == 0:
                raise ValueError("RAG chain returned empty content")
            
            return {
                "content": content,
                "source_documents": [
                    {
                        "content": doc.page_content,
                        "metadata": doc.metadata
                    }
                    for doc in source_docs
                ]
            }
            
        except Exception as e:
            # Fallback to direct generation
            prompt = f"""Write a comprehensive, engaging blog post (1200-1500 words) about: {topic}

Keywords to include: {keywords}

{custom_instructions}

CRITICAL: Write in a NATURAL, HUMAN-LIKE style that will pass AI detection tests.

HUMAN-LIKE WRITING REQUIREMENTS:
1. **Sentence Variation**:
   - Mix very short sentences (5-10 words) with longer ones (20-30 words)
   - Use different sentence structures (declarative, interrogative, imperative)
   - Vary paragraph lengths (some 2-3 sentences, others 5-7 sentences)

2. **Natural Flow**:
   - Use varied transitions (not just "Furthermore", "Additionally", "Moreover")
   - Include occasional rhetorical questions
   - Add natural pauses and emphasis
   - Write with personality and voice

3. **Avoid AI Patterns**:
   - Don't start paragraphs with the same structure
   - Avoid formulaic "First, Second, Third" patterns
   - Don't overuse transition words
   - Include some conversational elements
   - Vary your vocabulary (use synonyms)

4. **Content Structure**:
   - Engaging hook-based introduction (2-3 paragraphs)
   - Proper headings (H2, H3) for SEO
   - Detailed body with examples, anecdotes, or case studies
   - Natural conclusion with call-to-action
   - SEO-friendly keyword placement (1-2% density)

5. **Writing Style**:
   - Write as if you're an expert sharing knowledge conversationally
   - Include occasional personal insights or opinions
   - Use natural language, not robotic or overly formal
   - Show enthusiasm and expertise naturally

6. **Length**: Exactly 1200-1500 words

Write as a human expert would - naturally, with variation, personality, and depth. Avoid any patterns that might seem AI-generated.

Blog Post:"""
            
            content = self.gemini_client.generate_text(prompt)
            
            return {
                "content": content,
                "source_documents": []
            }

