"""Prompt construction for content generation."""
from typing import List, Dict


class PromptBuilder:
    """Builds prompts for content generation with RAG context."""
    
    @staticmethod
    def build_rag_prompt(topic: str, keywords: str, retrieved_contexts: List[str]) -> str:
        """
        Build a prompt with RAG context.
        
        Args:
            topic: Blog topic
            keywords: Target keywords
            retrieved_contexts: Retrieved blog contexts
            
        Returns:
            Formatted prompt
        """
        context_section = "\n\n".join([
            f"Example {i+1}:\n{context[:500]}..."
            for i, context in enumerate(retrieved_contexts[:3])
        ])
        
        prompt = f"""Write a comprehensive blog post (1200-1500 words) about: {topic}

Keywords to include: {keywords}

Use the following examples as style reference:
{context_section}

CRITICAL: Write in a NATURAL, HUMAN-LIKE style that will pass AI detection tests.

HUMAN-LIKE WRITING REQUIREMENTS:
1. **Match Style**: Match the writing style and tone of the examples, but add natural variation
2. **Sentence Variation**: Mix very short sentences (5-10 words) with longer ones (20-30 words). Use different sentence structures.
3. **Natural Flow**: Use varied transitions. Include occasional rhetorical questions. Write with personality.
4. **Avoid AI Patterns**: Don't start paragraphs the same way. Avoid formulaic patterns. Vary vocabulary.
5. **Structure**: Proper headings (H2, H3), engaging introduction, detailed body content, natural conclusion
6. **SEO**: Ensure SEO-friendly keyword placement (1-2% density)
7. **Length**: Exactly 1200-1500 words

Write naturally, as if you're a human expert matching the style of the examples but with natural variation and personality.

Blog Post:"""
        
        return prompt
    
    @staticmethod
    def build_structured_prompt(topic: str, keywords: str, style_instructions: str = "") -> str:
        """
        Build a structured prompt with style instructions.
        
        Args:
            topic: Blog topic
            keywords: Target keywords
            style_instructions: Style guidelines
            
        Returns:
            Formatted prompt
        """
        prompt = f"""Write a comprehensive blog post (1200-1500 words) about: {topic}

Keywords: {keywords}

{style_instructions if style_instructions else ""}

Structure:
1. Title (compelling and SEO-friendly)
2. Introduction (engaging hook, 2-3 paragraphs)
3. Main Content (with H2 and H3 headings)
4. Conclusion (summary and call-to-action)

Blog Post:"""
        
        return prompt
    
    @staticmethod
    def format_few_shot_examples(examples: List[Dict]) -> str:
        """
        Format few-shot examples for prompt.
        
        Args:
            examples: List of example blog dictionaries
            
        Returns:
            Formatted examples text
        """
        formatted = "Examples of writing style:\n\n"
        for i, example in enumerate(examples[:3], 1):
            title = example.get('title', 'Untitled')
            content = example.get('content', '')[:400]
            formatted += f"Example {i}:\nTitle: {title}\nContent: {content}...\n\n"
        
        return formatted

