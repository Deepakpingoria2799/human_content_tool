"""Prompt optimization and few-shot learning from user blogs."""
from typing import List, Dict
from ..data.style_analyzer import StyleAnalyzer


class PromptOptimizer:
    """Builds optimized prompts from user blog data."""
    
    def __init__(self):
        self.style_analyzer = StyleAnalyzer()
    
    def build_few_shot_prompt(self, example_blogs: List[Dict], topic: str, keywords: str) -> str:
        """
        Build a few-shot learning prompt from example blogs.
        
        Args:
            example_blogs: List of blog dictionaries with 'title', 'content', 'keywords'
            topic: Target topic for generation
            keywords: Target keywords
            
        Returns:
            Formatted prompt with examples
        """
        system_instruction = """You are an expert blog writer. Write blog posts that match the style, tone, and structure of the provided examples. 
Maintain consistency in writing style, sentence structure, and vocabulary choices."""
        
        examples_text = "\n\n--- Example Blogs ---\n\n"
        for i, blog in enumerate(example_blogs[:3], 1):  # Use top 3 examples
            title = blog.get('title', 'Untitled')
            content = blog.get('content', '')[:500]  # First 500 chars
            examples_text += f"Example {i}:\nTitle: {title}\nContent: {content}...\n\n"
        
        prompt = f"""{system_instruction}

{examples_text}

--- Your Task ---
Write a comprehensive blog post (1200-1500 words) about: {topic}

Keywords to include: {keywords}

Requirements:
- Match the writing style and tone of the examples above
- Use similar sentence structure and vocabulary
- Include proper headings (H2, H3) for structure
- Write an engaging introduction
- Provide detailed body content
- End with a conclusion and call-to-action
- Ensure the content is SEO-friendly and natural-sounding

Blog Post:"""
        
        return prompt
    
    def extract_style_instructions(self, blogs: List[Dict]) -> str:
        """
        Extract style-specific instructions from blog collection.
        
        Args:
            blogs: List of blog dictionaries
            
        Returns:
            Style instruction string
        """
        if not blogs:
            return ""
        
        # Analyze style metrics
        all_metrics = []
        for blog in blogs:
            metrics = self.style_analyzer.calculate_style_metrics(blog.get('content', ''))
            all_metrics.append(metrics)
        
        # Calculate averages
        avg_sentence_length = sum(m['avg_sentence_length'] for m in all_metrics) / len(all_metrics)
        avg_polarity = sum(m['polarity'] for m in all_metrics) / len(all_metrics)
        avg_subjectivity = sum(m['subjectivity'] for m in all_metrics) / len(all_metrics)
        
        # Build style instructions
        instructions = []
        
        if avg_sentence_length < 15:
            instructions.append("Use concise, short sentences.")
        elif avg_sentence_length > 25:
            instructions.append("Use longer, more complex sentences.")
        
        if avg_polarity > 0.3:
            instructions.append("Maintain a positive, upbeat tone.")
        elif avg_polarity < -0.3:
            instructions.append("Maintain a critical or analytical tone.")
        else:
            instructions.append("Maintain a neutral, professional tone.")
        
        if avg_subjectivity > 0.6:
            instructions.append("Include personal opinions and subjective perspectives.")
        else:
            instructions.append("Focus on factual, objective content.")
        
        return " ".join(instructions)
    
    def build_optimized_prompt(self, example_blogs: List[Dict], topic: str, 
                              keywords: str, style_instructions: str = None) -> str:
        """
        Build a complete optimized prompt with style instructions.
        
        Args:
            example_blogs: List of example blogs
            topic: Target topic
            keywords: Target keywords
            style_instructions: Optional style instructions
            
        Returns:
            Complete optimized prompt
        """
        few_shot_prompt = self.build_few_shot_prompt(example_blogs, topic, keywords)
        
        if style_instructions:
            style_section = f"\n\n--- Style Guidelines ---\n{style_instructions}\n"
            prompt = few_shot_prompt.replace("--- Your Task ---", style_section + "--- Your Task ---")
        else:
            style_instructions = self.extract_style_instructions(example_blogs)
            if style_instructions:
                style_section = f"\n\n--- Style Guidelines ---\n{style_instructions}\n"
                prompt = few_shot_prompt.replace("--- Your Task ---", style_section + "--- Your Task ---")
            else:
                prompt = few_shot_prompt
        
        return prompt
    
    def create_prompt_template(self, blogs: List[Dict]) -> Dict:
        """
        Create a reusable prompt template from blog collection.
        
        Args:
            blogs: List of blog dictionaries
            
        Returns:
            Dictionary with template components
        """
        style_instructions = self.extract_style_instructions(blogs)
        
        # Get average tone embedding
        texts = [blog.get('content', '') for blog in blogs]
        avg_tone_embedding = self.style_analyzer.compute_average_tone_embedding(texts)
        
        return {
            "style_instructions": style_instructions,
            "avg_tone_embedding": avg_tone_embedding.tolist(),
            "example_count": len(blogs),
            "template": """{style_instructions}

Write a blog post about: {topic}
Keywords: {keywords}

Match the style of these examples:
{examples}

Blog Post:"""
        }

