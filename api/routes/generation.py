"""Content generation endpoints."""
from fastapi import APIRouter, HTTPException
from typing import List
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.generation.engine import GenerationEngine
from src.rag.vector_store import VectorStore
from src.models.gemini_client import GeminiClient
from src.storage.database import Database
from src.evaluation.sentiment_analyzer import SentimentAnalyzer
from src.evaluation.ai_detector import AIDetector
from src.evaluation.perplexity_eval import PerplexityEvaluator
from src.evaluation.tone_validator import ToneValidator
from src.evaluation.seochecker import SEOChecker
from src.models.tone_embedder import ToneEmbedder
import numpy as np

from api.schemas import GenerateRequest, GenerateResponse, BlogResponse

router = APIRouter(prefix="/api/generate", tags=["generation"])

# Initialize components
vector_store = VectorStore()
gemini_client = GeminiClient()
generation_engine = GenerationEngine(vector_store, gemini_client)
db = Database()
sentiment_analyzer = SentimentAnalyzer()
ai_detector = AIDetector()
perplexity_eval = PerplexityEvaluator()
tone_validator = ToneValidator()
seo_checker = SEOChecker()
tone_embedder = ToneEmbedder()


@router.post("", response_model=GenerateResponse)
async def generate_blog(request: GenerateRequest):
    """Generate blog content using RAG with validation loop."""
    from src.utils.config import Config
    
    try:
        max_attempts = 3  # Maximum regeneration attempts
        attempt = 0
        content = None
        final_scores = {}
        
        # Get reference embeddings and sentiment for validation
        user_blogs = db.get_all_user_blogs()
        reference_embeddings = []
        reference_sentiments = []
        if user_blogs:
            reference_embeddings = [
                np.array(blog.get("tone_embedding", []))
                for blog in user_blogs
                if blog.get("tone_embedding")
            ]
            # Get reference sentiment scores from user blogs
            for blog in user_blogs:
                blog_content = blog.get("content", "")
                if blog_content:
                    ref_sentiment = sentiment_analyzer.analyze(blog_content)
                    reference_sentiments.append(ref_sentiment)
        
        # Calculate average reference sentiment if available
        avg_reference_polarity = None
        avg_reference_subjectivity = None
        if reference_sentiments:
            avg_reference_polarity = sum(s.get("overall_polarity", 0) for s in reference_sentiments) / len(reference_sentiments)
            avg_reference_subjectivity = sum(s.get("overall_subjectivity", 0) for s in reference_sentiments) / len(reference_sentiments)
        
        # Check if we have any blogs uploaded
        has_user_blogs = len(user_blogs) > 0
        
        # Validation loop: Generate and validate until all checks pass
        while attempt < max_attempts:
            attempt += 1
            
            # Step 1: Generate blog content
            try:
                if has_user_blogs:
                    # Use RAG-based generation with user blogs
                    result = generation_engine.generate_blog(
                        topic=request.topic,
                        keywords=request.keywords,
                        custom_instructions=request.custom_instructions or ""
                    )
                else:
                    # Fallback: Generate without RAG if no blogs uploaded
                    # Create a human-like prompt to avoid AI detection
                    prompt = f"""Create a professional, informative blog article (1200-1500 words) on the topic: {request.topic}

Naturally incorporate these keywords: {request.keywords}

CRITICAL: Write in a NATURAL, HUMAN-LIKE style that will pass AI detection tests. This is MANDATORY.

HUMAN-LIKE WRITING REQUIREMENTS (STRICT):

1. **EXTREME Sentence Variation**:
   - Use MANY very short sentences (3-8 words): "This works. Here's why."
   - Mix with medium (12-18 words) and some longer (25-35 words)
   - NEVER use similar lengths consecutively
   - Use fragments: "And it matters. A lot."
   - Start sentences differently: "But", "And", "However", "Actually", "Look"

2. **Natural Imperfections**:
   - Use contractions: "it's", "don't", "won't", "can't"
   - Add parenthetical thoughts: (and this is important)
   - Use dashes: - like this
   - Include rhetorical questions: "Why does this matter? Let me explain."
   - Add conversational phrases: "Here's the thing", "You know what?"

3. **Avoid AI Patterns**:
   - NEVER start paragraphs with "The", "This", "It" repeatedly
   - NEVER use "Furthermore", "Additionally" more than once per 500 words
   - NEVER use "First, Second, Third" structure
   - Vary paragraph starts: Questions, statements, fragments
   - Break rules occasionally (humans do this)

4. **Conversational Elements**:
   - Use "I", "we", "you" naturally
   - Include personal opinions: "I think", "In my experience"
   - Add emphasis: "really", "actually", "honestly"
   - Use casual phrases naturally

5. **Content Structure**:
   - Engaging hook-based introduction (2-3 paragraphs)
   - Proper headings (H2, H3) for SEO
   - Detailed body with examples, anecdotes
   - Natural conclusion with call-to-action
   - SEO-friendly keyword placement (1-2% density)

6. **Length**: Exactly 1200-1500 words

{request.custom_instructions or ""}

Write naturally, as if you're a human expert sharing knowledge conversationally. Include natural imperfections and variation. Avoid any patterns that might seem AI-generated.

Begin the article:"""
                    
                    try:
                        content = gemini_client.generate_text(prompt)
                    except ValueError as safety_error:
                        # If still blocked, try even simpler prompt
                        if "safety" in str(safety_error).lower() or "blocked" in str(safety_error).lower():
                            simple_prompt = f"Write a 1200 word informative article about {request.topic}. Include keywords: {request.keywords}."
                            content = gemini_client.generate_text(simple_prompt)
                        else:
                            raise
                    
                    result = {
                        "content": content,
                        "word_count": len(content.split()),
                        "source_documents": []
                    }
                
                content = result.get("content", "")
                
                # Check if content is empty
                if not content or len(content.strip()) == 0:
                    if attempt < max_attempts:
                        request.custom_instructions = (request.custom_instructions or "") + " Generate a complete blog post with actual content."
                        continue
                    else:
                        raise ValueError("Content generation failed - empty content returned")
                
                word_count = len(content.split())
                
            except Exception as gen_error:
                error_msg = str(gen_error)
                if attempt < max_attempts:
                    # Try again with simpler, safer prompt
                    try:
                        # Create a human-like prompt
                        simple_prompt = f"""Write an informative, professional blog post (1200-1500 words) about {request.topic}.

Include these keywords naturally: {request.keywords}

CRITICAL: Write in a NATURAL, HUMAN-LIKE style.

Requirements:
- Mix sentence lengths dramatically (short and long)
- Use varied sentence structures (questions, statements)
- Vary paragraph lengths
- Use varied transitions (not just "Furthermore", "Additionally")
- Include occasional rhetorical questions
- Don't start paragraphs the same way
- Avoid formulaic patterns
- Write conversationally but professionally
- Include personal insights or opinions
- Exactly 1200-1500 words

Structure:
1. Engaging introduction (2-3 paragraphs with hook)
2. Main content with H2, H3 headings
3. Natural conclusion with call-to-action

Write as a human expert would - naturally, with variation and personality."""
                        
                        content = gemini_client.generate_text(simple_prompt)
                        if content and len(content.strip()) > 0:
                            result = {"content": content, "word_count": len(content.split()), "source_documents": []}
                            word_count = len(content.split())
                        else:
                            # Last resort: very simple prompt
                            if attempt == max_attempts - 1:
                                last_prompt = f"""Write a 1200-1500 word article about {request.topic}.

Keywords: {request.keywords}

Write naturally with varied sentence lengths, different structures, and personality. Avoid repetitive patterns. Make it human-like."""
                                content = gemini_client.generate_text(last_prompt)
                                if content and len(content.strip()) > 0:
                                    result = {"content": content, "word_count": len(content.split()), "source_documents": []}
                                    word_count = len(content.split())
                                else:
                                    raise gen_error
                            else:
                                raise gen_error
                    except Exception as retry_error:
                        if attempt >= max_attempts:
                            # Provide helpful error message
                            if "safety" in error_msg.lower() or "blocked" in error_msg.lower():
                                raise HTTPException(
                                    status_code=400, 
                                    detail="Content generation blocked by safety filters. Please try a different topic or contact support."
                                )
                            raise HTTPException(
                                status_code=500, 
                                detail=f"Generation failed after {max_attempts} attempts: {str(retry_error)}"
                            )
                else:
                    if "safety" in error_msg.lower() or "blocked" in error_msg.lower():
                        raise HTTPException(
                            status_code=400, 
                            detail="Content generation blocked. Please try a different topic or rephrase your request."
                        )
                    raise HTTPException(
                        status_code=500, 
                        detail=f"Generation failed after {max_attempts} attempts: {error_msg}"
                    )
            
            # Step 2: Validate word count (1200-1500 words)
            # If content is too short or too long, regenerate
            if word_count < 1200 or word_count > 1500:
                if attempt < max_attempts:
                    # Add instruction to adjust length
                    target_words = 1350
                    if word_count < 1200:
                        length_instruction = f" The content is too short ({word_count} words). Expand it to exactly {target_words} words with more detailed information, examples, and explanations."
                    else:
                        length_instruction = f" The content is too long ({word_count} words). Condense it to exactly {target_words} words while keeping all key points."
                    request.custom_instructions = (request.custom_instructions or "") + " " + length_instruction
                    continue
                else:
                    # Last attempt, accept what we have but log warning
                    pass
            
            # Step 3: Evaluate content with all tools
            # CRITICAL: Sentiment analysis must be done for proper content validation
            sentiment = sentiment_analyzer.analyze(content)
            ai_detection = ai_detector.detect(content)
            perplexity_data = perplexity_eval.evaluate(content)
            seo_analysis = seo_checker.calculate_seo_score(content, request.keywords)
            
            # Log sentiment scores for debugging and validation
            print(f"[Attempt {attempt}] Sentiment Analysis - Polarity: {sentiment.get('overall_polarity', 0):.3f}, Subjectivity: {sentiment.get('overall_subjectivity', 0):.3f}")
            if avg_reference_polarity is not None:
                polarity_diff = abs(sentiment.get('overall_polarity', 0) - avg_reference_polarity)
                print(f"  Reference Polarity: {avg_reference_polarity:.3f}, Difference: {polarity_diff:.3f}")
            
            # Step 4: Tone validation (if reference blogs available)
            tone_similarity = None
            if reference_embeddings:
                tone_validation = tone_validator.validate_tone(content, reference_embeddings)
                tone_similarity = tone_validation["similarity"]
            
            # Step 5: Check all validation thresholds
            validation_passed = True
            validation_issues = []
            
            # AI Detection: Should be low (more human-like)
            # Use percentage score if available, otherwise use 0-1 scale
            ai_score = ai_detection.get("ai_score_percent")
            if ai_score is None:
                ai_score_01 = ai_detection.get("ai_score", 1.0) or 1.0
                ai_score = ai_score_01 * 100  # Convert to percentage
            else:
                ai_score_01 = ai_score / 100  # Convert to 0-1 scale
            
            # Threshold is in 0-1 scale, so compare with 0-1 scale
            if ai_score_01 > Config.AI_DETECTION_THRESHOLD:
                validation_passed = False
                validation_issues.append(f"AI score too high: {ai_score:.2f}% (threshold: {Config.AI_DETECTION_THRESHOLD * 100:.1f}%)")
            
            # Tone Similarity: Should match your writing style
            if tone_similarity is not None and tone_similarity < Config.TONE_SIMILARITY_THRESHOLD:
                validation_passed = False
                validation_issues.append(f"Tone similarity too low: {tone_similarity:.2f}")
            
            # SEO Score: Should be good
            if seo_analysis.get("overall_score", 0) < Config.SEO_SCORE_THRESHOLD:
                validation_passed = False
                validation_issues.append(f"SEO score too low: {seo_analysis.get('overall_score'):.1f}")
            
            # Naturalness (Burstiness): Should be natural
            if perplexity_data.get("naturalness_score", 0) < 0.5:
                validation_passed = False
                validation_issues.append(f"Content not natural enough: {perplexity_data.get('naturalness_score'):.2f}")
            
            # Sentiment Alignment: Should match reference blogs sentiment (if available)
            sentiment_alignment_passed = True
            if avg_reference_polarity is not None:
                generated_polarity = sentiment.get("overall_polarity", 0)
                polarity_diff = abs(generated_polarity - avg_reference_polarity)
                
                if polarity_diff > Config.SENTIMENT_ALIGNMENT_THRESHOLD:
                    validation_passed = False
                    sentiment_alignment_passed = False
                    validation_issues.append(f"Sentiment alignment too low: polarity difference {polarity_diff:.3f} (threshold: {Config.SENTIMENT_ALIGNMENT_THRESHOLD:.3f}). Generated: {generated_polarity:.3f}, Reference: {avg_reference_polarity:.3f}")
            
            # If validation passed, break the loop
            if validation_passed:
                final_scores = {
                    "sentiment": sentiment,
                    "ai_detection": ai_detection,
                    "perplexity": perplexity_data,
                    "seo_analysis": seo_analysis,
                    "tone_similarity": tone_similarity
                }
                break
            
            # If validation failed and we have more attempts, regenerate
            if attempt < max_attempts:
                # Add instructions to improve based on failures
                improvement_instructions = []
                # Get AI score (use percentage if available)
                ai_score_val = ai_detection.get("ai_score_percent")
                if ai_score_val is None:
                    ai_score_val = (ai_detection.get("ai_score", 1.0) or 1.0) * 100
                
                if ai_score_val / 100 > Config.AI_DETECTION_THRESHOLD:
                    improvement_instructions.append(f"CRITICAL: AI detection score is {ai_score_val:.1f}% (target: <{Config.AI_DETECTION_THRESHOLD * 100:.1f}%). Make the writing MUCH more natural and human-like. Dramatically vary sentence lengths (mix very short 5-10 word sentences with longer 20-30 word sentences). Use different sentence structures (questions, statements, exclamations). Avoid repetitive patterns completely. Include some conversational elements and personality. Write as if you're a human expert sharing knowledge, not a robot.")
                if tone_similarity is not None and tone_similarity < Config.TONE_SIMILARITY_THRESHOLD:
                    improvement_instructions.append("Match the writing style and tone more closely to the examples.")
                if seo_analysis.get("overall_score", 0) < Config.SEO_SCORE_THRESHOLD:
                    improvement_instructions.append("Improve SEO: add more headings, optimize keyword usage, improve structure.")
                
                # Sentiment alignment improvement
                if avg_reference_polarity is not None:
                    generated_polarity = sentiment.get("overall_polarity", 0)
                    polarity_diff = abs(generated_polarity - avg_reference_polarity)
                    if polarity_diff > Config.SENTIMENT_ALIGNMENT_THRESHOLD:
                        if generated_polarity < avg_reference_polarity:
                            improvement_instructions.append(f"Adjust sentiment to be more positive. Current sentiment polarity: {generated_polarity:.3f}, target: {avg_reference_polarity:.3f}")
                        else:
                            improvement_instructions.append(f"Adjust sentiment to be more neutral/balanced. Current sentiment polarity: {generated_polarity:.3f}, target: {avg_reference_polarity:.3f}")
                
                request.custom_instructions = (request.custom_instructions or "") + " " + " ".join(improvement_instructions)
                continue
        
        # Ensure we have content before storing
        if not content or len(content.strip()) == 0:
            raise HTTPException(status_code=500, detail="Content generation failed - no content was generated")
        
        # If we don't have final_scores (validation didn't complete), calculate them now
        if not final_scores:
            try:
                # CRITICAL: Always calculate sentiment for proper content evaluation
                sentiment = sentiment_analyzer.analyze(content)
                ai_detection = ai_detector.detect(content)
                perplexity_data = perplexity_eval.evaluate(content)
                seo_analysis = seo_checker.calculate_seo_score(content, request.keywords)
                
                tone_similarity = None
                if reference_embeddings:
                    tone_validation = tone_validator.validate_tone(content, reference_embeddings)
                    tone_similarity = tone_validation["similarity"]
                
                final_scores = {
                    "sentiment": sentiment,
                    "ai_detection": ai_detection,
                    "perplexity": perplexity_data,
                    "seo_analysis": seo_analysis,
                    "tone_similarity": tone_similarity
                }
                
                # Log calculated scores
                print(f"Final scores calculated:")
                print(f"  - Sentiment: {sentiment.get('overall_polarity', 0):.3f}")
                print(f"  - AI Detection: {ai_detection.get('ai_score_percent', 0):.2f}%")
                print(f"  - SEO: {seo_analysis.get('overall_score', 0):.1f}")
            except Exception as eval_error:
                # If evaluation fails, still store content but without scores
                print(f"Error calculating final scores: {eval_error}")
                final_scores = {}
        
        # Store final content in database
        try:
            # Get AI detection scores (both 0-1 and 0-100 format)
            ai_detection_data = final_scores.get("ai_detection", {}) if final_scores else {}
            # Use percentage score if available, otherwise use 0-1 scale
            ai_score = ai_detection_data.get("ai_score_percent")
            if ai_score is None:
                # Convert 0-1 scale to percentage
                ai_score_01 = ai_detection_data.get("ai_score", 0.0) or 0.0
                ai_score = ai_score_01 * 100
            else:
                # Store as 0-1 scale in database for backward compatibility
                ai_score_01 = ai_score / 100
            
            # Get sentiment score and details from final_scores
            sentiment_data = final_scores.get("sentiment", {}) if final_scores else {}
            if not sentiment_data or sentiment_data.get("overall_polarity") is None:
                # Re-calculate if missing
                sentiment_data = sentiment_analyzer.analyze(content)
            
            sentiment_polarity = sentiment_data.get("overall_polarity", 0.0)
            sentiment_subjectivity = sentiment_data.get("overall_subjectivity", 0.0)
            
            # Determine sentiment status (positive/negative/neutral)
            if sentiment_polarity > 0.1:
                sentiment_status = "positive"
            elif sentiment_polarity < -0.1:
                sentiment_status = "negative"
            else:
                sentiment_status = "neutral"
            
            # Get AI detection scores
            ai_detection_data = final_scores.get("ai_detection", {}) if final_scores else {}
            ai_score_percent = ai_detection_data.get("ai_score_percent")
            human_score_percent = ai_detection_data.get("human_score_percent")
            if ai_score_percent is None:
                ai_score_01 = ai_detection_data.get("ai_score", 0.0) or 0.0
                ai_score_percent = ai_score_01 * 100
                human_score_percent = (1 - ai_score_01) * 100
            if human_score_percent is None:
                human_score_01 = ai_detection_data.get("human_score", 0.0) or 0.0
                human_score_percent = human_score_01 * 100
            
            # Convert all numpy types to native Python types (NumPy 2.0 compatible)
            def to_python_type(val):
                """Convert numpy types to native Python types."""
                if val is None:
                    return None
                
                # Check for numpy integer types (compatible with NumPy 2.0)
                if isinstance(val, (np.integer, np.intc, np.intp, np.int8,
                                  np.int16, np.int32, np.int64, np.uint8, np.uint16,
                                  np.uint32, np.uint64)):
                    return int(val)
                
                # Check for numpy floating types (compatible with NumPy 2.0)
                # np.float_ was removed in NumPy 2.0, use np.float64 instead
                if isinstance(val, (np.floating, np.float16, np.float32, np.float64)):
                    return float(val)
                
                # Handle numpy arrays
                if isinstance(val, np.ndarray):
                    return float(val.item()) if val.size == 1 else val.tolist()
                
                # Handle numpy boolean
                if isinstance(val, np.bool_):
                    return bool(val)
                
                # Try to convert if it's a numpy scalar type
                try:
                    if hasattr(val, 'item'):
                        return val.item()
                except (AttributeError, ValueError):
                    pass
                
                return val
            
            # Convert all scores to Python types before storing
            sentiment_polarity_val = to_python_type(sentiment_polarity)
            sentiment_subjectivity_val = to_python_type(sentiment_subjectivity)
            ai_score_01 = to_python_type(ai_score_01)
            ai_score_percent_val = to_python_type(ai_score_percent)
            human_score_percent_val = to_python_type(human_score_percent)
            perplexity_val = to_python_type(final_scores.get("perplexity", {}).get("burstiness") if final_scores else None)
            # Ensure tone_similarity is not None
            tone_similarity_val = to_python_type(final_scores.get("tone_similarity")) if final_scores.get("tone_similarity") is not None else 0.0
            seo_score_val = to_python_type(final_scores.get("seo_analysis", {}).get("overall_score") if final_scores else None)
            
            blog_id = db.insert_generated_blog(
                topic=request.topic,
                keywords=request.keywords,
                content=content,
                sentiment_score=sentiment_polarity_val,  # Overall polarity as sentiment_score for backward compatibility
                sentiment_polarity=sentiment_polarity_val,
                sentiment_subjectivity=sentiment_subjectivity_val,
                sentiment_status=sentiment_status,
                ai_detection_score=ai_score_01,  # 0-1 scale for backward compatibility
                ai_score_percent=ai_score_percent_val,  # 0-100 scale
                human_score_percent=human_score_percent_val,  # 0-100 scale
                perplexity=perplexity_val,
                tone_similarity=tone_similarity_val,  # Will default to 0.0 if None
                seo_score=seo_score_val
            )
        except Exception as db_error:
            raise HTTPException(status_code=500, detail=f"Database error: {str(db_error)}")
        
        # Prepare response message
        if final_scores:
            if attempt < max_attempts:
                message = f"Blog generated successfully after {attempt} attempt(s). All validations passed."
            else:
                message = f"Blog generated after {attempt} attempts. Some validations may not have passed."
        else:
            message = f"Blog generated successfully. Content ready."
        
        return GenerateResponse(
            success=True,
            blog_id=blog_id,
            content=content,
            word_count=len(content.split()),
            message=message
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{blog_id}", response_model=BlogResponse)
async def get_generated_blog(blog_id: int):
    """Get a generated blog by ID."""
    blog = db.get_generated_blog(blog_id)
    if not blog:
        raise HTTPException(status_code=404, detail="Blog not found")
    
    return BlogResponse(**blog)


@router.get("", response_model=List[BlogResponse])
async def list_generated_blogs(limit: int = 100):
    """List all generated blogs."""
    blogs = db.get_all_generated_blogs(limit=limit)
    return [BlogResponse(**blog) for blog in blogs]

