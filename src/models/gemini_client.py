"""Google Gemini API client integration."""
import os
import google.generativeai as genai
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import Optional
from ..utils.config import Config


class GeminiClient:
    """Google Gemini API client wrapper."""
    
    def __init__(self, api_key: Optional[str] = None, model_name: Optional[str] = None):
        self.api_key = api_key or Config.GOOGLE_API_KEY
        self.model_name = model_name or Config.GEMINI_MODEL
        
        if not self.api_key:
            raise ValueError("GOOGLE_API_KEY is required")
        
        # Configure Google Generative AI
        genai.configure(api_key=self.api_key)
        
        # Initialize LangChain ChatGoogleGenerativeAI
        self.llm = ChatGoogleGenerativeAI(
            model=self.model_name,
            temperature=Config.TEMPERATURE,
            top_p=Config.TOP_P,
            top_k=Config.TOP_K,
            max_output_tokens=Config.MAX_OUTPUT_TOKENS,
            google_api_key=self.api_key
        )
    
    def get_llm(self) -> ChatGoogleGenerativeAI:
        """Get the LangChain LLM instance."""
        return self.llm
    
    def generate_text(self, prompt: str, **kwargs) -> str:
        """
        Generate text using Gemini API directly.
        
        Args:
            prompt: Input prompt
            **kwargs: Additional generation parameters
            
        Returns:
            Generated text
        """
        try:
            # Configure safety settings to minimize blocking
            from google.generativeai.types import HarmCategory, HarmBlockThreshold
            
            # Use dictionary format for safety settings
            safety_settings = [
                {
                    "category": HarmCategory.HARM_CATEGORY_HARASSMENT,
                    "threshold": HarmBlockThreshold.BLOCK_NONE,
                },
                {
                    "category": HarmCategory.HARM_CATEGORY_HATE_SPEECH,
                    "threshold": HarmBlockThreshold.BLOCK_NONE,
                },
                {
                    "category": HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
                    "threshold": HarmBlockThreshold.BLOCK_NONE,
                },
                {
                    "category": HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
                    "threshold": HarmBlockThreshold.BLOCK_NONE,
                },
            ]
            
            model = genai.GenerativeModel(
                self.model_name,
                safety_settings=safety_settings
            )
            
            response = model.generate_content(
                prompt,
                generation_config={
                    "temperature": kwargs.get("temperature", Config.TEMPERATURE),
                    "top_p": kwargs.get("top_p", Config.TOP_P),
                    "top_k": kwargs.get("top_k", Config.TOP_K),
                    "max_output_tokens": kwargs.get("max_output_tokens", Config.MAX_OUTPUT_TOKENS),
                }
            )
            
            # Check response for errors
            if not response.candidates:
                raise ValueError("No candidates in Gemini API response - content may have been blocked")
            
            # Try to get text first, then check finish reason
            text_content = None
            
            # Check if response has text directly
            if hasattr(response, 'text') and response.text:
                text_content = response.text
            elif hasattr(response, 'candidates') and response.candidates:
                # Try to get text from candidates
                for candidate in response.candidates:
                    if hasattr(candidate, 'content') and hasattr(candidate.content, 'parts'):
                        text_parts = [part.text for part in candidate.content.parts if hasattr(part, 'text')]
                        if text_parts:
                            text_content = " ".join(text_parts)
                            break
            
            # Check finish reason only if we don't have text
            if not text_content:
                for candidate in response.candidates:
                    if hasattr(candidate, 'finish_reason'):
                        finish_reason = candidate.finish_reason
                        # finish_reason values: 0=STOP, 1=MAX_TOKENS, 2=SAFETY, 3=RECITATION, 4=OTHER
                        if finish_reason == 2:  # SAFETY
                            raise ValueError("Content blocked by safety filters. Try rephrasing the prompt or topic.")
                        elif finish_reason == 3:  # RECITATION
                            raise ValueError("Content blocked due to recitation concerns.")
                        elif finish_reason == 4:  # OTHER
                            raise ValueError("Content generation stopped for unknown reasons.")
                        elif finish_reason == 1:  # MAX_TOKENS
                            # Content might be truncated but still usable
                            if hasattr(candidate, 'content') and hasattr(candidate.content, 'parts'):
                                text_parts = [part.text for part in candidate.content.parts if hasattr(part, 'text')]
                                if text_parts:
                                    text_content = " ".join(text_parts)
            
            if text_content:
                return text_content
            
            raise ValueError("No text content in Gemini API response")
            
        except ValueError:
            # Re-raise ValueError as-is
            raise
        except Exception as e:
            error_msg = str(e)
            if "finish_reason" in error_msg or "safety" in error_msg.lower():
                raise ValueError("Content blocked by safety filters. Try a different topic or rephrasing.")
            raise ValueError(f"Gemini API error: {error_msg}")
    
    def switch_model(self, model_name: str):
        """Switch to a different Gemini model."""
        self.model_name = model_name
        self.llm = ChatGoogleGenerativeAI(
            model=self.model_name,
            temperature=Config.TEMPERATURE,
            top_p=Config.TOP_P,
            top_k=Config.TOP_K,
            max_output_tokens=Config.MAX_OUTPUT_TOKENS,
            google_api_key=self.api_key
        )

