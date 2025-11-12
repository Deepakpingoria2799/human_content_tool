"""SEO analysis and optimization scoring."""
import re
from typing import Dict, List
import textstat
from bs4 import BeautifulSoup


class SEOChecker:
    """Comprehensive SEO analysis and scoring."""
    
    def __init__(self):
        pass
    
    def analyze_keyword_density(self, text: str, keywords: str) -> Dict:
        """
        Analyze keyword density.
        
        Args:
            text: Content text
            keywords: Target keywords (comma-separated)
            
        Returns:
            Dictionary with keyword density metrics
        """
        if not keywords:
            return {"density": 0.0, "count": 0, "recommended": "N/A"}
        
        keyword_list = [k.strip().lower() for k in keywords.split(',')]
        words = text.lower().split()
        total_words = len(words)
        
        if total_words == 0:
            return {"density": 0.0, "count": 0, "recommended": "N/A"}
        
        keyword_counts = {}
        for keyword in keyword_list:
            count = sum(1 for word in words if keyword in word or word in keyword)
            keyword_counts[keyword] = count
        
        total_keyword_count = sum(keyword_counts.values())
        density = (total_keyword_count / total_words) * 100
        
        # Recommended density: 1-2%
        recommended = "Good" if 1.0 <= density <= 2.0 else "Adjust"
        
        return {
            "density": round(density, 2),
            "count": total_keyword_count,
            "keyword_counts": keyword_counts,
            "recommended": recommended
        }
    
    def analyze_headings(self, text: str) -> Dict:
        """
        Analyze heading structure (H1, H2, H3).
        
        Args:
            text: Content text (may contain HTML)
            
        Returns:
            Dictionary with heading analysis
        """
        # Try to parse as HTML first
        soup = BeautifulSoup(text, 'html.parser')
        
        h1_count = len(soup.find_all(['h1', 'H1']))
        h2_count = len(soup.find_all(['h2', 'H2']))
        h3_count = len(soup.find_all(['h3', 'H3']))
        
        # If no HTML headings, check for markdown-style headings
        if h1_count == 0 and h2_count == 0:
            h1_count = len(re.findall(r'^#\s+', text, re.MULTILINE))
            h2_count = len(re.findall(r'^##\s+', text, re.MULTILINE))
            h3_count = len(re.findall(r'^###\s+', text, re.MULTILINE))
        
        # Check for text-based headings (lines in ALL CAPS or Title Case)
        lines = text.split('\n')
        potential_headings = sum(1 for line in lines 
                                if line.strip() and 
                                (line.isupper() or line.istitle()) and 
                                len(line.split()) <= 10)
        
        has_h1 = h1_count > 0
        has_structure = h2_count > 0 or h3_count > 0
        
        return {
            "h1_count": h1_count,
            "h2_count": h2_count,
            "h3_count": h3_count,
            "potential_headings": potential_headings,
            "has_h1": has_h1,
            "has_structure": has_structure,
            "score": 100 if (has_h1 and has_structure) else (50 if has_structure else 0)
        }
    
    def calculate_readability(self, text: str) -> Dict:
        """
        Calculate readability scores.
        
        Args:
            text: Content text
            
        Returns:
            Dictionary with readability metrics
        """
        # Clean text for readability calculation
        clean_text = re.sub(r'<[^>]+>', '', text)  # Remove HTML tags
        
        flesch_score = textstat.flesch_reading_ease(clean_text)
        flesch_kincaid = textstat.flesch_kincaid_grade(clean_text)
        smog_index = textstat.smog_index(clean_text)
        
        # Flesch score interpretation: 0-30 (very difficult), 30-50 (difficult),
        # 50-60 (fairly difficult), 60-70 (standard), 70-80 (fairly easy),
        # 80-90 (easy), 90-100 (very easy)
        
        if flesch_score >= 70:
            readability_level = "Easy"
        elif flesch_score >= 50:
            readability_level = "Moderate"
        else:
            readability_level = "Difficult"
        
        return {
            "flesch_reading_ease": round(flesch_score, 2),
            "flesch_kincaid_grade": round(flesch_kincaid, 2),
            "smog_index": round(smog_index, 2),
            "readability_level": readability_level,
            "recommended": "Good" if 60 <= flesch_score <= 80 else "Adjust"
        }
    
    def analyze_content_length(self, text: str) -> Dict:
        """
        Analyze content length for SEO.
        
        Args:
            text: Content text
            
        Returns:
            Dictionary with length metrics
        """
        word_count = len(text.split())
        char_count = len(text)
        paragraph_count = len([p for p in text.split('\n\n') if p.strip()])
        
        # SEO-friendly: 1200-1500 words
        if 1200 <= word_count <= 1500:
            length_score = 100
            recommendation = "Optimal"
        elif word_count < 1200:
            length_score = (word_count / 1200) * 100
            recommendation = "Too short (aim for 1200+ words)"
        else:
            length_score = 100 - min((word_count - 2000) / 10, 50)
            recommendation = "Long (consider splitting)"
        
        return {
            "word_count": word_count,
            "char_count": char_count,
            "paragraph_count": paragraph_count,
            "length_score": round(length_score, 2),
            "recommendation": recommendation
        }
    
    def check_meta_elements(self, text: str, title: str = "") -> Dict:
        """
        Check for meta elements (title, description).
        
        Args:
            text: Content text
            title: Optional title
            
        Returns:
            Dictionary with meta analysis
        """
        # Extract first paragraph as potential meta description
        first_paragraph = text.split('\n\n')[0] if text.split('\n\n') else text[:160]
        meta_description = first_paragraph[:160]  # Optimal length: 150-160 chars
        
        title_length = len(title) if title else 0
        title_score = 100 if 30 <= title_length <= 60 else (50 if title_length > 0 else 0)
        
        desc_length = len(meta_description)
        desc_score = 100 if 120 <= desc_length <= 160 else (50 if desc_length > 0 else 0)
        
        return {
            "title": title,
            "title_length": title_length,
            "title_score": title_score,
            "meta_description": meta_description,
            "meta_description_length": desc_length,
            "meta_description_score": desc_score
        }
    
    def calculate_seo_score(self, text: str, keywords: str = "", title: str = "") -> Dict:
        """
        Calculate comprehensive SEO score.
        
        Args:
            text: Content text
            keywords: Target keywords
            title: Content title
            
        Returns:
            Dictionary with complete SEO analysis and score
        """
        keyword_analysis = self.analyze_keyword_density(text, keywords)
        heading_analysis = self.analyze_headings(text)
        readability = self.calculate_readability(text)
        length_analysis = self.analyze_content_length(text)
        meta_analysis = self.check_meta_elements(text, title)
        
        # Calculate overall SEO score (weighted)
        scores = {
            "keyword_density": min(keyword_analysis.get("density", 0) / 2.0 * 100, 100) if keyword_analysis.get("density", 0) <= 2.0 else max(100 - (keyword_analysis.get("density", 0) - 2.0) * 20, 0),
            "heading_structure": heading_analysis["score"],
            "readability": min(readability["flesch_reading_ease"] / 100 * 100, 100),
            "content_length": length_analysis["length_score"],
            "meta_elements": (meta_analysis["title_score"] + meta_analysis["meta_description_score"]) / 2
        }
        
        # Weighted average
        overall_score = (
            scores["keyword_density"] * 0.2 +
            scores["heading_structure"] * 0.2 +
            scores["readability"] * 0.2 +
            scores["content_length"] * 0.2 +
            scores["meta_elements"] * 0.2
        )
        
        return {
            "overall_score": round(overall_score, 2),
            "keyword_analysis": keyword_analysis,
            "heading_analysis": heading_analysis,
            "readability": readability,
            "length_analysis": length_analysis,
            "meta_analysis": meta_analysis,
            "component_scores": scores,
            "grade": "A" if overall_score >= 90 else "B" if overall_score >= 75 else "C" if overall_score >= 60 else "D"
        }

