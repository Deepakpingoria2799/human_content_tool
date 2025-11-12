"""Streamlit frontend application."""
import streamlit as st
import requests
import json
from typing import Dict, List
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

# Import database for direct access
from src.storage.database import Database

# API base URL
API_BASE_URL = "http://localhost:8000"

# Page configuration
st.set_page_config(
    page_title="Blog Content Generator",
    page_icon="📝",
    layout="wide"
)

# Initialize session state
if "api_url" not in st.session_state:
    st.session_state.api_url = API_BASE_URL

# Initialize database connection
@st.cache_resource
def get_database():
    """Get database connection (cached)."""
    try:
        return Database()
    except Exception as e:
        st.error(f"Database connection error: {str(e)}")
        return None


def make_request(endpoint: str, method: str = "GET", data: Dict = None, files: Dict = None):
    """Make API request."""
    url = f"{st.session_state.api_url}{endpoint}"
    try:
        if method == "GET":
            response = requests.get(url)
        elif method == "POST":
            if files:
                response = requests.post(url, files=files)
            else:
                response = requests.post(url, json=data)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"API Error: {str(e)}")
        return None


# Sidebar
with st.sidebar:
    st.title("⚙️ Settings")
    
    # API Configuration
    st.subheader("API Configuration")
    api_url = st.text_input("API URL", value=st.session_state.api_url)
    if api_url != st.session_state.api_url:
        st.session_state.api_url = api_url
    
    # Health Check
    if st.button("Check API Health"):
        health = make_request("/api/health")
        if health:
            st.success(f"Status: {health.get('status', 'unknown')}")
            st.info(f"Database: {health.get('database', 'unknown')}")
            st.info(f"Vector Store: {health.get('vector_store', 'unknown')}")


# Main tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📤 Upload", "🎯 Training", "✨ Generate", "📊 Analytics", "⚙️ Settings"
])


# Upload Tab
with tab1:
    st.header("Upload Blog Files")
    
    upload_method = st.radio("Upload Method", ["File Upload", "Text Input"])
    
    if upload_method == "File Upload":
        uploaded_file = st.file_uploader(
            "Choose a file",
            type=["txt", "csv", "json"],
            help="Upload .txt, .csv, or .json files containing blog data"
        )
        
        if uploaded_file:
            if st.button("Upload File"):
                with st.spinner("Uploading and processing..."):
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                    result = make_request("/api/upload/file", method="POST", files=files)
                    
                    if result and result.get("success"):
                        st.success(result.get("message", "File uploaded successfully"))
                        st.info(f"Blog ID: {result.get('blog_id')}")
                    else:
                        st.error("Upload failed")
    
    else:  # Text Input
        st.subheader("Upload Blog as Text")
        
        title = st.text_input("Title")
        keywords = st.text_input("Keywords (comma-separated)")
        content = st.text_area("Content", height=300)
        
        if st.button("Upload Text"):
            if content:
                with st.spinner("Uploading..."):
                    data = {
                        "title": title,
                        "keywords": keywords,
                        "content": content
                    }
                    result = make_request("/api/upload/text", method="POST", data=data)
                    
                    if result and result.get("success"):
                        st.success(result.get("message", "Blog uploaded successfully"))
                        st.info(f"Blog ID: {result.get('blog_id')}")
                    else:
                        st.error("Upload failed")
            else:
                st.warning("Please enter content")


# Training Tab
with tab2:
    st.header("Prompt Optimization")
    
    st.info("This will analyze your uploaded blogs and create optimized prompts for content generation.")
    
    if st.button("Optimize Prompts"):
        with st.spinner("Analyzing blogs and optimizing prompts..."):
            result = make_request("/api/training/optimize-prompt", method="POST")
            
            if result and result.get("success"):
                st.success(result.get("message", "Prompts optimized successfully"))
                
                template = result.get("template", {})
                if template:
                    st.subheader("Style Instructions")
                    st.write(template.get("style_instructions", "N/A"))
                    
                    st.subheader("Template Info")
                    st.json({
                        "example_count": template.get("example_count", 0),
                        "session_id": result.get("session_id")
                    })
            else:
                st.error("Prompt optimization failed")
    
    # View saved prompts
    st.subheader("Saved Prompt Templates")
    if st.button("Load Prompts"):
        prompts = make_request("/api/training/prompts")
        if prompts:
            sessions = prompts.get("sessions", [])
            if sessions:
                for session in sessions:
                    with st.expander(f"Session {session.get('id')} - {session.get('created_at')}"):
                        st.json(session)
            else:
                st.info("No prompt templates saved yet")


# Generate Tab
with tab3:
    st.header("Generate Blog Content")
    
    topic = st.text_input("Topic", placeholder="Enter blog topic")
    keywords = st.text_input("Keywords", placeholder="Enter keywords (comma-separated)")
    custom_instructions = st.text_area(
        "Custom Instructions (Optional)",
        placeholder="Any specific instructions for generation...",
        height=100
    )
    
    if st.button("Generate Blog", type="primary"):
        if topic:
            with st.spinner("Generating blog content..."):
                data = {
                    "topic": topic,
                    "keywords": keywords,
                    "custom_instructions": custom_instructions if custom_instructions else None
                }
                result = make_request("/api/generate", method="POST", data=data)
                
                if result and result.get("success"):
                    st.success("Blog generated successfully!")
                    
                    # Display content
                    content = result.get("content", "")
                    st.subheader("Generated Content")
                    
                    # Display as markdown
                    st.markdown(content)
                    
                    # Also provide text area for editing if needed
                    with st.expander("📝 Edit Content (Raw Text)"):
                        edited_content = st.text_area("", value=content, height=400, key="generated_content_edit")
                    
                    # Display metadata
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Word Count", result.get("word_count", 0))
                        st.metric("Blog ID", result.get("blog_id", "N/A"))
                    
                    # Evaluate button
                    if st.button("Evaluate Content"):
                        eval_data = {
                            "content": content,
                            "keywords": keywords
                        }
                        evaluation = make_request("/api/evaluate", method="POST", data=eval_data)
                        
                        if evaluation:
                            st.subheader("Evaluation Results")
                            
                            # Overall Scores - Convert to percentages
                            scores = evaluation.get("overall_scores", {})
                            col1, col2, col3, col4 = st.columns(4)
                            with col1:
                                seo = scores.get('seo_score', 0) or 0
                                st.metric("SEO Score", f"{seo:.1f}%")
                            with col2:
                                human = scores.get('human_score', 0) or 0
                                st.metric("Human Score", f"{human * 100:.1f}%")
                            with col3:
                                tone = scores.get('tone_similarity', 0) or 0
                                if tone:
                                    st.metric("Tone Similarity", f"{tone * 100:.1f}%")
                                else:
                                    st.metric("Tone Similarity", "N/A")
                            with col4:
                                natural = scores.get('naturalness', 0) or 0
                                st.metric("Naturalness", f"{natural * 100:.1f}%")
                            
                            # Detailed Analysis
                            with st.expander("Sentiment Analysis"):
                                st.json(evaluation.get("sentiment", {}))
                            
                            with st.expander("AI Detection"):
                                st.json(evaluation.get("ai_detection", {}))
                            
                            with st.expander("SEO Analysis"):
                                seo = evaluation.get("seo_analysis", {})
                                st.metric("Overall SEO Score", f"{seo.get('overall_score', 0):.1f}")
                                st.metric("Grade", seo.get("grade", "N/A"))
                                st.json(seo)
                else:
                    st.error("Generation failed")
        else:
            st.warning("Please enter a topic")


# Analytics Tab
with tab4:
    st.header("Analytics & History")
    
    # Generated Blogs
    col_header1, col_header2 = st.columns([3, 1])
    with col_header1:
        st.subheader("Generated Blogs")
    with col_header2:
        if st.button("🔄 Refresh", use_container_width=True):
            # Clear cache and rerun
            get_database.clear()
            st.rerun()
    
    # Try to load blogs directly from database
    db = get_database()
    blogs = []
    
    if db:
        try:
            # Load blogs from database
            blogs = db.get_all_generated_blogs(limit=50)
        except Exception as e:
            st.warning(f"Could not load from database: {str(e)}. Trying API...")
            # Fallback to API if database fails
            if st.button("Load Generated Blogs (via API)"):
                blogs = make_request("/api/generate?limit=50")
    else:
        # If database not available, try API
        if st.button("Load Generated Blogs (via API)"):
            blogs = make_request("/api/generate?limit=50")
    
    # Display blogs
    if blogs:
        st.success(f"Found {len(blogs)} blog(s)")
        
        # Add filter/search
        search_term = st.text_input("🔍 Search blogs by topic or keywords", "")
        
        # Filter blogs if search term provided
        filtered_blogs = blogs
        if search_term:
            filtered_blogs = [
                blog for blog in blogs
                if search_term.lower() in blog.get('topic', '').lower() 
                or search_term.lower() in blog.get('keywords', '').lower()
            ]
            st.info(f"Showing {len(filtered_blogs)} blog(s) matching '{search_term}'")
        
        # Display each blog
        for blog in filtered_blogs:
            blog_id = blog.get('id')
            topic = blog.get('topic', 'Untitled')
            keywords = blog.get('keywords', '')
            content = blog.get('content', '')
            created_at = blog.get('created_at', '')
            
            # Create expander with blog info
            with st.expander(f"📝 Blog #{blog_id}: {topic}", expanded=False):
                # Metadata row - Convert all scores to percentages
                col1, col2, col3, col4, col5 = st.columns(5)
                with col1:
                    seo_score = blog.get('seo_score', 0) or 0
                    st.metric("SEO Score", f"{seo_score:.1f}%")
                with col2:
                    # AI detection: 0-1 scale, convert to percentage (lower is better)
                    # Show as "Human Score" (inverted) for clarity
                    ai_score = blog.get('ai_detection_score', 0) or 0
                    human_score = (1 - ai_score) * 100  # Convert to human percentage
                    ai_percentage = ai_score * 100  # AI percentage
                    st.metric("AI Detection", f"{ai_percentage:.1f}%", 
                             delta=f"{human_score:.1f}% Human", 
                             delta_color="inverse")
                with col3:
                    # Sentiment score: -1 to 1 scale, show as percentage
                    sentiment_score = blog.get('sentiment_score', 0) or 0
                    # Convert -1 to 1 scale to 0-100 (neutral = 50%)
                    sentiment_percent = ((sentiment_score + 1) / 2) * 100
                    sentiment_label = "Positive" if sentiment_score > 0.1 else "Negative" if sentiment_score < -0.1 else "Neutral"
                    st.metric("Sentiment", f"{sentiment_percent:.1f}%", 
                             delta=sentiment_label,
                             delta_color="normal" if sentiment_score > 0.1 else "inverse" if sentiment_score < -0.1 else "off")
                with col4:
                    # Tone similarity: 0-1 scale, convert to percentage
                    tone_score = blog.get('tone_similarity', 0) or 0
                    tone_percentage = tone_score * 100
                    st.metric("Tone Similarity", f"{tone_percentage:.1f}%")
                with col5:
                    st.metric("Word Count", len(content.split()) if content else 0)
                
                # Keywords and date
                if keywords:
                    st.caption(f"**Keywords:** {keywords}")
                if created_at:
                    # Format date if it's a datetime object
                    if hasattr(created_at, 'strftime'):
                        date_str = created_at.strftime("%Y-%m-%d %H:%M:%S")
                    else:
                        date_str = str(created_at)
                    st.caption(f"**Created:** {date_str}")
                
                st.divider()
                
                # Display content in markdown format
                st.subheader("Blog Content")
                if content:
                    # Display as markdown
                    st.markdown(content)
                    
                    # Add download button
                    st.download_button(
                        label="📥 Download as Markdown",
                        data=content,
                        file_name=f"blog_{blog_id}_{topic.replace(' ', '_')}.md",
                        mime="text/markdown",
                        key=f"download_{blog_id}"
                    )
                else:
                    st.warning("No content available for this blog")
    else:
        st.info("No blogs found. Generate some blogs first!")
    
    # Statistics
    st.divider()
    st.subheader("Statistics")
    if blogs:
        total_blogs = len(blogs)
        avg_seo = sum(b.get('seo_score', 0) or 0 for b in blogs) / total_blogs if total_blogs > 0 else 0
        avg_ai = sum(b.get('ai_detection_score', 0) or 0 for b in blogs) / total_blogs if total_blogs > 0 else 0
        avg_tone = sum(b.get('tone_similarity', 0) or 0 for b in blogs) / total_blogs if total_blogs > 0 else 0
        avg_sentiment = sum(b.get('sentiment_score', 0) or 0 for b in blogs) / total_blogs if total_blogs > 0 else 0
        
        col1, col2, col3, col4, col5 = st.columns(5)
        with col1:
            st.metric("Total Blogs", total_blogs)
        with col2:
            st.metric("Avg SEO Score", f"{avg_seo:.1f}%")
        with col3:
            st.metric("Avg AI Detection", f"{avg_ai * 100:.1f}%")
        with col4:
            sentiment_percent = ((avg_sentiment + 1) / 2) * 100
            st.metric("Avg Sentiment", f"{sentiment_percent:.1f}%")
        with col5:
            st.metric("Avg Tone Similarity", f"{avg_tone * 100:.1f}%")
    else:
        st.info("No statistics available yet")


# Settings Tab
with tab5:
    st.header("Settings")
    
    st.subheader("Model Configuration")
    model_name = st.selectbox("Gemini Model", ["gemini-2.5-pro", "gemini-2.5-flash"])
    st.info(f"Current model: {model_name}")
    
    st.subheader("Generation Parameters")
    temperature = st.slider("Temperature", 0.0, 1.0, 0.8, 0.1)
    max_tokens = st.slider("Max Output Tokens", 500, 4000, 2000, 100)
    
    st.subheader("Validation Thresholds")
    tone_threshold = st.slider("Tone Similarity Threshold", 0.0, 1.0, 0.7, 0.05)
    ai_threshold = st.slider("AI Detection Threshold", 0.0, 1.0, 0.5, 0.05)
    seo_threshold = st.slider("SEO Score Threshold", 0.0, 100.0, 70.0, 5.0)
    
    if st.button("Save Settings"):
        st.success("Settings saved (Note: These are UI-only. Update .env for API changes)")

