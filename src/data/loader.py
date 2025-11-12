"""Load blog data from various file formats."""
import json
import csv
import os
from typing import List, Dict, Optional
from pathlib import Path
import pandas as pd
from .preprocessor import TextPreprocessor


class BlogLoader:
    """Handles loading blogs from .txt, .csv, and .json formats."""
    
    def __init__(self):
        self.preprocessor = TextPreprocessor()
    
    def load_txt(self, file_path: str) -> Dict:
        """
        Load a single blog from a .txt file.
        
        Args:
            file_path: Path to .txt file
            
        Returns:
            Dictionary with blog data
        """
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        title = Path(file_path).stem
        return self.preprocessor.preprocess_blog(content, title=title)
    
    def load_csv(self, file_path: str) -> List[Dict]:
        """
        Load blogs from a .csv file.
        Expected columns: title, keywords, content
        
        Args:
            file_path: Path to .csv file
            
        Returns:
            List of blog dictionaries
        """
        df = pd.read_csv(file_path)
        
        # Validate required columns
        required_columns = ['title', 'keywords', 'content']
        missing = [col for col in required_columns if col not in df.columns]
        if missing:
            raise ValueError(f"CSV missing required columns: {missing}")
        
        blogs = []
        for _, row in df.iterrows():
            blog = self.preprocessor.preprocess_blog(
                str(row['content']),
                title=str(row['title']),
                keywords=str(row['keywords'])
            )
            blogs.append(blog)
        
        return blogs
    
    def load_json(self, file_path: str) -> List[Dict]:
        """
        Load blogs from a .json file.
        Expected format: [{"title": "...", "keywords": "...", "content": "..."}, ...]
        
        Args:
            file_path: Path to .json file
            
        Returns:
            List of blog dictionaries
        """
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if not isinstance(data, list):
            raise ValueError("JSON file must contain an array of blog objects")
        
        blogs = []
        for item in data:
            if not all(key in item for key in ['title', 'keywords', 'content']):
                raise ValueError("Each blog object must have 'title', 'keywords', and 'content'")
            
            blog = self.preprocessor.preprocess_blog(
                item['content'],
                title=item['title'],
                keywords=item['keywords']
            )
            blogs.append(blog)
        
        return blogs
    
    def load_file(self, file_path: str) -> List[Dict]:
        """
        Load blogs from a file, auto-detecting format.
        
        Args:
            file_path: Path to file (.txt, .csv, or .json)
            
        Returns:
            List of blog dictionaries
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        extension = file_path.suffix.lower()
        
        if extension == '.txt':
            return [self.load_txt(str(file_path))]
        elif extension == '.csv':
            return self.load_csv(str(file_path))
        elif extension == '.json':
            return self.load_json(str(file_path))
        else:
            raise ValueError(f"Unsupported file format: {extension}")
    
    def load_directory(self, directory_path: str) -> List[Dict]:
        """
        Load all blog files from a directory.
        
        Args:
            directory_path: Path to directory containing blog files
            
        Returns:
            List of blog dictionaries
        """
        directory = Path(directory_path)
        if not directory.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")
        
        blogs = []
        for file_path in directory.iterdir():
            if file_path.suffix.lower() in ['.txt', '.csv', '.json']:
                try:
                    file_blogs = self.load_file(str(file_path))
                    blogs.extend(file_blogs)
                except Exception as e:
                    print(f"Error loading {file_path}: {e}")
                    continue
        
        return blogs
    
    def validate_blog(self, blog: Dict) -> bool:
        """
        Validate blog data structure.
        
        Args:
            blog: Blog dictionary
            
        Returns:
            True if valid
        """
        required_keys = ['title', 'content', 'metadata']
        return all(key in blog for key in required_keys)

