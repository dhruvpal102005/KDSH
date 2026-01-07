"""
Data Ingestion Module
Handles loading novels, chunking, and metadata extraction
"""

import os
import re
from typing import List, Dict, Tuple
from pathlib import Path
import tiktoken
from loguru import logger
import pandas as pd


class NovelChunker:
    """Chunks novels into semantically meaningful segments with metadata"""
    
    def __init__(self, chunk_size: int = 1500, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.tokenizer = tiktoken.get_encoding("cl100k_base")
        
    def load_novel(self, filepath: str) -> str:
        """Load novel text from file"""
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            text = f.read()
        logger.info(f"Loaded novel: {filepath} ({len(text)} characters)")
        return text
    
    def detect_chapters(self, text: str) -> List[Tuple[int, int, str]]:
        """
        Detect chapter boundaries in the text
        Returns: List of (start_pos, end_pos, chapter_name)
        """
        # Common chapter patterns
        patterns = [
            r'CHAPTER\s+([IVXLCDM]+|\d+)[:\.\s]+(.*?)(?=\n)',
            r'Chapter\s+(\d+)[:\.\s]+(.*?)(?=\n)',
            r'^([IVXLCDM]+)\.\s+(.*?)(?=\n)',
        ]
        
        chapters = []
        for pattern in patterns:
            matches = list(re.finditer(pattern, text, re.MULTILINE | re.IGNORECASE))
            if matches:
                for i, match in enumerate(matches):
                    start = match.start()
                    end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
                    chapter_name = f"Chapter {match.group(1)}"
                    chapters.append((start, end, chapter_name))
                break
        
        # If no chapters detected, treat entire text as one chapter
        if not chapters:
            chapters = [(0, len(text), "Full Text")]
            
        logger.info(f"Detected {len(chapters)} chapters")
        return chapters
    
    def chunk_text(self, text: str, book_name: str) -> List[Dict]:
        """
        Chunk text into overlapping segments with metadata
        """
        chapters = self.detect_chapters(text)
        chunks = []
        chunk_id = 0
        
        for chapter_idx, (ch_start, ch_end, ch_name) in enumerate(chapters):
            chapter_text = text[ch_start:ch_end]
            
            # Split into sentences (rough approximation)
            sentences = re.split(r'(?<=[.!?])\s+', chapter_text)
            
            current_chunk = []
            current_tokens = 0
            
            for sent_idx, sentence in enumerate(sentences):
                sent_tokens = len(self.tokenizer.encode(sentence))
                
                if current_tokens + sent_tokens > self.chunk_size and current_chunk:
                    # Save current chunk
                    chunk_text = ' '.join(current_chunk)
                    chunks.append({
                        'chunk_id': chunk_id,
                        'book_name': book_name,
                        'chapter_index': chapter_idx,
                        'chapter_name': ch_name,
                        'text': chunk_text,
                        'token_count': current_tokens,
                        'relative_position': chapter_idx / len(chapters),  # 0.0 to 1.0
                        'char_start': ch_start,
                        'char_end': ch_start + len(chunk_text)
                    })
                    chunk_id += 1
                    
                    # Start new chunk with overlap
                    overlap_sentences = current_chunk[-3:] if len(current_chunk) > 3 else current_chunk
                    current_chunk = overlap_sentences + [sentence]
                    current_tokens = sum(len(self.tokenizer.encode(s)) for s in current_chunk)
                else:
                    current_chunk.append(sentence)
                    current_tokens += sent_tokens
            
            # Add remaining chunk
            if current_chunk:
                chunk_text = ' '.join(current_chunk)
                chunks.append({
                    'chunk_id': chunk_id,
                    'book_name': book_name,
                    'chapter_index': chapter_idx,
                    'chapter_name': ch_name,
                    'text': chunk_text,
                    'token_count': current_tokens,
                    'relative_position': chapter_idx / len(chapters),
                    'char_start': ch_start,
                    'char_end': ch_end
                })
                chunk_id += 1
        
        logger.info(f"Created {len(chunks)} chunks for {book_name}")
        return chunks


class DataLoader:
    """Load and parse training/test data"""
    
    @staticmethod
    def load_train_data(filepath: str) -> pd.DataFrame:
        """Load training CSV"""
        df = pd.read_csv(filepath)
        logger.info(f"Loaded {len(df)} training examples")
        return df
    
    @staticmethod
    def load_test_data(filepath: str) -> pd.DataFrame:
        """Load test CSV"""
        df = pd.read_csv(filepath)
        logger.info(f"Loaded {len(df)} test examples")
        return df
    
    @staticmethod
    def parse_backstory(row: pd.Series) -> Dict:
        """Parse a backstory row into structured format"""
        return {
            'id': row['id'],
            'book_name': row['book_name'],
            'character': row['char'],
            'caption': row.get('caption', ''),
            'backstory_text': row['content'],
            'label': row.get('label', None)  # None for test data
        }


def ingest_all_data(config: Dict) -> Tuple[List[Dict], pd.DataFrame, pd.DataFrame]:
    """
    Main ingestion function
    Returns: (novel_chunks, train_df, test_df)
    """
    books_dir = config['data']['books_dir']
    train_csv = config['data']['train_csv']
    test_csv = config['data']['test_csv']
    
    # Initialize chunker
    chunker = NovelChunker(
        chunk_size=config['chunking']['chunk_size'],
        chunk_overlap=config['chunking']['chunk_overlap']
    )
    
    # Load and chunk novels
    all_chunks = []
    for book_file in Path(books_dir).glob("*.txt"):
        book_name = book_file.stem
        text = chunker.load_novel(str(book_file))
        chunks = chunker.chunk_text(text, book_name)
        all_chunks.extend(chunks)
    
    # Load CSV data
    loader = DataLoader()
    train_df = loader.load_train_data(train_csv)
    test_df = loader.load_test_data(test_csv)
    
    logger.info(f"Total chunks: {len(all_chunks)}")
    logger.info(f"Training examples: {len(train_df)}")
    logger.info(f"Test examples: {len(test_df)}")
    
    return all_chunks, train_df, test_df


if __name__ == "__main__":
    import yaml
    
    # Test ingestion
    with open("config.yaml", 'r') as f:
        config = yaml.safe_load(f)
    
    chunks, train, test = ingest_all_data(config)
    print(f"Sample chunk: {chunks[0]}")
    print(f"Sample train row: {train.iloc[0].to_dict()}")
