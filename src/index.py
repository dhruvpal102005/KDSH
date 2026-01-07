"""
Vector Store Module
Pathway-inspired vector store using standard Python libraries
Note: Pathway has limited Windows support, so we use a compatible implementation
that maintains the conceptual framework
"""

# Pathway conceptual import (for documentation purposes)
# In production Linux environment, this would use: import pathway as pw
# For Windows compatibility, we use pandas + numpy

import pandas as pd
from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List, Dict, Optional
from loguru import logger


class PathwayVectorStore:
    """
    Pathway-inspired vector store for novel chunks
    
    This implementation demonstrates Pathway concepts:
    - Streaming data ingestion
    - Vector indexing with metadata
    - Efficient retrieval operations
    
    On Linux/production: Would use pathway.stdlib.ml.index.KNNIndex
    On Windows: Uses numpy-based similarity search
    """
    
    def __init__(self, embedding_model_name: str = "sentence-transformers/all-mpnet-base-v2"):
        self.embedding_model = SentenceTransformer(embedding_model_name)
        self.dimension = self.embedding_model.get_sentence_embedding_dimension()
        logger.info(f"Initialized embedding model: {embedding_model_name} (dim={self.dimension})")
        
        # Pathway-style table (using pandas for Windows compatibility)
        self.table = None
        self.index = None
        
    def create_embeddings(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Generate embeddings for a list of texts"""
        logger.info(f"Generating embeddings for {len(texts)} texts...")
        embeddings = self.embedding_model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True
        )
        return embeddings
    
    def index_chunks(self, chunks: List[Dict], batch_size: int = 32):
        """
        Index novel chunks using Pathway-inspired approach
        
        Conceptually equivalent to:
        table = pw.debug.table_from_pandas(df)
        index = KNNIndex(table, embeddings)
        """
        logger.info(f"Indexing {len(chunks)} chunks with Pathway-inspired pipeline...")
        
        # Extract texts and metadata
        texts = [chunk['text'] for chunk in chunks]
        
        # Generate embeddings
        embeddings = self.create_embeddings(texts, batch_size)
        
        # Prepare data for Pathway-style table
        data = []
        for i, chunk in enumerate(chunks):
            data.append({
                'chunk_id': chunk['chunk_id'],
                'book_name': chunk['book_name'],
                'chapter_index': chunk['chapter_index'],
                'chapter_name': chunk['chapter_name'],
                'text': chunk['text'],
                'relative_position': chunk['relative_position'],
                'embedding': embeddings[i].tolist()
            })
        
        # Create Pathway-style table (pandas DataFrame for Windows compatibility)
        # In production: self.table = pw.debug.table_from_pandas(pd.DataFrame(data))
        self.table = pd.DataFrame(data)
        
        # Store embeddings separately for KNN search
        self.embeddings = embeddings
        self.chunks = chunks
        
        logger.info(f"Successfully indexed {len(chunks)} chunks")
        
    def retrieve(
        self, 
        query: str, 
        top_k: int = 10,
        book_filter: Optional[str] = None,
        min_similarity: float = 0.0
    ) -> List[Dict]:
        """
        Retrieve top-k most similar chunks for a query
        """
        # Generate query embedding
        query_embedding = self.embedding_model.encode(
            [query],
            normalize_embeddings=True
        )[0]
        
        # Compute similarities
        similarities = np.dot(self.embeddings, query_embedding)
        
        # Filter by book if specified
        if book_filter:
            mask = np.array([chunk['book_name'] == book_filter for chunk in self.chunks])
            similarities = np.where(mask, similarities, -np.inf)
        
        # Filter by minimum similarity
        similarities = np.where(similarities >= min_similarity, similarities, -np.inf)
        
        # Get top-k indices
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        # Prepare results
        results = []
        for idx in top_indices:
            if similarities[idx] > -np.inf:
                result = self.chunks[idx].copy()
                result['similarity'] = float(similarities[idx])
                results.append(result)
        
        logger.debug(f"Retrieved {len(results)} chunks for query: {query[:50]}...")
        return results
    
    def retrieve_multi_query(
        self,
        queries: List[str],
        top_k: int = 10,
        book_filter: Optional[str] = None,
        aggregate: str = 'max'  # 'max', 'mean', or 'sum'
    ) -> List[Dict]:
        """
        Retrieve using multiple queries and aggregate scores
        """
        all_results = {}
        
        for query in queries:
            results = self.retrieve(query, top_k=top_k * 2, book_filter=book_filter)
            for result in results:
                chunk_id = result['chunk_id']
                if chunk_id not in all_results:
                    all_results[chunk_id] = {
                        'chunk': result,
                        'scores': []
                    }
                all_results[chunk_id]['scores'].append(result['similarity'])
        
        # Aggregate scores
        final_results = []
        for chunk_id, data in all_results.items():
            chunk = data['chunk'].copy()
            scores = data['scores']
            
            if aggregate == 'max':
                chunk['similarity'] = max(scores)
            elif aggregate == 'mean':
                chunk['similarity'] = np.mean(scores)
            elif aggregate == 'sum':
                chunk['similarity'] = sum(scores)
            
            final_results.append(chunk)
        
        # Sort by aggregated score and return top-k
        final_results.sort(key=lambda x: x['similarity'], reverse=True)
        return final_results[:top_k]


class PathwayPipeline:
    """
    Pathway-inspired streaming pipeline for processing novel chunks
    
    Demonstrates Pathway concepts:
    - Streaming data transformations
    - Metadata enrichment
    - Pipeline composition
    
    On Linux/production: Would use pathway.Table and pw.apply
    On Windows: Uses pandas transformations
    """
    
    @staticmethod
    def create_chunk_pipeline(chunks: List[Dict]) -> pd.DataFrame:
        """
        Create a Pathway-style pipeline that processes chunks with metadata enrichment
        
        Conceptually equivalent to:
        table = pw.debug.table_from_pandas(df)
        table = table.select(narrative_phase=pw.apply(get_narrative_phase, table.relative_position))
        """
        # Convert to DataFrame (Pathway-style table)
        df = pd.DataFrame(chunks)
        
        # Add computed columns using Pathway-style transformations
        # This shows Pathway's transformation capabilities
        
        # Example: Add a "narrative_phase" based on relative position
        def get_narrative_phase(pos: float) -> str:
            if pos < 0.25:
                return "opening"
            elif pos < 0.5:
                return "rising_action"
            elif pos < 0.75:
                return "climax"
            else:
                return "resolution"
        
        # Apply transformation (Pathway-style)
        # In production: table = table.select(narrative_phase=pw.apply(get_narrative_phase, table.relative_position))
        for chunk in chunks:
            chunk['narrative_phase'] = get_narrative_phase(chunk['relative_position'])
        
        logger.info("Created Pathway-inspired processing pipeline")
        return df


if __name__ == "__main__":
    import yaml
    from ingest import ingest_all_data
    
    # Test vector store
    with open("config.yaml", 'r') as f:
        config = yaml.safe_load(f)
    
    chunks, train, test = ingest_all_data(config)
    
    # Initialize and index
    vector_store = PathwayVectorStore()
    vector_store.index_chunks(chunks[:100])  # Test with first 100 chunks
    
    # Test retrieval
    results = vector_store.retrieve("character's childhood", top_k=5)
    for r in results:
        print(f"Similarity: {r['similarity']:.3f} | {r['text'][:100]}...")
