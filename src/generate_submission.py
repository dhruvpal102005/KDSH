"""
Final Submission Script
Generates predictions for test.csv with optimized settings
"""

import os
import yaml
import pandas as pd
from loguru import logger

logger.info("="*60)
logger.info("HACKATHON SUBMISSION - Final Predictions")
logger.info("="*60)

# Load config
config_path = os.path.join(os.path.dirname(__file__), '..', 'config.yaml')
with open(config_path, 'r') as f:
    config = yaml.safe_load(f)

# Update paths
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
config['data']['books_dir'] = os.path.join(base_dir, config['data']['books_dir'])
config['data']['train_csv'] = os.path.join(base_dir, config['data']['train_csv'])
config['data']['test_csv'] = os.path.join(base_dir, config['data']['test_csv'])
config['data']['output_dir'] = os.path.join(base_dir, config['data']['output_dir'])
os.makedirs(config['data']['output_dir'], exist_ok=True)

# Optimize settings for better accuracy
config['retrieval']['min_similarity'] = 0.1  # Lower threshold
config['retrieval']['top_k'] = 15  # More passages

logger.info("\n[Step 1/5] Loading data...")
from ingest import ingest_all_data
chunks, train_df, test_df = ingest_all_data(config)
logger.success(f"✓ Loaded {len(chunks)} chunks, {len(test_df)} test examples")

logger.info("\n[Step 2/5] Initializing vector store...")
from index import PathwayVectorStore
vector_store = PathwayVectorStore(config['embedding']['model_name'])

# Index ALL chunks for best accuracy
logger.info("\n[Step 3/5] Indexing ALL novel chunks (this may take 10-15 minutes)...")
vector_store.index_chunks(chunks, batch_size=16)
logger.success(f"✓ Indexed {len(chunks)} chunks")

logger.info("\n[Step 4/5] Processing test examples...")
from claim_parser import ClaimDecomposer
from retrieval import EvidenceRetriever
from constraint_checker import ConstraintChecker
from predict import ConsistencyScorer

decomposer = ClaimDecomposer(use_local=True)
retriever = EvidenceRetriever(vector_store, config)
checker = ConstraintChecker(config)
scorer = ConsistencyScorer(config)

results = []

for idx, row in test_df.iterrows():
    logger.info(f"Processing test example {idx+1}/{len(test_df)}...")
    
    backstory_text = row['content']
    character = row['char']
    book_name = row['book_name']
    
    # Decompose into claims
    claims = decomposer.decompose(backstory_text, character, book_name)
    
    # Retrieve evidence (no book filter for better retrieval)
    evidence_map = {}
    for i, claim in enumerate(claims):
        # Remove book filter to search all chunks
        from claim_parser import ClaimDecomposer
        temp_decomposer = ClaimDecomposer(use_local=True)
        queries = temp_decomposer.generate_query_variations(claim['claim'])
        
        # Retrieve without book filter
        passages = vector_store.retrieve_multi_query(
            queries=queries,
            top_k=config['retrieval']['top_k'],
            book_filter=None,  # Search all books
            aggregate='max'
        )
        evidence_map[i] = passages
    
    # Check constraints
    all_claim_results = []
    for i, claim in enumerate(claims):
        evidence_passages = evidence_map.get(i, [])[:10]
        claim_result = checker.check_all_evidence(claim, evidence_passages)
        all_claim_results.append(claim_result)
    
    # Score consistency
    prediction, rationale, details = scorer.score_backstory(all_claim_results)
    
    results.append({
        'id': row['id'],
        'prediction': prediction
    })
    
    logger.info(f"  Prediction: {prediction}")

logger.info("\n[Step 5/5] Saving final results...")
results_df = pd.DataFrame(results)

# Save final submission file
output_path = os.path.join(config['data']['output_dir'], "results.csv")
results_df.to_csv(output_path, index=False)
logger.success(f"✓ Saved final predictions to {output_path}")

logger.info("\n" + "="*60)
logger.info("SUBMISSION FILE READY!")
logger.info("="*60)
logger.info(f"\nGenerated predictions for {len(results_df)} test examples")
logger.info(f"Output file: {output_path}")
logger.info(f"\nPrediction distribution:")
logger.info(f"  Consistent (1): {(results_df['prediction'] == 1).sum()}")
logger.info(f"  Inconsistent (0): {(results_df['prediction'] == 0).sum()}")
