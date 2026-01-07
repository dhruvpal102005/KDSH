"""
Main Pipeline
End-to-end narrative consistency verification
"""

import os
import yaml
import pandas as pd
from pathlib import Path
from loguru import logger
from tqdm import tqdm
from typing import Dict

from ingest import ingest_all_data, DataLoader
from index import PathwayVectorStore
from claim_parser import ClaimDecomposer
from retrieval import EvidenceRetriever
from constraint_checker import ConstraintChecker
from predict import ConsistencyScorer, FailureCaseAnalyzer


class NarrativeConsistencyPipeline:
    """End-to-end pipeline for narrative consistency verification"""
    
    def __init__(self, config_path: str = "config.yaml"):
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Setup logging
        log_level = self.config['logging']['level']
        log_file = self.config['logging']['log_file']
        
        # Create output directory
        os.makedirs(self.config['data']['output_dir'], exist_ok=True)
        os.makedirs(self.config['data']['cache_dir'], exist_ok=True)
        
        logger.add(log_file, level=log_level)
        logger.info("Initialized Narrative Consistency Pipeline")
        
        # Initialize components
        self.vector_store = None
        self.claim_decomposer = None
        self.evidence_retriever = None
        self.constraint_checker = None
        self.consistency_scorer = None
        
    def setup(self):
        """Initialize all pipeline components"""
        logger.info("Setting up pipeline components...")
        
        # Load and index data
        logger.info("Loading and chunking novels...")
        self.chunks, self.train_df, self.test_df = ingest_all_data(self.config)
        
        # Initialize vector store
        logger.info("Initializing vector store...")
        self.vector_store = PathwayVectorStore(
            embedding_model_name=self.config['embedding']['model_name']
        )
        
        # Index chunks
        logger.info("Indexing novel chunks...")
        self.vector_store.index_chunks(
            self.chunks,
            batch_size=self.config['embedding']['batch_size']
        )
        
        # Initialize other components
        self.claim_decomposer = ClaimDecomposer(
            model_name=self.config['llm']['model_name'],
            use_local=self.config['llm']['use_local']
        )
        
        self.evidence_retriever = EvidenceRetriever(
            self.vector_store,
            self.config
        )
        
        self.constraint_checker = ConstraintChecker(self.config)
        self.consistency_scorer = ConsistencyScorer(self.config)
        
        logger.info("Pipeline setup complete!")
        
    def process_single_backstory(
        self,
        backstory_data: Dict,
        return_details: bool = False
    ) -> Dict:
        """
        Process a single backstory
        Returns prediction and rationale
        """
        # Step 1: Decompose backstory into claims
        claims = self.claim_decomposer.decompose(
            backstory_data['backstory_text'],
            backstory_data['character'],
            backstory_data['book_name']
        )
        
        if not claims:
            logger.warning(f"No claims extracted for backstory {backstory_data['id']}")
            return {
                'id': backstory_data['id'],
                'prediction': 1,  # Default to consistent if no claims
                'rationale': "No testable claims found in backstory"
            }
        
        # Step 2: Retrieve evidence for each claim
        evidence_map = self.evidence_retriever.retrieve_for_all_claims(claims)
        
        # Step 3: Check constraints for each claim
        all_claim_results = []
        for i, claim in enumerate(claims):
            evidence_passages = evidence_map.get(i, [])
            claim_result = self.constraint_checker.check_all_evidence(
                claim,
                evidence_passages
            )
            all_claim_results.append(claim_result)
        
        # Step 4: Score global consistency
        prediction, rationale, details = self.consistency_scorer.score_backstory(
            all_claim_results
        )
        
        result = {
            'id': backstory_data['id'],
            'prediction': prediction,
            'rationale': rationale
        }
        
        if return_details:
            result['details'] = details
            result['claims'] = claims
            result['claim_results'] = all_claim_results
        
        return result
    
    def run_on_dataset(
        self,
        dataset: pd.DataFrame,
        is_test: bool = False
    ) -> pd.DataFrame:
        """
        Run pipeline on entire dataset
        """
        results = []
        
        logger.info(f"Processing {len(dataset)} backstories...")
        
        for idx, row in tqdm(dataset.iterrows(), total=len(dataset)):
            backstory_data = DataLoader.parse_backstory(row)
            
            try:
                result = self.process_single_backstory(
                    backstory_data,
                    return_details=not is_test
                )
                results.append(result)
                
            except Exception as e:
                logger.error(f"Error processing backstory {backstory_data['id']}: {e}")
                results.append({
                    'id': backstory_data['id'],
                    'prediction': 1,  # Default to consistent on error
                    'rationale': f"Error: {str(e)}"
                })
        
        # Convert to DataFrame
        results_df = pd.DataFrame(results)
        
        return results_df
    
    def evaluate_on_train(self) -> Dict:
        """
        Evaluate on training data and compute metrics
        """
        logger.info("Evaluating on training data...")
        
        results_df = self.run_on_dataset(self.train_df, is_test=False)
        
        # Convert labels
        label_map = {'consistent': 1, 'contradict': 0}
        true_labels = self.train_df['label'].map(label_map).values
        predictions = results_df['prediction'].values
        
        # Compute metrics
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
        
        accuracy = accuracy_score(true_labels, predictions)
        precision = precision_score(true_labels, predictions, zero_division=0)
        recall = recall_score(true_labels, predictions, zero_division=0)
        f1 = f1_score(true_labels, predictions, zero_division=0)
        cm = confusion_matrix(true_labels, predictions)
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': cm.tolist()
        }
        
        logger.info(f"Training Metrics:")
        logger.info(f"  Accuracy:  {accuracy:.4f}")
        logger.info(f"  Precision: {precision:.4f}")
        logger.info(f"  Recall:    {recall:.4f}")
        logger.info(f"  F1 Score:  {f1:.4f}")
        
        # Analyze failures
        failures = []
        for idx, row in self.train_df.iterrows():
            if predictions[idx] != true_labels[idx]:
                failure_analysis = FailureCaseAnalyzer.analyze_failure(
                    DataLoader.parse_backstory(row),
                    predictions[idx],
                    true_labels[idx],
                    results_df.iloc[idx].get('details', {})
                )
                failures.append(failure_analysis)
        
        logger.info(f"Failure cases: {len(failures)}")
        
        return {
            'metrics': metrics,
            'results': results_df,
            'failures': failures
        }
    
    def predict_on_test(self) -> pd.DataFrame:
        """
        Generate predictions for test data
        """
        logger.info("Generating predictions for test data...")
        
        results_df = self.run_on_dataset(self.test_df, is_test=True)
        
        # Save results
        output_path = os.path.join(
            self.config['data']['output_dir'],
            'results.csv'
        )
        
        # Format for submission
        submission_df = results_df[['id', 'prediction']].copy()
        submission_df.to_csv(output_path, index=False)
        
        logger.info(f"Saved predictions to {output_path}")
        
        return results_df


def main():
    """Main execution function"""
    logger.info("="*60)
    logger.info("Narrative Consistency Verification System")
    logger.info("Kharagpur Data Science Hackathon 2026 - Track A")
    logger.info("="*60)
    
    # Initialize pipeline
    pipeline = NarrativeConsistencyPipeline()
    
    # Setup
    pipeline.setup()
    
    # Evaluate on training data
    eval_results = pipeline.evaluate_on_train()
    
    # Save evaluation results
    eval_path = os.path.join(pipeline.config['data']['output_dir'], 'train_evaluation.csv')
    eval_results['results'].to_csv(eval_path, index=False)
    logger.info(f"Saved training evaluation to {eval_path}")
    
    # Generate test predictions
    test_results = pipeline.predict_on_test()
    
    logger.info("Pipeline execution complete!")
    logger.info(f"Final accuracy on training: {eval_results['metrics']['accuracy']:.4f}")


if __name__ == "__main__":
    main()
