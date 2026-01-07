"""
Prediction Module
Global consistency scoring and binary classification
"""

from typing import List, Dict, Tuple
import numpy as np
from loguru import logger


class ConsistencyScorer:
    """Scores global consistency and generates predictions"""
    
    def __init__(self, config: Dict):
        self.strong_threshold = config['scoring']['strong_contradiction_threshold']
        self.moderate_threshold = config['scoring']['moderate_contradiction_threshold']
        self.min_contradictions = config['scoring']['min_contradictions_for_reject']
        self.weak_accumulation = config['scoring']['weak_contradiction_accumulation']
        
    def score_backstory(
        self,
        all_claim_results: List[Dict]
    ) -> Tuple[int, str, Dict]:
        """
        Score overall backstory consistency
        Returns: (prediction, rationale, details)
        prediction: 0 (inconsistent) or 1 (consistent)
        """
        # Aggregate contradictions
        strong_contradictions = []
        moderate_contradictions = []
        weak_contradictions = []
        
        for claim_result in all_claim_results:
            if not claim_result['strongest_contradiction']:
                continue
                
            contradiction = claim_result['strongest_contradiction']
            confidence = contradiction['confidence']
            
            if confidence >= self.strong_threshold:
                strong_contradictions.append({
                    'claim': claim_result['claim'],
                    'evidence': contradiction,
                    'type': 'strong'
                })
            elif confidence >= self.moderate_threshold:
                moderate_contradictions.append({
                    'claim': claim_result['claim'],
                    'evidence': contradiction,
                    'type': 'moderate'
                })
            else:
                weak_contradictions.append({
                    'claim': claim_result['claim'],
                    'evidence': contradiction,
                    'type': 'weak'
                })
        
        # Decision logic
        prediction = 1  # Default: consistent
        rationale_parts = []
        
        # Rule 1: Any strong contradiction → inconsistent
        if len(strong_contradictions) >= self.min_contradictions:
            prediction = 0
            # Generate rationale from strongest contradiction
            strongest = max(strong_contradictions, key=lambda x: x['evidence']['confidence'])
            rationale_parts.append(
                f"Strong contradiction found: {strongest['claim']['claim'][:80]}. "
                f"{strongest['evidence']['explanation']}"
            )
        
        # Rule 2: Multiple moderate contradictions → inconsistent
        elif len(moderate_contradictions) >= self.weak_accumulation:
            prediction = 0
            rationale_parts.append(
                f"Multiple moderate contradictions ({len(moderate_contradictions)}) "
                f"accumulate to reject backstory"
            )
        
        # Rule 3: Otherwise → consistent
        else:
            rationale_parts.append(
                f"No strong contradictions found. Backstory is consistent with novel."
            )
        
        # Add supporting evidence if consistent
        if prediction == 1:
            support_count = sum(
                len(cr['supports']) for cr in all_claim_results
            )
            if support_count > 0:
                rationale_parts.append(
                    f"Found {support_count} supporting passages across claims."
                )
        
        rationale = " ".join(rationale_parts)
        
        # Detailed breakdown
        details = {
            'strong_contradictions': len(strong_contradictions),
            'moderate_contradictions': len(moderate_contradictions),
            'weak_contradictions': len(weak_contradictions),
            'total_claims': len(all_claim_results),
            'contradiction_details': strong_contradictions + moderate_contradictions
        }
        
        logger.info(
            f"Prediction: {prediction} | "
            f"Strong: {len(strong_contradictions)} | "
            f"Moderate: {len(moderate_contradictions)}"
        )
        
        return prediction, rationale, details
    
    def generate_evidence_rationale(
        self,
        details: Dict,
        max_length: int = 200
    ) -> str:
        """
        Generate concise evidence-based rationale (1-3 lines)
        """
        if details['strong_contradictions'] > 0:
            # Get the strongest contradiction
            contradictions = details['contradiction_details']
            strongest = max(contradictions, key=lambda x: x['evidence']['confidence'])
            
            claim_text = strongest['claim']['claim'][:60]
            passage_text = strongest['evidence']['passage']['text'][:80]
            
            rationale = (
                f"Claim '{claim_text}...' contradicted by passage: "
                f"'{passage_text}...'"
            )
        elif details['moderate_contradictions'] >= 2:
            rationale = (
                f"{details['moderate_contradictions']} moderate contradictions "
                f"across different claims indicate inconsistency"
            )
        else:
            rationale = "All claims are consistent with novel narrative"
        
        # Truncate if needed
        if len(rationale) > max_length:
            rationale = rationale[:max_length-3] + "..."
        
        return rationale


class FailureCaseAnalyzer:
    """Analyzes and categorizes failure cases"""
    
    @staticmethod
    def analyze_failure(
        backstory: Dict,
        prediction: int,
        true_label: int,
        details: Dict
    ) -> Dict:
        """
        Analyze why prediction failed
        """
        if prediction == true_label:
            return {'is_failure': False}
        
        failure_type = None
        explanation = ""
        
        if prediction == 0 and true_label == 1:
            # False negative: predicted inconsistent but actually consistent
            failure_type = "false_negative"
            explanation = "System over-detected contradictions. Possible causes: "
            
            if details['moderate_contradictions'] > details['strong_contradictions']:
                explanation += "Weak contradictions accumulated. "
            
            explanation += "May involve: unreliable narrator, character development, or symbolic language."
            
        elif prediction == 1 and true_label == 0:
            # False positive: predicted consistent but actually inconsistent
            failure_type = "false_positive"
            explanation = "System missed contradictions. Possible causes: "
            explanation += "Subtle logical inconsistency, distant narrative references, or implicit contradictions."
        
        return {
            'is_failure': True,
            'failure_type': failure_type,
            'explanation': explanation,
            'details': details
        }


if __name__ == "__main__":
    # Test scorer
    scorer = ConsistencyScorer({
        'scoring': {
            'strong_contradiction_threshold': 0.8,
            'moderate_contradiction_threshold': 0.6,
            'min_contradictions_for_reject': 1,
            'weak_contradiction_accumulation': 2
        }
    })
    
    # Mock claim results
    test_results = [
        {
            'claim': {'claim': 'Character avoided violence'},
            'supports': [],
            'contradicts': [
                {
                    'confidence': 0.9,
                    'explanation': 'Passage shows character killed someone',
                    'passage': {'text': 'I pulled the trigger...'}
                }
            ],
            'strongest_contradiction': {
                'confidence': 0.9,
                'explanation': 'Passage shows character killed someone',
                'passage': {'text': 'I pulled the trigger...'}
            }
        }
    ]
    
    prediction, rationale, details = scorer.score_backstory(test_results)
    print(f"Prediction: {prediction}")
    print(f"Rationale: {rationale}")
    print(f"Details: {details}")
