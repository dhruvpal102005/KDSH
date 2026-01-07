"""
Evidence Retrieval Module
Retrieves and ranks relevant passages for each claim
"""

from typing import List, Dict, Tuple
import numpy as np
from loguru import logger


class EvidenceRetriever:
    """Retrieves evidence passages for claims from the vector store"""
    
    def __init__(self, vector_store, config: Dict):
        self.vector_store = vector_store
        self.top_k = config['retrieval']['top_k']
        self.min_similarity = config['retrieval']['min_similarity']
        self.temporal_weight = config['retrieval']['temporal_weight']
        
    def retrieve_for_claim(
        self,
        claim: Dict,
        use_multi_query: bool = True
    ) -> List[Dict]:
        """
        Retrieve evidence passages for a single claim
        """
        claim_text = claim['claim']
        book_name = claim['book']
        
        if use_multi_query:
            # Generate query variations
            from claim_parser import ClaimDecomposer
            decomposer = ClaimDecomposer(use_local=True)
            queries = decomposer.generate_query_variations(claim_text)
            
            # Retrieve using multiple queries
            results = self.vector_store.retrieve_multi_query(
                queries=queries,
                top_k=self.top_k,
                book_filter=book_name,
                aggregate='max'
            )
        else:
            # Single query retrieval
            results = self.vector_store.retrieve(
                query=claim_text,
                top_k=self.top_k,
                book_filter=book_name,
                min_similarity=self.min_similarity
            )
        
        # Filter and rank results
        filtered_results = self._filter_evidence(results, claim)
        ranked_results = self._rank_evidence(filtered_results, claim)
        
        return ranked_results
    
    def _filter_evidence(self, passages: List[Dict], claim: Dict) -> List[Dict]:
        """
        Filter passages to prefer those with:
        - Key decisions
        - Character intent
        - Irreversible actions
        """
        filtered = []
        
        # Keywords indicating important narrative moments
        decision_keywords = [
            'decided', 'chose', 'refused', 'accepted', 'agreed',
            'vowed', 'swore', 'promised', 'determined'
        ]
        
        action_keywords = [
            'killed', 'saved', 'destroyed', 'created', 'married',
            'betrayed', 'escaped', 'captured', 'died', 'born'
        ]
        
        intent_keywords = [
            'wanted', 'hoped', 'feared', 'believed', 'trusted',
            'distrusted', 'loved', 'hated', 'desired'
        ]
        
        for passage in passages:
            text_lower = passage['text'].lower()
            
            # Score based on keyword presence
            decision_score = sum(1 for kw in decision_keywords if kw in text_lower)
            action_score = sum(1 for kw in action_keywords if kw in text_lower)
            intent_score = sum(1 for kw in intent_keywords if kw in text_lower)
            
            importance_score = decision_score * 2 + action_score * 3 + intent_score
            
            passage['importance_score'] = importance_score
            filtered.append(passage)
        
        return filtered
    
    def _rank_evidence(self, passages: List[Dict], claim: Dict) -> List[Dict]:
        """
        Rank passages by combined score:
        - Semantic similarity
        - Importance score
        - Temporal relevance (for temporal claims)
        """
        for passage in passages:
            # Combine scores
            similarity = passage['similarity']
            importance = passage.get('importance_score', 0)
            
            # Normalize importance (0-1 scale)
            max_importance = max(p.get('importance_score', 0) for p in passages)
            norm_importance = importance / max_importance if max_importance > 0 else 0
            
            # Combined score
            combined_score = (
                0.6 * similarity +
                0.4 * norm_importance
            )
            
            passage['combined_score'] = combined_score
        
        # Sort by combined score
        passages.sort(key=lambda x: x['combined_score'], reverse=True)
        
        return passages
    
    def retrieve_for_all_claims(
        self,
        claims: List[Dict],
        use_multi_query: bool = True
    ) -> Dict[int, List[Dict]]:
        """
        Retrieve evidence for all claims
        Returns: Dict mapping claim_index -> evidence_passages
        """
        evidence_map = {}
        
        for i, claim in enumerate(claims):
            logger.debug(f"Retrieving evidence for claim {i+1}/{len(claims)}")
            evidence = self.retrieve_for_claim(claim, use_multi_query)
            evidence_map[i] = evidence
        
        logger.info(f"Retrieved evidence for {len(claims)} claims")
        return evidence_map


class TemporalConsistencyTracker:
    """Tracks consistency of claims across narrative timeline"""
    
    @staticmethod
    def check_temporal_consistency(
        claim: Dict,
        evidence_passages: List[Dict]
    ) -> Dict:
        """
        Check if evidence is consistent across time
        Returns temporal analysis
        """
        # Group passages by narrative phase
        phases = {
            'opening': [],
            'rising_action': [],
            'climax': [],
            'resolution': []
        }
        
        for passage in evidence_passages:
            phase = passage.get('narrative_phase', 'unknown')
            if phase in phases:
                phases[phase].append(passage)
        
        # Analyze consistency across phases
        analysis = {
            'phases_covered': [p for p, passages in phases.items() if passages],
            'early_evidence_count': len(phases['opening']),
            'late_evidence_count': len(phases['resolution']),
            'temporal_spread': len([p for p, passages in phases.items() if passages])
        }
        
        return analysis


if __name__ == "__main__":
    import yaml
    from ingest import ingest_all_data
    from index import PathwayVectorStore
    from claim_parser import ClaimDecomposer
    
    # Test retrieval
    with open("config.yaml", 'r') as f:
        config = yaml.safe_load(f)
    
    chunks, train, test = ingest_all_data(config)
    
    # Index chunks
    vector_store = PathwayVectorStore()
    vector_store.index_chunks(chunks[:200])
    
    # Decompose a backstory
    decomposer = ClaimDecomposer(use_local=True)
    test_backstory = train.iloc[0]['content']
    claims = decomposer.decompose(
        test_backstory,
        train.iloc[0]['char'],
        train.iloc[0]['book_name']
    )
    
    # Retrieve evidence
    retriever = EvidenceRetriever(vector_store, config)
    evidence_map = retriever.retrieve_for_all_claims(claims)
    
    print(f"Retrieved evidence for {len(evidence_map)} claims")
    for i, evidence in evidence_map.items():
        print(f"\nClaim {i}: {claims[i]['claim'][:80]}...")
        print(f"  Found {len(evidence)} evidence passages")
        if evidence:
            print(f"  Top passage (score={evidence[0]['combined_score']:.3f}):")
            print(f"    {evidence[0]['text'][:150]}...")
