"""
Constraint Checker Module
Classifies evidence as SUPPORTS/CONTRADICTS/NEUTRAL and scores contradictions
"""

import re
from typing import List, Dict, Tuple
import numpy as np
from loguru import logger


class ConstraintChecker:
    """Checks if evidence supports or contradicts claims"""
    
    def __init__(self, config: Dict):
        self.contradiction_threshold = config['constraint_checker']['contradiction_threshold']
        self.support_threshold = config['constraint_checker']['support_threshold']
        self.temporal_recurrence_weight = config['constraint_checker']['temporal_recurrence_weight']
        
    def classify_evidence(
        self,
        claim: Dict,
        passage: Dict
    ) -> Tuple[str, float, str]:
        """
        Classify a (claim, passage) pair
        Returns: (label, confidence, explanation)
        label: 'SUPPORTS', 'CONTRADICTS', 'NEUTRAL'
        """
        claim_text = claim['claim'].lower()
        passage_text = passage['text'].lower()
        
        # Extract key components from claim
        claim_analysis = self._analyze_claim(claim_text)
        passage_analysis = self._analyze_passage(passage_text)
        
        # Check for explicit contradictions
        contradiction_signals = self._detect_contradictions(
            claim_analysis,
            passage_analysis,
            claim_text,
            passage_text
        )
        
        # Check for support signals
        support_signals = self._detect_support(
            claim_analysis,
            passage_analysis,
            claim_text,
            passage_text
        )
        
        # Determine classification
        if contradiction_signals['score'] > self.contradiction_threshold:
            return (
                'CONTRADICTS',
                contradiction_signals['score'],
                contradiction_signals['explanation']
            )
        elif support_signals['score'] > self.support_threshold:
            return (
                'SUPPORTS',
                support_signals['score'],
                support_signals['explanation']
            )
        else:
            return (
                'NEUTRAL',
                max(contradiction_signals['score'], support_signals['score']),
                "Insufficient evidence for clear classification"
            )
    
    def _analyze_claim(self, claim_text: str) -> Dict:
        """Extract key components from claim"""
        analysis = {
            'negations': [],
            'actions': [],
            'attributes': [],
            'temporal_markers': []
        }
        
        # Detect negations
        negation_patterns = [
            r'\b(never|not|no|without|refused|avoided|distrusted)\b',
            r'\b(lack|absence|unable|cannot|could not)\b'
        ]
        for pattern in negation_patterns:
            matches = re.findall(pattern, claim_text)
            analysis['negations'].extend(matches)
        
        # Extract actions (verbs)
        action_patterns = [
            r'\b(killed|saved|married|escaped|joined|fought|learned|studied)\b',
            r'\b(was|were|had|did|made|took|gave|saw)\b'
        ]
        for pattern in action_patterns:
            matches = re.findall(pattern, claim_text)
            analysis['actions'].extend(matches)
        
        # Extract temporal markers
        temporal_patterns = [
            r'\b(at \w+ years?|when|before|after|during|since|until)\b',
            r'\b(childhood|youth|young|old|early|late)\b'
        ]
        for pattern in temporal_patterns:
            matches = re.findall(pattern, claim_text)
            analysis['temporal_markers'].extend(matches)
        
        return analysis
    
    def _analyze_passage(self, passage_text: str) -> Dict:
        """Extract key components from passage"""
        # Similar to claim analysis
        return self._analyze_claim(passage_text)
    
    def _detect_contradictions(
        self,
        claim_analysis: Dict,
        passage_analysis: Dict,
        claim_text: str,
        passage_text: str
    ) -> Dict:
        """
        Detect contradiction signals
        Returns: {'score': float, 'explanation': str}
        """
        score = 0.0
        explanations = []
        
        # 1. Negation mismatch
        # If claim says "never X" but passage shows "did X"
        claim_negations = claim_analysis['negations']
        passage_actions = passage_analysis['actions']
        
        if claim_negations:
            # Check if passage contradicts the negation
            for neg in claim_negations:
                if neg in ['never', 'not', 'refused', 'avoided']:
                    # Look for opposite action in passage
                    # This is a simplified heuristic
                    if any(action in passage_text for action in ['did', 'was', 'had']):
                        score += 0.3
                        explanations.append(f"Claim contains negation '{neg}' but passage suggests opposite")
        
        # 2. Direct contradiction keywords
        contradiction_pairs = [
            ('never', 'always'),
            ('trusted', 'distrusted'),
            ('loved', 'hated'),
            ('peaceful', 'violent'),
            ('educated', 'uneducated'),
            ('rich', 'poor')
        ]
        
        for word1, word2 in contradiction_pairs:
            if (word1 in claim_text and word2 in passage_text) or \
               (word2 in claim_text and word1 in passage_text):
                score += 0.4
                explanations.append(f"Direct contradiction: '{word1}' vs '{word2}'")
        
        # 3. Action contradiction
        # If claim says "avoided violence" but passage shows "killed"
        violence_avoidance = any(phrase in claim_text for phrase in [
            'avoided violence', 'peaceful', 'non-violent', 'refused to kill'
        ])
        violence_action = any(phrase in passage_text for phrase in [
            'killed', 'murdered', 'slaughtered', 'executed', 'pulled the trigger'
        ])
        
        if violence_avoidance and violence_action:
            score += 0.6
            explanations.append("Claim suggests violence avoidance but passage shows violent action")
        
        # 4. Temporal impossibility
        # Check for age/time contradictions
        age_pattern_claim = re.search(r'(\d+)\s*years?\s*old', claim_text)
        age_pattern_passage = re.search(r'(\d+)\s*years?\s*old', passage_text)
        
        if age_pattern_claim and age_pattern_passage:
            claim_age = int(age_pattern_claim.group(1))
            passage_age = int(age_pattern_passage.group(1))
            if abs(claim_age - passage_age) > 5:  # Significant age difference
                score += 0.5
                explanations.append(f"Age mismatch: claim mentions {claim_age}, passage mentions {passage_age}")
        
        # Normalize score
        score = min(score, 1.0)
        
        explanation = "; ".join(explanations) if explanations else "No clear contradiction"
        
        return {'score': score, 'explanation': explanation}
    
    def _detect_support(
        self,
        claim_analysis: Dict,
        passage_analysis: Dict,
        claim_text: str,
        passage_text: str
    ) -> Dict:
        """
        Detect support signals
        Returns: {'score': float, 'explanation': str}
        """
        score = 0.0
        explanations = []
        
        # 1. Shared actions
        claim_actions = set(claim_analysis['actions'])
        passage_actions = set(passage_analysis['actions'])
        shared_actions = claim_actions & passage_actions
        
        if shared_actions:
            score += 0.3 * len(shared_actions)
            explanations.append(f"Shared actions: {', '.join(list(shared_actions)[:3])}")
        
        # 2. Consistent temporal markers
        claim_temporal = set(claim_analysis['temporal_markers'])
        passage_temporal = set(passage_analysis['temporal_markers'])
        shared_temporal = claim_temporal & passage_temporal
        
        if shared_temporal:
            score += 0.2
            explanations.append(f"Consistent temporal context")
        
        # 3. Direct textual overlap (n-gram matching)
        # Extract key phrases (3-grams)
        claim_words = claim_text.split()
        passage_words = passage_text.split()
        
        claim_trigrams = set([' '.join(claim_words[i:i+3]) for i in range(len(claim_words)-2)])
        passage_trigrams = set([' '.join(passage_words[i:i+3]) for i in range(len(passage_words)-2)])
        
        overlap = claim_trigrams & passage_trigrams
        if overlap:
            score += 0.4
            explanations.append(f"Direct textual overlap found")
        
        # Normalize score
        score = min(score, 1.0)
        
        explanation = "; ".join(explanations) if explanations else "No clear support"
        
        return {'score': score, 'explanation': explanation}
    
    def check_all_evidence(
        self,
        claim: Dict,
        evidence_passages: List[Dict]
    ) -> Dict:
        """
        Check all evidence for a claim
        Returns aggregated results
        """
        results = {
            'claim': claim,
            'supports': [],
            'contradicts': [],
            'neutral': [],
            'strongest_contradiction': None,
            'strongest_support': None
        }
        
        for passage in evidence_passages:
            label, confidence, explanation = self.classify_evidence(claim, passage)
            
            evidence_result = {
                'passage': passage,
                'label': label,
                'confidence': confidence,
                'explanation': explanation
            }
            
            if label == 'SUPPORTS':
                results['supports'].append(evidence_result)
                if not results['strongest_support'] or \
                   confidence > results['strongest_support']['confidence']:
                    results['strongest_support'] = evidence_result
                    
            elif label == 'CONTRADICTS':
                results['contradicts'].append(evidence_result)
                if not results['strongest_contradiction'] or \
                   confidence > results['strongest_contradiction']['confidence']:
                    results['strongest_contradiction'] = evidence_result
                    
            else:
                results['neutral'].append(evidence_result)
        
        return results


if __name__ == "__main__":
    # Test constraint checker
    checker = ConstraintChecker({
        'constraint_checker': {
            'contradiction_threshold': 0.7,
            'support_threshold': 0.6,
            'temporal_recurrence_weight': 0.4
        }
    })
    
    test_claim = {
        'claim': 'Character avoided violence and never killed anyone',
        'category': 'BELIEFS'
    }
    
    test_passage_contradict = {
        'text': 'I pulled the trigger before he finished speaking. The man fell dead at my feet.',
        'similarity': 0.8
    }
    
    test_passage_support = {
        'text': 'He refused to take up arms, choosing instead to flee from the conflict.',
        'similarity': 0.7
    }
    
    label1, conf1, exp1 = checker.classify_evidence(test_claim, test_passage_contradict)
    print(f"Contradiction test: {label1} (confidence={conf1:.3f})")
    print(f"  Explanation: {exp1}\n")
    
    label2, conf2, exp2 = checker.classify_evidence(test_claim, test_passage_support)
    print(f"Support test: {label2} (confidence={conf2:.3f})")
    print(f"  Explanation: {exp2}")
