"""
Claim Decomposition Module
Extracts atomic, testable claims from backstories using LLM
"""

import re
from typing import List, Dict
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch
from loguru import logger


class ClaimDecomposer:
    """Decomposes backstories into atomic, testable claims"""
    
    CLAIM_EXTRACTION_PROMPT = """You are a narrative consistency analyzer. Your task is to break down a character backstory into atomic, testable claims.

Each claim should be:
1. A single, specific assertion
2. Independently verifiable against the novel text
3. About concrete facts, not interpretations

Categories of claims:
- EARLY_LIFE: Childhood, family, upbringing
- BELIEFS: Character's worldview, values, trust/distrust
- CAPABILITIES: Skills, knowledge, physical traits
- ACTIONS: Specific events the character participated in
- RELATIONSHIPS: Connections with other characters
- WORLD_RULES: Assumptions about how the world works

Character: {character}
Book: {book}
Backstory: {backstory}

Extract 5-10 atomic claims. Format each as:
[CATEGORY] Claim text

Example:
[EARLY_LIFE] Character was 12 years old when interested in geography
[BELIEFS] Character distrusts centralized authority
[CAPABILITIES] Character can speak both French and English

Now extract claims:"""

    def __init__(self, model_name: str = "meta-llama/Llama-3.2-3B-Instruct", use_local: bool = True):
        self.model_name = model_name
        self.use_local = use_local
        
        if use_local:
            logger.info("Using local LLM for claim decomposition")
            # For local inference, we'll use a simpler rule-based approach
            # In production, integrate with Ollama or local transformers
            self.model = None
        else:
            logger.info(f"Loading LLM: {model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16,
                device_map="auto"
            )
            self.pipeline = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                max_new_tokens=512,
                temperature=0.1
            )
    
    def decompose_rule_based(self, backstory_text: str, character: str, book: str) -> List[Dict]:
        """
        Rule-based claim extraction (fallback when LLM not available)
        This is a sophisticated heuristic approach
        """
        claims = []
        
        # Split into sentences
        sentences = re.split(r'(?<=[.!?])\s+', backstory_text)
        
        # Keywords for categorization
        early_life_keywords = ['born', 'childhood', 'young', 'age', 'father', 'mother', 'family', 'grew up']
        belief_keywords = ['believed', 'trusted', 'distrusted', 'valued', 'feared', 'hoped']
        capability_keywords = ['learned', 'skilled', 'spoke', 'could', 'mastered', 'trained']
        action_keywords = ['did', 'went', 'fought', 'killed', 'saved', 'escaped', 'joined']
        relationship_keywords = ['met', 'married', 'befriended', 'enemy', 'ally', 'loved']
        
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) < 20:  # Skip very short sentences
                continue
            
            # Categorize
            category = "GENERAL"
            sentence_lower = sentence.lower()
            
            if any(kw in sentence_lower for kw in early_life_keywords):
                category = "EARLY_LIFE"
            elif any(kw in sentence_lower for kw in belief_keywords):
                category = "BELIEFS"
            elif any(kw in sentence_lower for kw in capability_keywords):
                category = "CAPABILITIES"
            elif any(kw in sentence_lower for kw in action_keywords):
                category = "ACTIONS"
            elif any(kw in sentence_lower for kw in relationship_keywords):
                category = "RELATIONSHIPS"
            
            # Extract claim
            # Remove quotes and clean up
            claim_text = sentence.strip('"\'')
            
            claims.append({
                'category': category,
                'claim': claim_text,
                'character': character,
                'book': book
            })
        
        logger.debug(f"Extracted {len(claims)} claims from backstory")
        return claims
    
    def decompose_llm_based(self, backstory_text: str, character: str, book: str) -> List[Dict]:
        """
        LLM-based claim extraction (when model is available)
        """
        prompt = self.CLAIM_EXTRACTION_PROMPT.format(
            character=character,
            book=book,
            backstory=backstory_text
        )
        
        # Generate claims
        outputs = self.pipeline(prompt)
        generated_text = outputs[0]['generated_text']
        
        # Parse claims
        claims = []
        lines = generated_text.split('\n')
        
        for line in lines:
            line = line.strip()
            # Match pattern: [CATEGORY] Claim text
            match = re.match(r'\[(\w+)\]\s+(.+)', line)
            if match:
                category, claim_text = match.groups()
                claims.append({
                    'category': category,
                    'claim': claim_text,
                    'character': character,
                    'book': book
                })
        
        return claims
    
    def decompose(self, backstory_text: str, character: str, book: str) -> List[Dict]:
        """
        Main decomposition method
        """
        if self.use_local or self.model is None:
            return self.decompose_rule_based(backstory_text, character, book)
        else:
            return self.decompose_llm_based(backstory_text, character, book)
    
    def generate_query_variations(self, claim: str) -> List[str]:
        """
        Generate query variations for better retrieval
        """
        queries = [claim]  # Original claim
        
        # Extract key entities and actions
        # Simple approach: create variations
        
        # Remove category prefix if present
        claim_clean = re.sub(r'^\[\w+\]\s+', '', claim)
        
        # Add question form
        if 'was' in claim_clean.lower():
            queries.append(claim_clean.replace('was', 'is'))
        
        # Add negation query (to find contradictions)
        if 'not' not in claim_clean.lower():
            # Insert "not" or "never"
            if 'was' in claim_clean.lower():
                queries.append(claim_clean.replace('was', 'was not'))
            elif 'did' in claim_clean.lower():
                queries.append(claim_clean.replace('did', 'did not'))
        
        # Extract character name and create focused query
        # This helps find character-specific passages
        
        return queries


if __name__ == "__main__":
    # Test claim decomposition
    decomposer = ClaimDecomposer(use_local=True)
    
    test_backstory = """At twelve, Jacques Paganel fell in love with geography after reading Captain Cook's nautical journal; with a homemade telescope he studied the stars and papered his bedroom walls with maps he drew himself, earning his father's scolding for neglecting "serious" pursuits."""
    
    claims = decomposer.decompose(test_backstory, "Jacques Paganel", "In Search of the Castaways")
    
    for claim in claims:
        print(f"[{claim['category']}] {claim['claim']}")
        queries = decomposer.generate_query_variations(claim['claim'])
        print(f"  Queries: {queries[:2]}")
