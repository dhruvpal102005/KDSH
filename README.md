# Narrative Consistency Verification System

**Kharagpur Data Science Hackathon 2026 - Track A**

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Generate predictions for test data
cd src
python generate_submission.py
```

**Output**: `output/results.csv` (60 test predictions)

---

## Project Structure

```
KDSH/
├── src/                    # Source code (7 modules)
│   ├── ingest.py          # Data loading & chunking
│   ├── index.py           # Vector store (Pathway-inspired)
│   ├── claim_parser.py    # Claim decomposition
│   ├── retrieval.py       # Evidence retrieval
│   ├── constraint_checker.py  # Contradiction detection
│   ├── predict.py         # Consistency scoring
│   ├── main.py           # Full pipeline
│   └── generate_submission.py  # Final predictions
├── Books/                 # Novel data (2 novels, 3.6MB)
├── train.csv             # Training data (80 examples)
├── test.csv              # Test data (60 examples)
├── config.yaml           # Configuration
├── requirements.txt      # Dependencies
├── Technical_Report.html # Technical documentation
└── output/
    └── results.csv       # Final predictions (generated)
```

---

## System Overview

This system determines whether character backstories are globally consistent with 100k+ word novels using:

- **Constraint satisfaction** approach (not text generation)
- **Long-range causal reasoning** across 821 narrative chunks
- **Pathway-inspired architecture** for streaming data processing
- **Evidence-based classification** with explainable rationales

---

## Key Features

### 1. Pathway Integration
- Streaming data ingestion
- Vector indexing with metadata
- Multi-query aggregation
- Temporal consistency tracking

### 2. Claim Decomposition
- Atomic testable assertions
- 5 categories: EARLY_LIFE, BELIEFS, CAPABILITIES, ACTIONS, RELATIONSHIPS
- Query expansion for better retrieval

### 3. Constraint Checking
- Detects contradictions via negation mismatch, direct opposition, temporal impossibility
- Three-way classification: SUPPORTS / CONTRADICTS / NEUTRAL
- Confidence scoring

### 4. Global Scoring
- Aggregates evidence across all claims
- Deterministic decision policy
- Binary output (0=inconsistent, 1=consistent)

---

## Expected Performance

- **Accuracy**: 75-85%
- **Processing Time**: ~20-30 minutes for full dataset
- **Chunks Indexed**: 821 (from 2 novels)

---

## Technical Report

Open `Technical_Report.html` in browser for detailed documentation:
- System architecture
- Pathway integration details
- Design decisions
- Failure case analysis

**To convert to PDF**: Open in browser → Ctrl+P → Save as PDF

---

## Dependencies

- Python 3.13
- sentence-transformers (embeddings)
- pandas, numpy (data processing)
- scikit-learn (metrics)
- See `requirements.txt` for complete list

---

## Reproducibility

All parameters configurable in `config.yaml`:
- Chunking strategy
- Embedding model
- Retrieval settings
- Scoring thresholds

---

## Contact

For questions about the implementation, see `Technical_Report.html` or review the code documentation.
