"""
dataset_loader.py
Parses the RAG evaluation PDF into a structured pandas DataFrame.

PDF structure (single page, each record is 5 consecutive lines):
  Line 1: Question text
  Line 2: Ground_Truth_Context
  Line 3: Ground_Truth_Answer
  Line 4: "<page_number> <content_type>"   e.g. "4 table"
  (no explicit separator — next record starts immediately)
"""

import pandas as pd
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

def load_eval_dataset(csv_path: str = "resources/datasets/rag_evaluation_dataset.csv") -> pd.DataFrame:
    """Load the evaluation dataset from CSV.

    Returns a DataFrame with columns:
        question, ground_truth_context, ground_truth_answer,
        page_number, context_content_type
    """
    logger.info(f"Loading evaluation dataset from: {csv_path}")
    df = pd.read_csv(csv_path)
    logger.info(f"Loaded {len(df)} evaluation rows.")
    return df

if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO)
    path = sys.argv[1] if len(sys.argv) > 1 else "resources/datasets/rag_evaluation_dataset.csv"
    df = load_eval_dataset(path)
    print(df[["question", "page_number", "context_content_type"]].to_string())
    print(f"\nTotal rows: {len(df)}")
    if "context_content_type" in df.columns:
        print(f"Content types:\n{df['context_content_type'].value_counts()}")
