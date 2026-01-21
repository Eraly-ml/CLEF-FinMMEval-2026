"""
CLEF 2026 FinMMEval - Data Handling Module

Provides dataset formatting and loading utilities for SFT training.
Expected training format: instruction/input/output with Chain-of-Thought reasoning.
"""

from typing import Optional, Callable, List, Dict, Any
from datasets import Dataset, load_dataset
import logging

logger = logging.getLogger(__name__)


# ============================================================
# TRAINING FORMAT FUNCTIONS
# ============================================================

def format_sft_sample(sample: dict) -> dict:
    """
    Format a prepared sample into training text.
    
    Expected input keys:
        - text: Pre-formatted full text for SFT
        OR
        - instruction: System instruction
        - input: User input (question + options)
        - output: Expected output (reasoning + answer)
    
    Returns:
        dict with 'text' key containing formatted string
    """
    if "text" in sample and sample["text"]:
        return {"text": sample["text"]}
    
    instruction = sample.get("instruction", "")
    input_text = sample.get("input", "")
    output = sample.get("output", "")
    
    # Build full text
    if instruction:
        text = f"{instruction}\n\n{input_text}\n\n{output}"
    else:
        text = f"{input_text}\n\n{output}"
    
    return {"text": text}


def format_chat_template(sample: dict) -> dict:
    """
    Format sample for chat-based models using messages format.
    
    This is useful for models like Qwen that have chat templates.
    """
    instruction = sample.get("instruction", "You are a helpful financial expert.")
    input_text = sample.get("input", sample.get("query", ""))
    output = sample.get("output", sample.get("answer", ""))
    
    messages = [
        {"role": "system", "content": instruction},
        {"role": "user", "content": input_text},
        {"role": "assistant", "content": output},
    ]
    
    return {"messages": messages}


def format_finmmeval_sample(sample: dict) -> dict:
    """
    Format a FinMMEval sample for training.
    Handles multiple input formats from different datasets.
    """
    # If already has 'text' field from preparation, use it
    if "text" in sample and sample["text"]:
        return {"text": sample["text"]}
    
    # Handle different input formats
    if "messages" in sample:
        # Arabic format with messages
        return _format_from_messages(sample)
    elif "query" in sample:
        # Standard format with query/answer/choices
        return _format_from_query(sample)
    else:
        # Fallback: use existing fields
        return format_sft_sample(sample)


def _format_from_messages(sample: dict) -> dict:
    """Format sample from messages format (Arabic datasets)."""
    messages = sample.get("messages", [])
    
    user_content = ""
    assistant_content = ""
    
    for msg in messages:
        if msg.get("role") == "user":
            user_content = msg.get("content", "")
        elif msg.get("role") == "assistant":
            assistant_content = msg.get("content", "")
    
    instruction = "You are a CFA-certified financial expert. Analyze the question and select the correct answer."
    
    text = f"{instruction}\n\nQuestion:\n{user_content}\n\nAnswer: {assistant_content}"
    
    return {"text": text}


def _format_from_query(sample: dict) -> dict:
    """Format sample from query/answer/choices format (Spanish, Multilingual)."""
    query = sample.get("query", "")
    answer = sample.get("answer", "")
    choices = sample.get("choices", [])
    gold = sample.get("gold", -1)
    
    instruction = "You are a CFA-certified financial expert. Analyze the question and select the correct answer."
    
    # Build options string
    if choices:
        option_labels = ['A', 'B', 'C', 'D', 'E', 'F'][:len(choices)]
        options_str = "\n".join([
            f"{label}) {choice}" 
            for label, choice in zip(option_labels, choices)
        ])
        answer_label = option_labels[gold] if 0 <= gold < len(option_labels) else answer
    else:
        options_str = ""
        answer_label = answer
    
    if options_str:
        text = f"{instruction}\n\n{query}\n\nOptions:\n{options_str}\n\nAnswer: {answer_label}"
    else:
        text = f"{instruction}\n\n{query}\n\nAnswer: {answer}"
    
    return {"text": text}


# ============================================================
# DATASET LOADING
# ============================================================

def load_and_format_dataset(
    data_path: str,
    format_fn: Optional[Callable] = None,
    max_samples: Optional[int] = None,
    split: str = "train"
) -> Dataset:
    """
    Load a dataset and apply formatting function.
    
    Args:
        data_path: Path to dataset (local file or HuggingFace dataset)
        format_fn: Custom formatting function (default: format_finmmeval_sample)
        max_samples: Optional limit on number of samples
        split: Dataset split to load
        
    Returns:
        Formatted Dataset object
    """
    if format_fn is None:
        format_fn = format_finmmeval_sample
    
    # Try loading as local file first
    if data_path.endswith((".json", ".jsonl")):
        dataset = load_dataset("json", data_files=data_path, split=split)
    elif data_path.endswith(".csv"):
        dataset = load_dataset("csv", data_files=data_path, split=split)
    else:
        # Assume HuggingFace dataset
        dataset = load_dataset(data_path, split=split)
    
    logger.info(f"Loaded {len(dataset)} samples from {data_path}")
    
    # Apply sample limit if specified
    if max_samples is not None and max_samples > 0:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
        logger.info(f"Limited to {len(dataset)} samples")
    
    # Get original columns to remove
    original_columns = dataset.column_names
    
    # Apply formatting
    dataset = dataset.map(format_fn)
    
    # Keep only 'text' column for SFT training
    columns_to_keep = ['text']
    columns_to_remove = [c for c in dataset.column_names if c not in columns_to_keep]
    if columns_to_remove:
        dataset = dataset.remove_columns(columns_to_remove)
    
    return dataset


def load_multiple_datasets(
    data_paths: List[str],
    format_fn: Optional[Callable] = None,
    max_samples_per_dataset: Optional[int] = None,
) -> Dataset:
    """
    Load and combine multiple datasets.
    
    Args:
        data_paths: List of paths to datasets
        format_fn: Custom formatting function
        max_samples_per_dataset: Limit per dataset (for balancing)
        
    Returns:
        Combined Dataset
    """
    from datasets import concatenate_datasets
    
    all_datasets = []
    
    for path in data_paths:
        ds = load_and_format_dataset(
            path, 
            format_fn=format_fn,
            max_samples=max_samples_per_dataset,
        )
        all_datasets.append(ds)
        logger.info(f"Loaded {len(ds)} samples from {path}")
    
    combined = concatenate_datasets(all_datasets)
    logger.info(f"Combined dataset: {len(combined)} total samples")
    
    return combined


if __name__ == "__main__":
    # Test formatting
    test_query_sample = {
        "id": "test1",
        "query": "What is the capital requirement under Basel III?",
        "answer": "8%",
        "choices": ["4%", "6%", "8%", "10%"],
        "gold": 2,
    }
    
    test_messages_sample = {
        "messages": [
            {"role": "user", "content": "What is 2+2?\n\na. 3\nb. 4\nc. 5"},
            {"role": "assistant", "content": "b"},
        ]
    }
    
    print("Query format:")
    print(format_finmmeval_sample(test_query_sample)["text"][:200])
    print("\nMessages format:")
    print(format_finmmeval_sample(test_messages_sample)["text"][:200])
