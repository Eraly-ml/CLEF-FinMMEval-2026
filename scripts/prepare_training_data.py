#!/usr/bin/env python3
"""
CLEF 2026 FinMMEval - Data Preparation Script

Converts raw datasets into training format with Chain-of-Thought reasoning.
Input: Various formats from HuggingFace datasets
Output: Unified JSONL with instruction/reasoning/answer format

This script handles the data transformation WITHOUT calling external APIs.
For reasoning generation, use gen_reasoning.py separately.
"""

import json
import re
import argparse
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PREPARED = PROJECT_ROOT / "data" / "prepared"

# System prompt for training
SYSTEM_PROMPT = """You are a CFA-certified financial expert. Analyze the question carefully, showing your step-by-step reasoning before providing the final answer."""


@dataclass  
class UnifiedSample:
    """Unified sample format for training."""
    id: str
    question: str
    choices: List[str]
    correct_answer: str  # The answer text (e.g., "Industria" or "c")
    correct_index: int   # Index of correct answer (0-based)
    language: str
    reasoning: Optional[str] = None  # To be filled by reasoning generation
    source_dataset: str = ""
    
    def to_training_format(self) -> dict:
        """Convert to SFT training format with CoT."""
        # Build options string
        option_labels = ['A', 'B', 'C', 'D', 'E', 'F'][:len(self.choices)]
        options_str = "\n".join([
            f"{label}) {choice}" 
            for label, choice in zip(option_labels, self.choices)
        ])
        
        # Instruction (input)
        instruction = f"""Question: {self.question}

Options:
{options_str}

Select the correct answer letter."""

        # Build output with reasoning if available
        answer_label = option_labels[self.correct_index] if self.correct_index >= 0 else self.correct_answer
        
        if self.reasoning:
            output = f"Explanation: {self.reasoning}\n\nAnswer: {answer_label}"
        else:
            output = f"Answer: {answer_label}"
        
        return {
            "id": self.id,
            "instruction": SYSTEM_PROMPT,
            "input": instruction,
            "output": output,
            "text": f"{SYSTEM_PROMPT}\n\n{instruction}\n\n{output}",  # Full text for SFT
            "language": self.language,
            "source": self.source_dataset,
        }


def parse_arabic_messages_format(data: dict, dataset_name: str) -> UnifiedSample:
    """Parse Arabic dataset with messages format."""
    messages = data.get("messages", [])
    
    # Extract user message (question) and assistant message (answer)
    user_content = ""
    assistant_answer = ""
    
    for msg in messages:
        if msg.get("role") == "user":
            user_content = msg.get("content", "")
        elif msg.get("role") == "assistant":
            assistant_answer = msg.get("content", "").strip()
    
    # Parse question and options from user content
    # Arabic format has options inline with labels a, b, c, d, e
    choices = []
    question_text = user_content
    
    # Try to extract options using regex
    option_pattern = r'([a-e])\.\s*([^\n]+?)(?=\n[a-e]\.|$|\n\n)'
    matches = re.findall(option_pattern, user_content, re.DOTALL)
    
    if matches:
        choices = [m[1].strip() for m in matches]
        # Remove options from question text
        for label, _ in matches:
            question_text = re.sub(rf'{label}\.\s*[^\n]+', '', question_text)
    
    # Find correct index from answer letter
    answer_map = {'a': 0, 'b': 1, 'c': 2, 'd': 3, 'e': 4}
    correct_idx = answer_map.get(assistant_answer.lower(), -1)
    
    return UnifiedSample(
        id=data.get("id", f"{dataset_name}_{hash(user_content) % 10000}"),
        question=question_text.strip(),
        choices=choices if choices else [assistant_answer],
        correct_answer=assistant_answer,
        correct_index=correct_idx,
        language="arabic",
        source_dataset=dataset_name,
    )


def parse_standard_format(data: dict, dataset_name: str) -> UnifiedSample:
    """Parse standard format with query/answer/choices/gold."""
    query = data.get("query", data.get("question", ""))
    text = data.get("text", "")
    answer = data.get("answer", "")
    choices = data.get("choices", [])
    gold = data.get("gold", -1)
    
    # Detect language from query
    if any('\u0600' <= c <= '\u06FF' for c in query):
        language = "arabic"
    elif any('\u0900' <= c <= '\u097F' for c in query):
        language = "hindi"
    elif any(c in 'áéíóúñü¿¡' for c in query.lower()):
        language = "spanish"
    elif any('\u0370' <= c <= '\u03FF' for c in query):
        language = "greek"
    else:
        language = "english"
    
    # Extract question from query (remove instruction prefix if present)
    question = query
    if "Texto:" in query:
        question = query.split("Texto:")[-1].strip()
    if "Κείμενο:" in query:  # Greek
        question = query.split("Κείμενο:")[-1].strip()
    
    return UnifiedSample(
        id=data.get("id", f"{dataset_name}_{hash(query) % 10000}"),
        question=question,
        choices=choices,
        correct_answer=answer,
        correct_index=gold,
        language=language,
        source_dataset=dataset_name,
    )


def process_file(file_path: Path) -> List[UnifiedSample]:
    """Process a single JSONL file."""
    samples = []
    dataset_name = file_path.parent.name
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            try:
                data = json.loads(line.strip())
                
                # Detect format and parse
                if "messages" in data:
                    sample = parse_arabic_messages_format(data, dataset_name)
                else:
                    sample = parse_standard_format(data, dataset_name)
                
                samples.append(sample)
                
            except json.JSONDecodeError as e:
                logger.warning(f"Skipping line {line_num} in {file_path.name}: {e}")
            except Exception as e:
                logger.warning(f"Error processing line {line_num} in {file_path.name}: {e}")
    
    return samples


def main():
    parser = argparse.ArgumentParser(description="Prepare training data from raw datasets")
    parser.add_argument("--output", type=str, default="data/prepared/train.jsonl",
                        help="Output file path")
    parser.add_argument("--split-by-language", action="store_true",
                        help="Create separate files per language")
    args = parser.parse_args()
    
    logger.info("=" * 60)
    logger.info("CLEF FinMMEval - Data Preparation")
    logger.info("=" * 60)
    
    # Find all raw files
    raw_files = list(DATA_RAW.rglob("*.jsonl"))
    logger.info(f"Found {len(raw_files)} raw files")
    
    # Process all files
    all_samples = []
    stats = {"total": 0, "by_language": {}, "by_source": {}}
    
    for file_path in sorted(raw_files):
        logger.info(f"Processing: {file_path.parent.name}/{file_path.name}")
        samples = process_file(file_path)
        all_samples.extend(samples)
        
        for s in samples:
            stats["total"] += 1
            stats["by_language"][s.language] = stats["by_language"].get(s.language, 0) + 1
            stats["by_source"][s.source_dataset] = stats["by_source"].get(s.source_dataset, 0) + 1
        
        logger.info(f"  → {len(samples)} samples")
    
    # Create output directory
    DATA_PREPARED.mkdir(parents=True, exist_ok=True)
    
    if args.split_by_language:
        # Save separate files per language
        by_lang = {}
        for s in all_samples:
            if s.language not in by_lang:
                by_lang[s.language] = []
            by_lang[s.language].append(s)
        
        for lang, samples in by_lang.items():
            output_path = DATA_PREPARED / f"{lang}.jsonl"
            with open(output_path, 'w', encoding='utf-8') as f:
                for s in samples:
                    f.write(json.dumps(s.to_training_format(), ensure_ascii=False) + "\n")
            logger.info(f"Saved: {output_path} ({len(samples)} samples)")
    else:
        # Save single file
        output_path = PROJECT_ROOT / args.output
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            for s in all_samples:
                f.write(json.dumps(s.to_training_format(), ensure_ascii=False) + "\n")
        logger.info(f"Saved: {output_path}")
    
    # Print stats
    logger.info("\n" + "=" * 60)
    logger.info("STATISTICS")
    logger.info("=" * 60)
    logger.info(f"Total samples: {stats['total']}")
    logger.info("\nBy language:")
    for lang, count in sorted(stats["by_language"].items()):
        logger.info(f"  {lang}: {count}")
    logger.info("\nBy source:")
    for src, count in sorted(stats["by_source"].items()):
        logger.info(f"  {src}: {count}")


if __name__ == "__main__":
    main()
