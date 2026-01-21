#!/usr/bin/env python3
"""
CLEF 2026 FinMMEval - Local Chain-of-Thought Reasoning Generator

Generates reasoning/explanations for training data using a local LLM.
Designed for H100 GPU - can run Qwen2.5-72B-Instruct.

Usage:
    # On H100 with 80GB VRAM - use 72B model
    python scripts/gen_reasoning_local.py --model Qwen/Qwen2.5-72B-Instruct
    
    # On smaller GPU - use 7B model  
    python scripts/gen_reasoning_local.py --model Qwen/Qwen2.5-7B-Instruct
"""

import os
import json
import argparse
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent
DATA_PREPARED = PROJECT_ROOT / "data" / "prepared"
DATA_COT = PROJECT_ROOT / "data" / "cot"

# Add src to path for imports
import sys
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from prompts import COT_GENERATION_PROMPT, FEW_SHOT_EXAMPLES


@dataclass
class GenerationConfig:
    model_name: str = "Qwen/Qwen2.5-72B-Instruct"
    max_new_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.9
    batch_size: int = 4  # Adjust based on VRAM
    dtype: str = "bfloat16"


class LocalReasoningGenerator:
    """Generate reasoning using local LLM."""
    
    def __init__(self, config: GenerationConfig):
        self.config = config
        self.model = None
        self.tokenizer = None
        self._load_model()
    
    def _load_model(self):
        """Load model with optimal settings for H100."""
        logger.info(f"Loading model: {self.config.model_name}")
        logger.info(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
            logger.info(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        
        dtype = getattr(torch, self.config.dtype)
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_name,
            trust_remote_code=True,
        )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            torch_dtype=dtype,
            device_map="auto",
            trust_remote_code=True,
        )
        
        self.model.eval()
        logger.info("Model loaded successfully")
    
    def _format_prompt(self, sample: dict) -> str:
        """Format sample into reasoning prompt with few-shot examples."""
        # Extract question and options
        input_text = sample.get("input", "")
        output = sample.get("output", "")
        
        # Parse question and options from input
        lines = input_text.split("\n")
        question_lines = []
        options_lines = []
        in_options = False
        
        for line in lines:
            if line.strip().startswith("Options:"):
                in_options = True
                continue
            if line.strip().startswith("Select the correct"):
                continue
            if in_options:
                options_lines.append(line)
            else:
                question_lines.append(line)
        
        question = "\n".join(question_lines).replace("Question:", "").strip()
        options = "\n".join(options_lines).strip()
        
        # Extract answer letter
        answer = output.replace("Answer:", "").strip()
        
        # Use unified prompt with few-shot examples
        return COT_GENERATION_PROMPT.format(
            few_shot=FEW_SHOT_EXAMPLES,
            question=question,
            options=options,
            answer=answer,
        )
    
    def generate_reasoning(self, samples: List[dict]) -> List[str]:
        """Generate reasoning for a batch of samples."""
        prompts = [self._format_prompt(s) for s in samples]
        
        # Tokenize
        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048,
        ).to(self.model.device)
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        
        # Decode only new tokens
        reasonings = []
        for i, output in enumerate(outputs):
            new_tokens = output[inputs['input_ids'].shape[1]:]
            reasoning = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
            reasoning = reasoning.strip()
            # Clean up
            if "\n\n" in reasoning:
                reasoning = reasoning.split("\n\n")[0]
            reasonings.append(reasoning)
        
        return reasonings
    
    def process_file(
        self, 
        input_path: Path, 
        output_path: Path,
        max_samples: int = None,
        resume: bool = True
    ) -> int:
        """Process a single file and add reasoning."""
        logger.info(f"Processing: {input_path.name}")
        
        # Load samples
        samples = []
        with open(input_path, 'r', encoding='utf-8') as f:
            for line in f:
                samples.append(json.loads(line))
        
        logger.info(f"Total samples in file: {len(samples)}")
        
        # Apply sampling if specified
        if max_samples and max_samples < len(samples):
            import random
            random.seed(42)  # Reproducible
            samples = random.sample(samples, max_samples)
            logger.info(f"Sampled {max_samples} for balance")
        
        # Check for existing progress
        processed_ids = set()
        if resume and output_path.exists():
            with open(output_path, 'r', encoding='utf-8') as f:
                for line in f:
                    data = json.loads(line)
                    processed_ids.add(data.get("id", ""))
            logger.info(f"Resuming: {len(processed_ids)} already processed")
        
        # Filter out already processed
        samples_to_process = [s for s in samples if s.get("id", "") not in processed_ids]
        logger.info(f"Samples to process: {len(samples_to_process)}")
        
        if not samples_to_process:
            return 0
        
        # Process in batches
        output_path.parent.mkdir(parents=True, exist_ok=True)
        processed = 0
        
        with open(output_path, 'a', encoding='utf-8') as f:
            for i in tqdm(range(0, len(samples_to_process), self.config.batch_size)):
                batch = samples_to_process[i:i + self.config.batch_size]
                
                try:
                    reasonings = self.generate_reasoning(batch)
                    
                    for sample, reasoning in zip(batch, reasonings):
                        # Update sample with reasoning
                        old_output = sample.get("output", "Answer: A")
                        answer_part = old_output.split("Answer:")[-1].strip() if "Answer:" in old_output else old_output
                        
                        # New output with reasoning
                        new_output = f"Explanation: {reasoning}\n\nAnswer: {answer_part}"
                        sample["output"] = new_output
                        
                        # Update full text
                        sample["text"] = f"{sample.get('instruction', '')}\n\n{sample.get('input', '')}\n\n{new_output}"
                        sample["reasoning"] = reasoning
                        
                        f.write(json.dumps(sample, ensure_ascii=False) + "\n")
                        f.flush()  # Ensure immediate write
                        processed += 1
                        
                except Exception as e:
                    logger.error(f"Error processing batch {i}: {e}")
                    continue
        
        return processed


def main():
    parser = argparse.ArgumentParser(description="Generate reasoning using local LLM")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-72B-Instruct",
                        help="Model to use for generation")
    parser.add_argument("--batch-size", type=int, default=4,
                        help="Batch size (adjust based on VRAM)")
    parser.add_argument("--input-dir", type=str, default="data/prepared",
                        help="Input directory with prepared data")
    parser.add_argument("--output-dir", type=str, default="data/cot",
                        help="Output directory for data with reasoning")
    parser.add_argument("--file", type=str, default=None,
                        help="Process specific file only")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Max samples to process (for balancing large datasets)")
    parser.add_argument("--no-resume", action="store_true",
                        help="Start fresh, don't resume from checkpoint")
    args = parser.parse_args()
    
    logger.info("=" * 60)
    logger.info("CLEF FinMMEval - Local Reasoning Generator")
    logger.info("=" * 60)
    
    config = GenerationConfig(
        model_name=args.model,
        batch_size=args.batch_size,
    )
    
    generator = LocalReasoningGenerator(config)
    
    input_dir = PROJECT_ROOT / args.input_dir
    output_dir = PROJECT_ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find files to process
    if args.file:
        files = [input_dir / args.file]
    else:
        files = list(input_dir.glob("*.jsonl"))
    
    logger.info(f"Files to process: {len(files)}")
    
    total_processed = 0
    start_time = time.time()
    
    for file_path in files:
        output_path = output_dir / file_path.name.replace(".jsonl", "_cot.jsonl")
        processed = generator.process_file(
            file_path, 
            output_path,
            max_samples=args.max_samples,
            resume=not args.no_resume,
        )
        total_processed += processed
        logger.info(f"  → Processed {processed} samples → {output_path.name}")
    
    elapsed = time.time() - start_time
    
    logger.info("\n" + "=" * 60)
    logger.info("COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Total processed: {total_processed}")
    logger.info(f"Time: {elapsed/60:.1f} minutes")
    logger.info(f"Speed: {total_processed/elapsed*60:.1f} samples/min")
    logger.info(f"Output: {output_dir}")


if __name__ == "__main__":
    main()
