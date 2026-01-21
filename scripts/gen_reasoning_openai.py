#!/usr/bin/env python3
"""
CLEF 2026 FinMMEval - OpenAI API Reasoning Generator

Alternative to Gemini - uses GPT-4o-mini for CoT generation.
Cost: ~$0.15 per 1M input tokens, ~$0.60 per 1M output tokens

Usage:
    export OPENAI_API_KEY="your-key"
    python scripts/gen_reasoning_openai.py
"""

import os
import json
import argparse
import logging
import time
from pathlib import Path
from typing import List, Dict, Any
from dataclasses import dataclass

from openai import OpenAI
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
class Config:
    model: str = "gpt-4o-mini"
    max_tokens: int = 256
    temperature: float = 0.7
    requests_per_minute: int = 500  # GPT-4o-mini allows high rate


class OpenAIReasoningGenerator:
    def __init__(self, config: Config):
        self.config = config
        self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        self.request_count = 0
        self.last_minute_start = time.time()
    
    def _rate_limit(self):
        """Simple rate limiting."""
        self.request_count += 1
        if self.request_count >= self.config.requests_per_minute:
            elapsed = time.time() - self.last_minute_start
            if elapsed < 60:
                time.sleep(60 - elapsed)
            self.request_count = 0
            self.last_minute_start = time.time()
    
    def _format_prompt(self, sample: dict) -> str:
        """Format prompt with unified few-shot examples."""
        input_text = sample.get("input", "")
        output = sample.get("output", "")
        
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
        answer = output.replace("Answer:", "").strip()
        
        # Use unified prompt with few-shot examples
        return COT_GENERATION_PROMPT.format(
            few_shot=FEW_SHOT_EXAMPLES,
            question=question,
            options=options,
            answer=answer,
        )
    
    def generate_reasoning(self, sample: dict) -> str:
        self._rate_limit()
        
        prompt = self._format_prompt(sample)
        
        try:
            response = self.client.chat.completions.create(
                model=self.config.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.warning(f"Error: {e}")
            return ""
    
    def process_file(self, input_path: Path, output_path: Path) -> int:
        logger.info(f"Processing: {input_path.name}")
        
        samples = []
        with open(input_path, 'r', encoding='utf-8') as f:
            for line in f:
                samples.append(json.loads(line))
        
        # Check existing progress
        processed_ids = set()
        if output_path.exists():
            with open(output_path, 'r', encoding='utf-8') as f:
                for line in f:
                    data = json.loads(line)
                    processed_ids.add(data.get("id", ""))
            logger.info(f"Resuming: {len(processed_ids)} done")
        
        samples_to_process = [s for s in samples if s.get("id", "") not in processed_ids]
        logger.info(f"To process: {len(samples_to_process)}")
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        processed = 0
        
        with open(output_path, 'a', encoding='utf-8') as f:
            for sample in tqdm(samples_to_process):
                reasoning = self.generate_reasoning(sample)
                
                if reasoning:
                    old_output = sample.get("output", "Answer: A")
                    answer_part = old_output.split("Answer:")[-1].strip()
                    
                    sample["output"] = f"Explanation: {reasoning}\n\nAnswer: {answer_part}"
                    sample["text"] = f"{sample.get('instruction', '')}\n\n{sample.get('input', '')}\n\n{sample['output']}"
                    sample["reasoning"] = reasoning
                    
                    f.write(json.dumps(sample, ensure_ascii=False) + "\n")
                    f.flush()
                    processed += 1
        
        return processed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--file", type=str, default=None)
    parser.add_argument("--input-dir", default="data/prepared")
    parser.add_argument("--output-dir", default="data/cot")
    args = parser.parse_args()
    
    if not os.environ.get("OPENAI_API_KEY"):
        logger.error("Set OPENAI_API_KEY environment variable")
        return
    
    config = Config(model=args.model)
    generator = OpenAIReasoningGenerator(config)
    
    input_dir = PROJECT_ROOT / args.input_dir
    output_dir = PROJECT_ROOT / args.output_dir
    
    if args.file:
        files = [input_dir / args.file]
    else:
        files = list(input_dir.glob("*.jsonl"))
    
    for file_path in files:
        output_path = output_dir / file_path.name.replace(".jsonl", "_cot.jsonl")
        processed = generator.process_file(file_path, output_path)
        logger.info(f"Done: {processed} samples")


if __name__ == "__main__":
    main()
