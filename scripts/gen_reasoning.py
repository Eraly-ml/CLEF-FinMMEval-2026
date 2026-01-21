#!/usr/bin/env python3
"""
CLEF 2026 FinMMEval - Chain-of-Thought Reasoning Generator

Uses Gemini 1.5 Flash (cheapest model) with cost controls:
- Dry run mode to estimate costs BEFORE spending money
- Hard spending limit
- Checkpointing to resume if interrupted
- Rate limiting to avoid quota issues

Pricing (as of Jan 2025):
- Gemini 1.5 Flash: $0.075 per 1M input tokens, $0.30 per 1M output tokens
- Estimated ~500 tokens per sample → ~2000 samples = ~$0.15 total

Usage:
    # First, estimate costs (NO MONEY SPENT):
    python scripts/gen_reasoning.py --dry-run

    # Then run for real:
    python scripts/gen_reasoning.py --api-key YOUR_KEY

    # Or with environment variable:
    export GOOGLE_API_KEY=your_key
    python scripts/gen_reasoning.py
"""

import os
import json
import time
import argparse
import logging
from pathlib import Path
from typing import Optional, List, Dict, Any
from dataclasses import dataclass

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# ============================================================
# COST CONTROLS - CHANGE THESE IF NEEDED
# ============================================================
MAX_SPENDING_USD = 1.00          # Hard limit: script stops if exceeded
MAX_SAMPLES_PER_DATASET = 1000   # For balancing (especially BhashaBench)
REQUESTS_PER_MINUTE = 15         # Rate limit (Flash allows 60, we use 15 for safety)
MODEL_NAME = "gemini-2.0-flash-lite"  # Free tier model

# Pricing per 1M tokens (USD)
PRICE_INPUT_PER_1M = 0.075
PRICE_OUTPUT_PER_1M = 0.30
AVG_INPUT_TOKENS = 300   # Estimated per sample
AVG_OUTPUT_TOKENS = 200  # Estimated per sample
# ============================================================

PROJECT_ROOT = Path(__file__).parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
CHECKPOINT_FILE = DATA_PROCESSED / ".checkpoint.json"

REASONING_PROMPT = """You are a CFA-certified financial expert. Generate Chain-of-Thought reasoning for this financial MCQ.

INPUT JSON:
{input_json}

TASK:
1. Read the question and answer choices carefully.
2. If text is in Arabic/Hindi/Spanish, understand it but write reasoning in English.
3. Explain step-by-step WHY the correct answer is correct (2-4 sentences).
4. Return ONLY valid JSON.

OUTPUT FORMAT (strict JSON, no markdown):
{{"id": "<keep original>", "query": "<keep original>", "answer": "<keep original>", "reasoning": "<your English explanation>", "language": "<arabic|hindi|spanish|english|greek|other>"}}"""


@dataclass
class CostTracker:
    """Track API costs in real-time."""
    input_tokens: int = 0
    output_tokens: int = 0
    requests: int = 0
    
    @property
    def cost_usd(self) -> float:
        input_cost = (self.input_tokens / 1_000_000) * PRICE_INPUT_PER_1M
        output_cost = (self.output_tokens / 1_000_000) * PRICE_OUTPUT_PER_1M
        return input_cost + output_cost
    
    def add(self, input_tokens: int, output_tokens: int):
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.requests += 1
    
    def __str__(self):
        return f"${self.cost_usd:.4f} ({self.requests} requests, {self.input_tokens}+{self.output_tokens} tokens)"


def load_checkpoint() -> Dict[str, set]:
    """Load checkpoint to resume from where we left off."""
    if CHECKPOINT_FILE.exists():
        with open(CHECKPOINT_FILE) as f:
            data = json.load(f)
            return {k: set(v) for k, v in data.items()}
    return {}


def save_checkpoint(processed: Dict[str, set]):
    """Save checkpoint for resume capability."""
    CHECKPOINT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(CHECKPOINT_FILE, "w") as f:
        json.dump({k: list(v) for k, v in processed.items()}, f)


def find_datasets() -> List[Path]:
    """Find all JSONL files to process."""
    if not DATA_RAW.exists():
        logger.error(f"Data directory not found: {DATA_RAW}")
        logger.error("Run 'python scripts/download_data.py' first!")
        return []
    
    files = list(DATA_RAW.rglob("*.jsonl"))
    return sorted(files)


def estimate_costs(files: List[Path]) -> Dict[str, Any]:
    """Estimate costs WITHOUT making any API calls."""
    total_samples = 0
    breakdown = []
    
    for file in files:
        with open(file) as f:
            lines = f.readlines()
        
        # Apply sampling for large datasets
        is_large = "bhashabench" in file.name.lower()
        sample_count = min(len(lines), MAX_SAMPLES_PER_DATASET) if is_large else len(lines)
        total_samples += sample_count
        
        breakdown.append({
            "file": file.name,
            "total_rows": len(lines),
            "will_process": sample_count,
            "sampled": is_large and len(lines) > MAX_SAMPLES_PER_DATASET,
        })
    
    est_input_tokens = total_samples * AVG_INPUT_TOKENS
    est_output_tokens = total_samples * AVG_OUTPUT_TOKENS
    est_cost = (est_input_tokens / 1_000_000) * PRICE_INPUT_PER_1M + \
               (est_output_tokens / 1_000_000) * PRICE_OUTPUT_PER_1M
    
    return {
        "total_samples": total_samples,
        "estimated_input_tokens": est_input_tokens,
        "estimated_output_tokens": est_output_tokens,
        "estimated_cost_usd": est_cost,
        "max_spending_limit": MAX_SPENDING_USD,
        "breakdown": breakdown,
    }


def generate_reasoning(sample: dict, model) -> Optional[dict]:
    """Generate reasoning for a single sample."""
    prompt = REASONING_PROMPT.format(input_json=json.dumps(sample, ensure_ascii=False))
    
    try:
        response = model.generate_content(prompt)
        text = response.text.strip()
        
        # Clean markdown if present
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
        
        result = json.loads(text)
        return result, response.usage_metadata.prompt_token_count, response.usage_metadata.candidates_token_count
    except Exception as e:
        logger.warning(f"Failed to process sample: {e}")
        return None, 0, 0


def process_file(
    file: Path,
    model,
    cost_tracker: CostTracker,
    processed_ids: set,
    output_file: Path,
    checkpoint: dict,
    dry_run: bool = False
) -> List[dict]:
    """Process a single JSONL file with crash protection."""
    results = []
    
    with open(file) as f:
        lines = f.readlines()
    
    total_lines = len(lines)
    
    # Apply sampling for large datasets
    is_large = "bhashabench" in file.name.lower()
    if is_large and len(lines) > MAX_SAMPLES_PER_DATASET:
        import random
        random.seed(42)  # Reproducible sampling
        lines = random.sample(lines, MAX_SAMPLES_PER_DATASET)
        logger.info(f"  Sampled {MAX_SAMPLES_PER_DATASET} from {total_lines} rows (large dataset)")
    
    for i, line in enumerate(lines):
        # Check spending limit
        if cost_tracker.cost_usd >= MAX_SPENDING_USD:
            logger.warning(f"⚠️  SPENDING LIMIT REACHED: ${cost_tracker.cost_usd:.4f}")
            logger.warning("Stopping to protect your wallet!")
            break
        
        try:
            sample = json.loads(line)
        except json.JSONDecodeError:
            continue
        
        sample_id = sample.get("id", str(i))
        if sample_id in processed_ids:
            continue  # Already processed (checkpoint)
        
        if dry_run:
            results.append(sample)  # Just count, don't call API
            continue
        
        # Rate limiting
        if cost_tracker.requests > 0 and cost_tracker.requests % REQUESTS_PER_MINUTE == 0:
            logger.info(f"  Rate limiting... (sleeping 60s)")
            time.sleep(60)
        
        # Generate reasoning
        result, input_tokens, output_tokens = generate_reasoning(sample, model)
        
        if result:
            results.append(result)
            cost_tracker.add(input_tokens, output_tokens)
            processed_ids.add(sample_id)
            
            # CRASH PROTECTION: Write immediately to file
            with open(output_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
            
            # Save checkpoint every 10 samples
            if len(results) % 10 == 0:
                checkpoint[file.name] = processed_ids
                save_checkpoint(checkpoint)
        
        # Progress every 50 samples
        if len(results) % 50 == 0 and len(results) > 0:
            logger.info(f"  Progress: {len(results)}/{len(lines)} | Cost: {cost_tracker}")
    
    # Final checkpoint save
    checkpoint[file.name] = processed_ids
    save_checkpoint(checkpoint)
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Generate CoT reasoning with cost controls")
    parser.add_argument("--dry-run", action="store_true", 
                        help="Estimate costs without spending any money")
    parser.add_argument("--api-key", type=str, default=os.environ.get("GOOGLE_API_KEY"),
                        help="Gemini API key (or set GOOGLE_API_KEY env var)")
    parser.add_argument("--reset", action="store_true",
                        help="Reset checkpoint and start fresh")
    parser.add_argument("-y", "--yes", action="store_true",
                        help="Skip confirmation prompt (for automated runs)")
    args = parser.parse_args()
    
    logger.info("=" * 60)
    logger.info("CLEF FinMMEval - CoT Reasoning Generator")
    logger.info("=" * 60)
    logger.info(f"Model: {MODEL_NAME}")
    logger.info(f"Spending limit: ${MAX_SPENDING_USD:.2f}")
    logger.info(f"Rate limit: {REQUESTS_PER_MINUTE} req/min")
    logger.info("")
    
    # Find datasets
    files = find_datasets()
    if not files:
        return
    
    logger.info(f"Found {len(files)} dataset files")
    
    # Estimate costs
    estimate = estimate_costs(files)
    
    logger.info("\n📊 COST ESTIMATION:")
    logger.info(f"  Total samples to process: {estimate['total_samples']}")
    logger.info(f"  Estimated tokens: {estimate['estimated_input_tokens']:,} in + {estimate['estimated_output_tokens']:,} out")
    logger.info(f"  💰 Estimated cost: ${estimate['estimated_cost_usd']:.4f}")
    logger.info(f"  🛡️  Spending limit: ${estimate['max_spending_limit']:.2f}")
    logger.info("")
    logger.info("Breakdown:")
    for item in estimate["breakdown"]:
        sampled = " (SAMPLED)" if item["sampled"] else ""
        logger.info(f"  - {item['file']}: {item['will_process']}/{item['total_rows']} rows{sampled}")
    
    if args.dry_run:
        logger.info("\n✅ DRY RUN COMPLETE - No money spent!")
        logger.info("Run without --dry-run to actually generate reasoning.")
        return
    
    # Check API key
    if not args.api_key:
        logger.error("\n❌ No API key provided!")
        logger.error("Use --api-key YOUR_KEY or set GOOGLE_API_KEY environment variable")
        return
    
    # Confirm before spending (skip if --yes)
    if not args.yes:
        logger.info("\n⚠️  This will make API calls and cost money.")
        response = input("Continue? [y/N]: ").strip().lower()
        if response != "y":
            logger.info("Aborted.")
            return
    
    # Initialize Gemini
    import google.generativeai as genai
    genai.configure(api_key=args.api_key)
    model = genai.GenerativeModel(MODEL_NAME)
    
    # Load checkpoint
    checkpoint = {} if args.reset else load_checkpoint()
    if checkpoint:
        logger.info(f"Resuming from checkpoint ({sum(len(v) for v in checkpoint.values())} samples already done)")
    
    # Process files
    cost_tracker = CostTracker()
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    
    for file in files:
        logger.info(f"\nProcessing: {file.name}")
        
        processed_ids = checkpoint.get(file.name, set())
        
        # Open output file in append mode for crash protection
        output_dir = DATA_PROCESSED / file.parent.name
        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = output_dir / file.name.replace(".jsonl", "_cot.jsonl")
        
        results = process_file(file, model, cost_tracker, processed_ids, output_file, checkpoint, dry_run=False)
        
        if results:
            logger.info(f"  Processed {len(results)} samples to {output_file.name}")
        
        # Update checkpoint
        checkpoint[file.name] = processed_ids
        save_checkpoint(checkpoint)
        
        # Check spending limit
        if cost_tracker.cost_usd >= MAX_SPENDING_USD:
            break
    
    logger.info("\n" + "=" * 60)
    logger.info("COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Total cost: {cost_tracker}")
    logger.info(f"Output directory: {DATA_PROCESSED}")


if __name__ == "__main__":
    main()
