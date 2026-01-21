#!/usr/bin/env python3
"""
Quick test to compare Hindi CoT quality between Qwen-72B and API.

Usage:
    # Test Qwen 72B on Hindi (on H100)
    python scripts/test_hindi_quality.py --model local
    
    # Test via API
    OPENAI_API_KEY=... python scripts/test_hindi_quality.py --model openai
"""

import json
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent

def load_hindi_samples(n=10):
    """Load first N Hindi samples for testing."""
    hindi_file = PROJECT_ROOT / "data" / "prepared" / "hindi.jsonl"
    samples = []
    with open(hindi_file, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= n:
                break
            samples.append(json.loads(line))
    return samples


def test_local_qwen(samples, model_name="Qwen/Qwen2.5-72B-Instruct"):
    """Test with local Qwen model."""
    import sys
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    from gen_reasoning_local import LocalReasoningGenerator, GenerationConfig
    
    config = GenerationConfig(model_name=model_name, batch_size=1)
    generator = LocalReasoningGenerator(config)
    
    print("\n" + "="*60)
    print("Testing Qwen-72B on Hindi")
    print("="*60)
    
    for i, sample in enumerate(samples):
        prompt = generator._format_prompt(sample)
        reasoning = generator.generate_reasoning([sample])[0]
        
        print(f"\n--- Sample {i+1} ---")
        print(f"Question: {sample.get('input', '')[:200]}...")
        print(f"\nReasoning: {reasoning}")
        print("-" * 40)


def test_openai(samples):
    """Test with OpenAI API."""
    import sys
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    from gen_reasoning_openai import OpenAIReasoningGenerator, Config
    
    config = Config(model="gpt-4o-mini")
    generator = OpenAIReasoningGenerator(config)
    
    print("\n" + "="*60)
    print("Testing OpenAI GPT-4o-mini on Hindi")
    print("="*60)
    
    for i, sample in enumerate(samples):
        reasoning = generator.generate_reasoning(sample)
        
        print(f"\n--- Sample {i+1} ---")
        print(f"Question: {sample.get('input', '')[:200]}...")
        print(f"\nReasoning: {reasoning}")
        print("-" * 40)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["local", "openai"], default="local",
                        help="Which model to test")
    parser.add_argument("--samples", type=int, default=5,
                        help="Number of samples to test")
    parser.add_argument("--local-model", default="Qwen/Qwen2.5-72B-Instruct",
                        help="Local model to use")
    args = parser.parse_args()
    
    print(f"Loading {args.samples} Hindi samples...")
    samples = load_hindi_samples(args.samples)
    print(f"Loaded {len(samples)} samples")
    
    if args.model == "local":
        test_local_qwen(samples, args.local_model)
    else:
        test_openai(samples)
    
    print("\n" + "="*60)
    print("CHECK:")
    print("1. Is the reasoning in Hindi or does it switch to English?")
    print("2. Are financial terms correct?")
    print("3. Does it follow formula-first format?")
    print("="*60)


if __name__ == "__main__":
    main()
