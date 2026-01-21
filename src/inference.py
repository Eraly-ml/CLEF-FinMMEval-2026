"""
CLEF 2026 FinMMEval - Inference Module

Two-step Chain-of-Thought inference for financial MCQ answering.
Based on FinMind-Y-Me winning architecture from Regulations Challenge 2025.

Step 1 (Decomposition): Break down the question into logical steps
Step 2 (Answering): Based on reasoning, select the correct option
"""

import re
import json
import logging
from typing import Optional, Tuple, List, Dict, Any
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


@dataclass
class InferenceConfig:
    """Configuration for inference."""
    model_path: str = "Qwen/Qwen2.5-7B-Instruct"
    adapter_path: Optional[str] = None  # Path to LoRA adapter
    max_new_tokens: int = 512
    temperature: float = 0.1  # Low for deterministic answers
    do_sample: bool = False
    device: str = "auto"


# System prompts for two-step CoT
STEP1_SYSTEM = """You are a CFA-certified financial expert. Break down the following question into logical steps, formulas, or key concepts needed to solve it. Focus on the reasoning process."""

STEP2_SYSTEM = """You are a CFA-certified financial expert. Based on the reasoning provided, select the correct answer option. You MUST end your response with exactly "Answer: X" where X is the option letter (A, B, C, D, or E)."""

# Single-step prompt (faster alternative)
SINGLE_STEP_SYSTEM = """You are a CFA-certified financial expert. Analyze the question step by step, then provide your final answer. You MUST end your response with exactly "Answer: X" where X is the option letter (A, B, C, D, or E)."""


class FinancialQAInference:
    """Financial Question Answering with Chain-of-Thought inference."""
    
    def __init__(self, config: InferenceConfig):
        self.config = config
        self.model = None
        self.tokenizer = None
        self._load_model()
    
    def _load_model(self):
        """Load model and optionally apply LoRA adapter."""
        logger.info(f"Loading model: {self.config.model_path}")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_path,
            trust_remote_code=True,
        )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model_path,
            torch_dtype=torch.bfloat16,
            device_map=self.config.device,
            trust_remote_code=True,
        )
        
        # Apply LoRA adapter if provided
        if self.config.adapter_path:
            logger.info(f"Loading LoRA adapter: {self.config.adapter_path}")
            self.model = PeftModel.from_pretrained(
                self.model,
                self.config.adapter_path,
            )
        
        self.model.eval()
        logger.info("Model loaded successfully")
    
    def _format_question(self, question: str, choices: List[str]) -> str:
        """Format question with options."""
        option_labels = ['A', 'B', 'C', 'D', 'E', 'F'][:len(choices)]
        options_str = "\n".join([
            f"{label}) {choice}" 
            for label, choice in zip(option_labels, choices)
        ])
        return f"Question: {question}\n\nOptions:\n{options_str}"
    
    def _generate(self, messages: List[Dict[str, str]]) -> str:
        """Generate response from messages."""
        # Apply chat template
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                temperature=self.config.temperature if self.config.do_sample else None,
                do_sample=self.config.do_sample,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        
        # Decode only new tokens
        response = self.tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[1]:],
            skip_special_tokens=True,
        )
        
        return response.strip()
    
    def extract_answer(self, text: str) -> Optional[str]:
        """Extract answer letter from generated text."""
        # Try various patterns
        patterns = [
            r"Answer:\s*([A-Ea-e])",
            r"The answer is\s*([A-Ea-e])",
            r"correct answer is\s*([A-Ea-e])",
            r"\b([A-E])\)?\s*is correct",
            r"^([A-E])$",  # Just the letter
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
            if match:
                return match.group(1).upper()
        
        # Fallback: look for standalone letter at the end
        lines = text.strip().split('\n')
        last_line = lines[-1].strip()
        if len(last_line) == 1 and last_line.upper() in 'ABCDE':
            return last_line.upper()
        
        return None
    
    def infer_two_step(
        self, 
        question: str, 
        choices: List[str]
    ) -> Tuple[str, str, Optional[str]]:
        """
        Two-step Chain-of-Thought inference.
        
        Returns:
            - reasoning: Step 1 output (decomposition)
            - answer_text: Step 2 output (full response)
            - answer: Extracted answer letter (A/B/C/D/E) or None
        """
        formatted_q = self._format_question(question, choices)
        
        # Step 1: Decomposition
        step1_messages = [
            {"role": "system", "content": STEP1_SYSTEM},
            {"role": "user", "content": formatted_q},
        ]
        reasoning = self._generate(step1_messages)
        
        # Step 2: Answering based on reasoning
        step2_messages = [
            {"role": "system", "content": STEP2_SYSTEM},
            {"role": "user", "content": f"{formatted_q}\n\nReasoning:\n{reasoning}\n\nBased on this analysis, what is the correct answer?"},
        ]
        answer_text = self._generate(step2_messages)
        
        # Extract answer
        answer = self.extract_answer(answer_text)
        
        return reasoning, answer_text, answer
    
    def infer_single_step(
        self, 
        question: str, 
        choices: List[str]
    ) -> Tuple[str, Optional[str]]:
        """
        Single-step inference (faster but may be less accurate).
        
        Returns:
            - response: Full model response
            - answer: Extracted answer letter (A/B/C/D/E) or None
        """
        formatted_q = self._format_question(question, choices)
        
        messages = [
            {"role": "system", "content": SINGLE_STEP_SYSTEM},
            {"role": "user", "content": formatted_q},
        ]
        response = self._generate(messages)
        answer = self.extract_answer(response)
        
        return response, answer
    
    def batch_infer(
        self,
        samples: List[Dict[str, Any]],
        two_step: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Batch inference on multiple samples.
        
        Args:
            samples: List of dicts with 'question' and 'choices' keys
            two_step: Whether to use two-step CoT
            
        Returns:
            List of results with predictions
        """
        results = []
        
        for i, sample in enumerate(samples):
            question = sample.get("question", sample.get("query", ""))
            choices = sample.get("choices", [])
            
            if two_step:
                reasoning, answer_text, answer = self.infer_two_step(question, choices)
                result = {
                    **sample,
                    "reasoning": reasoning,
                    "answer_text": answer_text,
                    "prediction": answer,
                }
            else:
                response, answer = self.infer_single_step(question, choices)
                result = {
                    **sample,
                    "response": response,
                    "prediction": answer,
                }
            
            results.append(result)
            
            if (i + 1) % 10 == 0:
                logger.info(f"Processed {i + 1}/{len(samples)} samples")
        
        return results


def main():
    """Example usage."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Financial QA Inference")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--adapter", type=str, default=None, help="LoRA adapter path")
    parser.add_argument("--input", type=str, required=True, help="Input JSONL file")
    parser.add_argument("--output", type=str, required=True, help="Output JSONL file")
    parser.add_argument("--two-step", action="store_true", help="Use two-step CoT")
    args = parser.parse_args()
    
    config = InferenceConfig(
        model_path=args.model,
        adapter_path=args.adapter,
    )
    
    inferencer = FinancialQAInference(config)
    
    # Load samples
    samples = []
    with open(args.input, 'r', encoding='utf-8') as f:
        for line in f:
            samples.append(json.loads(line))
    
    logger.info(f"Loaded {len(samples)} samples")
    
    # Run inference
    results = inferencer.batch_infer(samples, two_step=args.two_step)
    
    # Save results
    with open(args.output, 'w', encoding='utf-8') as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    
    logger.info(f"Saved results to {args.output}")
    
    # Calculate accuracy if ground truth available
    correct = 0
    total = 0
    for r in results:
        if "correct_index" in r or "gold" in r:
            gt_idx = r.get("correct_index", r.get("gold", -1))
            if gt_idx >= 0 and r.get("prediction"):
                pred_idx = ord(r["prediction"]) - ord('A')
                if pred_idx == gt_idx:
                    correct += 1
                total += 1
    
    if total > 0:
        logger.info(f"Accuracy: {correct}/{total} = {correct/total:.2%}")


if __name__ == "__main__":
    main()
