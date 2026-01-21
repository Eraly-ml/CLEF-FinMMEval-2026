"""
CLEF 2026 FinMMEval - Metrics Module

Implements ROUGE and F1-Macro metrics for evaluation.
"""

from typing import List, Dict, Tuple, Any
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score
from rouge_score import rouge_scorer


class FinMMEvalMetrics:
    """Metrics calculator for FinMMEval task."""
    
    def __init__(self, rouge_types: List[str] = None):
        """
        Initialize metrics calculator.
        
        Args:
            rouge_types: List of ROUGE types to compute (default: rouge1, rouge2, rougeL)
        """
        if rouge_types is None:
            rouge_types = ["rouge1", "rouge2", "rougeL"]
        
        self.rouge_types = rouge_types
        self.scorer = rouge_scorer.RougeScorer(rouge_types, use_stemmer=True)
    
    def compute_rouge(
        self, 
        predictions: List[str], 
        references: List[str]
    ) -> Dict[str, float]:
        """
        Compute ROUGE scores between predictions and references.
        
        Args:
            predictions: List of predicted texts
            references: List of reference texts
            
        Returns:
            Dictionary with ROUGE scores (precision, recall, fmeasure for each type)
        """
        assert len(predictions) == len(references), \
            f"Length mismatch: {len(predictions)} predictions vs {len(references)} references"
        
        scores = {rt: {"precision": [], "recall": [], "fmeasure": []} 
                  for rt in self.rouge_types}
        
        for pred, ref in zip(predictions, references):
            result = self.scorer.score(ref, pred)
            for rt in self.rouge_types:
                scores[rt]["precision"].append(result[rt].precision)
                scores[rt]["recall"].append(result[rt].recall)
                scores[rt]["fmeasure"].append(result[rt].fmeasure)
        
        # Aggregate scores
        aggregated = {}
        for rt in self.rouge_types:
            aggregated[f"{rt}_precision"] = np.mean(scores[rt]["precision"])
            aggregated[f"{rt}_recall"] = np.mean(scores[rt]["recall"])
            aggregated[f"{rt}_fmeasure"] = np.mean(scores[rt]["fmeasure"])
        
        return aggregated
    
    @staticmethod
    def compute_f1_macro(
        predictions: List[Any], 
        references: List[Any],
        labels: List[Any] = None
    ) -> Dict[str, float]:
        """
        Compute F1-Macro score for classification.
        
        Args:
            predictions: List of predicted labels
            references: List of true labels
            labels: Optional list of unique labels
            
        Returns:
            Dictionary with F1-Macro, precision, and recall
        """
        f1 = f1_score(references, predictions, average="macro", labels=labels, zero_division=0)
        precision = precision_score(references, predictions, average="macro", labels=labels, zero_division=0)
        recall = recall_score(references, predictions, average="macro", labels=labels, zero_division=0)
        
        return {
            "f1_macro": f1,
            "precision_macro": precision,
            "recall_macro": recall
        }
    
    @staticmethod
    def extract_answer(text: str) -> str:
        """
        Extract the answer portion from formatted output.
        
        Expected format: "Instruction: ... \n Reasoning: ... \n Answer: ..."
        """
        if "Answer:" in text:
            return text.split("Answer:")[-1].strip()
        return text.strip()
    
    def compute_all_metrics(
        self,
        predictions: List[str],
        references: List[str],
        prediction_labels: List[Any] = None,
        reference_labels: List[Any] = None
    ) -> Dict[str, float]:
        """
        Compute all metrics (ROUGE + F1-Macro if labels provided).
        
        Args:
            predictions: List of predicted texts
            references: List of reference texts
            prediction_labels: Optional classification predictions
            reference_labels: Optional classification references
            
        Returns:
            Combined dictionary of all metrics
        """
        # Extract answers for ROUGE computation
        pred_answers = [self.extract_answer(p) for p in predictions]
        ref_answers = [self.extract_answer(r) for r in references]
        
        metrics = self.compute_rouge(pred_answers, ref_answers)
        
        # Add F1-Macro if labels provided
        if prediction_labels is not None and reference_labels is not None:
            f1_metrics = self.compute_f1_macro(prediction_labels, reference_labels)
            metrics.update(f1_metrics)
        
        return metrics


def compute_metrics_for_trainer(eval_pred) -> Dict[str, float]:
    """
    Compute metrics compatible with HuggingFace Trainer.
    
    Note: This is a simplified version for generation tasks.
    For full ROUGE computation, use FinMMEvalMetrics class directly.
    """
    predictions, labels = eval_pred
    
    # Handle tokenized outputs (convert to strings if necessary)
    if isinstance(predictions, np.ndarray):
        # Skip special tokens and padding
        predictions = np.where(predictions != -100, predictions, 0)
        labels = np.where(labels != -100, labels, 0)
    
    # For language modeling, we typically compute perplexity
    # Full ROUGE requires decoding which should be done separately
    return {"placeholder_metric": 0.0}


if __name__ == "__main__":
    # Test metrics
    metrics = FinMMEvalMetrics()
    
    pred_texts = [
        "Instruction: Test\nReasoning: Some reasoning\nAnswer: The answer is 42.",
        "Instruction: Another test\nReasoning: More reasoning\nAnswer: Capital requirement is 8%."
    ]
    
    ref_texts = [
        "Instruction: Test\nReasoning: Expected reasoning\nAnswer: The correct answer is 42.",
        "Instruction: Another test\nReasoning: Reference reasoning\nAnswer: The capital requirement is 8%."
    ]
    
    rouge_scores = metrics.compute_rouge(pred_texts, ref_texts)
    print("ROUGE Scores:")
    for key, value in rouge_scores.items():
        print(f"  {key}: {value:.4f}")
    
    # Test F1-Macro
    pred_labels = ["A", "B", "A", "C", "B"]
    true_labels = ["A", "B", "B", "C", "A"]
    
    f1_scores = FinMMEvalMetrics.compute_f1_macro(pred_labels, true_labels)
    print("\nF1-Macro Scores:")
    for key, value in f1_scores.items():
        print(f"  {key}: {value:.4f}")
