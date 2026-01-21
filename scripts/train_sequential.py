#!/usr/bin/env python3
"""
CLEF 2026 FinMMEval - Sequential Fine-Tuning (Curriculum Learning)

Based on FinMind-Y-Me winner methodology:
- Stage 1: Train on reasoning-heavy data (English/Hindi CFA/CPA) 
- Stage 2: Transfer to low-resource languages (Arabic/Greek/Spanish)

This approach improved accuracy from 48.66% to 59.73% in the competition.
"""

import os
import sys
import logging
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from train import (
    load_model_and_tokenizer,
    setup_training_arguments,
    setup_wandb,
)
from data import load_and_format_dataset

from transformers import TrainingArguments
from trl import SFTTrainer, SFTConfig
from peft import PeftModel
import torch

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent


# Sequential training stages based on winner methodology
TRAINING_STAGES = [
    {
        "name": "Stage 1: Foundational Reasoning",
        "description": "English & Hindi - CFA/CPA logic and math",
        "data_files": [
            "data/cot/english_cot.jsonl",
            "data/cot/hindi_cot.jsonl",
        ],
        "epochs": 5,  # Half the epochs for foundation
        "learning_rate": 2e-4,
    },
    {
        "name": "Stage 2: Low-Resource Transfer",
        "description": "Arabic, Greek, Spanish - Transfer learned reasoning",
        "data_files": [
            "data/cot/arabic_cot.jsonl",
            "data/cot/greek_cot.jsonl",
            "data/cot/spanish_cot.jsonl",
        ],
        "epochs": 5,  # Remaining epochs for transfer
        "learning_rate": 1e-4,  # Lower LR for fine-tuning
    },
]


def run_sequential_training(cfg: DictConfig):
    """Run sequential fine-tuning through multiple stages."""
    logger.info("=" * 60)
    logger.info("CLEF FinMMEval - Sequential Fine-Tuning")
    logger.info("Based on FinMind-Y-Me Winner Methodology")
    logger.info("=" * 60)
    
    # Initialize W&B once
    setup_wandb(cfg)
    
    # Load model and tokenizer (once, reuse across stages)
    model, tokenizer = load_model_and_tokenizer(cfg)
    
    current_output_dir = cfg.training.output_dir
    
    for stage_idx, stage in enumerate(TRAINING_STAGES):
        logger.info("\n" + "=" * 60)
        logger.info(f"{stage['name']}")
        logger.info(f"Description: {stage['description']}")
        logger.info("=" * 60)
        
        # Check which data files exist
        existing_files = []
        for f in stage["data_files"]:
            file_path = PROJECT_ROOT / f
            if file_path.exists():
                existing_files.append(str(file_path))
                logger.info(f"  ✓ Found: {f}")
            else:
                logger.warning(f"  ✗ Missing: {f}")
        
        if not existing_files:
            logger.warning(f"Skipping {stage['name']} - no data files found")
            continue
        
        # Load and combine datasets for this stage
        from datasets import concatenate_datasets
        datasets = []
        for file_path in existing_files:
            ds = load_and_format_dataset(file_path)
            datasets.append(ds)
            logger.info(f"  Loaded {len(ds)} samples from {Path(file_path).name}")
        
        train_dataset = concatenate_datasets(datasets)
        logger.info(f"  Total for stage: {len(train_dataset)} samples")
        
        # Update training config for this stage
        stage_output_dir = os.path.join(current_output_dir, f"stage_{stage_idx + 1}")
        
        training_args = SFTConfig(
            output_dir=stage_output_dir,
            num_train_epochs=stage["epochs"],
            per_device_train_batch_size=cfg.training.per_device_train_batch_size,
            gradient_accumulation_steps=cfg.training.gradient_accumulation_steps,
            learning_rate=stage["learning_rate"],
            lr_scheduler_type=cfg.training.lr_scheduler_type,
            warmup_ratio=cfg.training.warmup_ratio,
            bf16=cfg.training.bf16,
            logging_steps=cfg.training.logging_steps,
            save_strategy="epoch",
            gradient_checkpointing=cfg.training.gradient_checkpointing,
            optim=cfg.training.optim,
            max_grad_norm=cfg.training.max_grad_norm,
            seed=cfg.training.seed,
            max_seq_length=cfg.model.max_seq_length,
            dataset_text_field="text",
            report_to="wandb" if cfg.wandb.project else "none",
            run_name=f"{cfg.wandb.run_name}_stage{stage_idx + 1}" if cfg.wandb.run_name else None,
        )
        
        # Initialize trainer
        trainer = SFTTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            processing_class=tokenizer,
        )
        
        # Train this stage
        logger.info(f"Starting {stage['name']}...")
        trainer.train()
        
        # Save stage checkpoint
        stage_model_dir = os.path.join(stage_output_dir, "model")
        logger.info(f"Saving stage model to: {stage_model_dir}")
        trainer.save_model(stage_model_dir)
        
        # The model is already updated in-place, so next stage continues from here
        logger.info(f"Completed {stage['name']}")
    
    # Save final model
    final_output_dir = os.path.join(cfg.training.output_dir, "final")
    logger.info(f"\nSaving final model to: {final_output_dir}")
    model.save_pretrained(final_output_dir)
    tokenizer.save_pretrained(final_output_dir)
    
    logger.info("\n" + "=" * 60)
    logger.info("SEQUENTIAL TRAINING COMPLETE")
    logger.info("=" * 60)


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig):
    """Main entry point."""
    run_sequential_training(cfg)


if __name__ == "__main__":
    main()
