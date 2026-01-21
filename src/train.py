"""
CLEF 2026 FinMMEval - Training Script

Supervised Fine-Tuning (SFT) with QLoRA (4-bit NF4 quantization)
Base Model: Qwen/Qwen2.5-7B-Instruct

Based on Regulations Challenge 2025 winning approach.
"""

import os
import logging
from dataclasses import dataclass, field
from typing import Optional

import torch
import hydra
from omegaconf import DictConfig, OmegaConf
import wandb

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType,
)
from trl import SFTTrainer, SFTConfig

from data import load_and_format_dataset, format_finmmeval_sample


logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


def setup_quantization_config(cfg: DictConfig) -> BitsAndBytesConfig:
    """Configure 4-bit quantization with NF4."""
    compute_dtype = getattr(torch, cfg.quantization.bnb_4bit_compute_dtype)
    
    return BitsAndBytesConfig(
        load_in_4bit=cfg.quantization.load_in_4bit,
        bnb_4bit_quant_type=cfg.quantization.bnb_4bit_quant_type,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=cfg.quantization.bnb_4bit_use_double_quant,
    )


def setup_lora_config(cfg: DictConfig) -> LoraConfig:
    """Configure LoRA adapters."""
    return LoraConfig(
        r=cfg.lora.r,
        lora_alpha=cfg.lora.lora_alpha,
        lora_dropout=cfg.lora.lora_dropout,
        target_modules=list(cfg.lora.target_modules),
        bias=cfg.lora.bias,
        task_type=TaskType.CAUSAL_LM,
    )


def load_model_and_tokenizer(cfg: DictConfig):
    """Load the quantized model and tokenizer."""
    logger.info(f"Loading model: {cfg.model.name}")
    
    # Quantization config
    bnb_config = setup_quantization_config(cfg)
    
    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model.name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        use_cache=cfg.model.use_cache,
    )
    
    # Prepare model for k-bit training
    model = prepare_model_for_kbit_training(model)
    
    # Apply LoRA
    lora_config = setup_lora_config(cfg)
    model = get_peft_model(model, lora_config)
    
    # Print trainable parameters
    model.print_trainable_parameters()
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model.name,
        trust_remote_code=True,
    )
    
    # Set padding token if not present
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    tokenizer.padding_side = "right"
    
    return model, tokenizer


def setup_training_arguments(cfg: DictConfig) -> SFTConfig:
    """Configure training arguments."""
    return SFTConfig(
        output_dir=cfg.training.output_dir,
        num_train_epochs=cfg.training.num_train_epochs,
        per_device_train_batch_size=cfg.training.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.training.per_device_eval_batch_size,
        gradient_accumulation_steps=cfg.training.gradient_accumulation_steps,
        learning_rate=cfg.training.learning_rate,
        lr_scheduler_type=cfg.training.lr_scheduler_type,
        warmup_ratio=cfg.training.warmup_ratio,
        bf16=cfg.training.bf16,
        fp16=cfg.training.fp16,
        logging_steps=cfg.training.logging_steps,
        save_strategy=cfg.training.save_strategy,
        eval_strategy=cfg.training.evaluation_strategy,
        save_total_limit=cfg.training.save_total_limit,
        load_best_model_at_end=cfg.training.load_best_model_at_end,
        metric_for_best_model=cfg.training.metric_for_best_model,
        greater_is_better=cfg.training.greater_is_better,
        gradient_checkpointing=cfg.training.gradient_checkpointing,
        optim=cfg.training.optim,
        max_grad_norm=cfg.training.max_grad_norm,
        seed=cfg.training.seed,
        max_seq_length=cfg.model.max_seq_length,
        dataset_text_field=cfg.data.text_column,
        report_to="wandb" if cfg.wandb.project else "none",
        run_name=cfg.wandb.run_name,
    )


def setup_wandb(cfg: DictConfig):
    """Initialize Weights & Biases logging."""
    if cfg.wandb.project:
        wandb.init(
            project=cfg.wandb.project,
            entity=cfg.wandb.entity,
            name=cfg.wandb.run_name,
            tags=list(cfg.wandb.tags) if cfg.wandb.tags else None,
            config=OmegaConf.to_container(cfg, resolve=True),
        )
        logger.info(f"W&B initialized: {cfg.wandb.project}")


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig):
    """Main training function."""
    logger.info("=" * 50)
    logger.info("CLEF 2026 FinMMEval - QLoRA Training")
    logger.info("=" * 50)
    logger.info(f"\nConfiguration:\n{OmegaConf.to_yaml(cfg)}")
    
    # Initialize W&B
    setup_wandb(cfg)
    
    # Load model and tokenizer
    model, tokenizer = load_model_and_tokenizer(cfg)
    
    # Load datasets
    if cfg.data.train_path is None:
        raise ValueError("Training data path must be specified via data.train_path")
    
    logger.info(f"Loading training data from: {cfg.data.train_path}")
    train_dataset = load_and_format_dataset(
        cfg.data.train_path,
        format_fn=format_finmmeval_sample,
        max_samples=cfg.data.max_samples,
    )
    logger.info(f"Training samples: {len(train_dataset)}")
    
    eval_dataset = None
    if cfg.data.eval_path:
        logger.info(f"Loading evaluation data from: {cfg.data.eval_path}")
        eval_dataset = load_and_format_dataset(
            cfg.data.eval_path,
            format_fn=format_finmmeval_sample,
            max_samples=cfg.data.max_samples,
        )
        logger.info(f"Evaluation samples: {len(eval_dataset)}")
    
    # Setup training arguments
    training_args = setup_training_arguments(cfg)
    
    # Initialize trainer
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
    )
    
    # Train
    logger.info("Starting training...")
    trainer.train()
    
    # Save final model
    final_output_dir = os.path.join(cfg.training.output_dir, "final")
    logger.info(f"Saving final model to: {final_output_dir}")
    trainer.save_model(final_output_dir)
    tokenizer.save_pretrained(final_output_dir)
    
    # Save LoRA adapter separately
    lora_output_dir = os.path.join(cfg.training.output_dir, "lora_adapter")
    logger.info(f"Saving LoRA adapter to: {lora_output_dir}")
    model.save_pretrained(lora_output_dir)
    
    if cfg.wandb.project:
        wandb.finish()
    
    logger.info("Training complete!")


if __name__ == "__main__":
    main()
