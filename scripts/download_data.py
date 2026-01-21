#!/usr/bin/env python3
"""
CLEF 2026 FinMMEval - Dataset Download Script

Downloads datasets from Hugging Face and creates a unified index.
Datasets:
  - SahmBenchmark/arabic-accounting-mcq_train (Arabic)
  - SahmBenchmark/arabic-accounting-mcq_eval (Arabic)
  - SahmBenchmark/arabic-business-mcq_training_standardized (Arabic)
  - SahmBenchmark/arabic-business-mcq_eval (Arabic)
  - TheFinAI/flare-es-multifin (Spanish)
  - bharatgenai/BhashaBench-Finance (Hindi/English - GATED)
  - TheFinAI/plutus-multifin (Multilingual)

Usage:
    python scripts/download_data.py

For gated datasets, login first:
    huggingface-cli login
"""

import os
import json
import logging
from pathlib import Path
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, asdict

from datasets import load_dataset, DatasetDict, Dataset

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# Project root
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"


@dataclass
class DatasetConfig:
    """Configuration for a dataset to download."""
    name: str
    hf_path: str
    language: str
    splits: Optional[List[str]] = None  # None = auto-detect
    data_dir: Optional[str] = None  # For datasets with subdirs
    notes: Optional[str] = None


# Dataset configurations based on HuggingFace exploration
DATASETS: List[DatasetConfig] = [
    # Arabic datasets
    DatasetConfig(
        name="arabic-accounting-mcq_train",
        hf_path="SahmBenchmark/arabic-accounting-mcq_train",
        language="arabic",
        splits=["train"],
        notes="Arabic accounting MCQ - training set (249 rows)"
    ),
    DatasetConfig(
        name="arabic-accounting-mcq_eval",
        hf_path="SahmBenchmark/arabic-accounting-mcq_eval",
        language="arabic",
        splits=["test"],  # Fixed: has test not train
        notes="Arabic accounting MCQ - evaluation set"
    ),
    DatasetConfig(
        name="arabic-business-mcq_training",
        hf_path="SahmBenchmark/arabic-business-mcq_training_standardized",
        language="arabic",
        splits=["train"],
        notes="Arabic business MCQ - training set"
    ),
    DatasetConfig(
        name="arabic-business-mcq_eval",
        hf_path="SahmBenchmark/arabic-business-mcq_eval",
        language="arabic",
        splits=["test"],  # Fixed: has test not train
        notes="Arabic business MCQ - evaluation set"
    ),
    
    # Spanish dataset
    DatasetConfig(
        name="flare-es-multifin",
        hf_path="TheFinAI/flare-es-multifin",
        language="spanish",
        splits=["test"],  # Only test split available (230 rows)
        notes="Spanish financial text classification"
    ),
    
    # Hindi/English dataset (GATED - requires HF login)
    DatasetConfig(
        name="bhashabench-finance-hindi",
        hf_path="bharatgenai/BhashaBench-Finance",
        language="hindi",
        data_dir="Hindi",
        splits=["test"],
        notes="Hindi financial benchmark - GATED dataset"
    ),
    DatasetConfig(
        name="bhashabench-finance-english",
        hf_path="bharatgenai/BhashaBench-Finance",
        language="english",
        data_dir="English",
        splits=["test"],
        notes="English financial benchmark - GATED dataset"
    ),
    
    # Multilingual dataset
    DatasetConfig(
        name="plutus-multifin",
        hf_path="TheFinAI/plutus-multifin",
        language="multilingual",
        splits=["train", "validation", "test"],
        notes="Multilingual financial classification (Greek observed)"
    ),
]


def download_dataset(config: DatasetConfig) -> Dict[str, Any]:
    """
    Download a single dataset and save to disk.
    
    Returns metadata about the downloaded dataset.
    """
    logger.info(f"Downloading: {config.hf_path}")
    
    output_dir = DATA_DIR / config.name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    metadata = {
        "name": config.name,
        "hf_path": config.hf_path,
        "language": config.language,
        "splits": {},
        "notes": config.notes,
    }
    
    try:
        # Load dataset with optional data_dir
        kwargs = {}
        if config.data_dir:
            kwargs["data_dir"] = config.data_dir
        
        if config.splits:
            # Download specific splits
            for split in config.splits:
                try:
                    ds = load_dataset(config.hf_path, split=split, **kwargs)
                    save_path = output_dir / f"{split}.jsonl"
                    ds.to_json(save_path)
                    metadata["splits"][split] = {
                        "file": str(save_path.relative_to(PROJECT_ROOT)),
                        "num_rows": len(ds),
                        "columns": ds.column_names,
                    }
                    logger.info(f"  ✓ {split}: {len(ds)} rows -> {save_path.name}")
                except Exception as e:
                    logger.warning(f"  ✗ Failed to download split '{split}': {e}")
        else:
            # Auto-detect and download all splits
            ds = load_dataset(config.hf_path, **kwargs)
            if isinstance(ds, DatasetDict):
                for split, split_ds in ds.items():
                    save_path = output_dir / f"{split}.jsonl"
                    split_ds.to_json(save_path)
                    metadata["splits"][split] = {
                        "file": str(save_path.relative_to(PROJECT_ROOT)),
                        "num_rows": len(split_ds),
                        "columns": split_ds.column_names,
                    }
                    logger.info(f"  ✓ {split}: {len(split_ds)} rows -> {save_path.name}")
            else:
                save_path = output_dir / "data.jsonl"
                ds.to_json(save_path)
                metadata["splits"]["data"] = {
                    "file": str(save_path.relative_to(PROJECT_ROOT)),
                    "num_rows": len(ds),
                    "columns": ds.column_names,
                }
                logger.info(f"  ✓ data: {len(ds)} rows -> {save_path.name}")
                
    except Exception as e:
        logger.error(f"  ✗ Failed to download {config.hf_path}: {e}")
        metadata["error"] = str(e)
        
        # Check for gated dataset hint
        if "gated" in str(e).lower() or "access" in str(e).lower():
            logger.info("  ℹ This is a gated dataset. Run 'huggingface-cli login' first.")
    
    return metadata


def create_index(all_metadata: List[Dict[str, Any]]) -> None:
    """Create a unified index.json file."""
    index = {
        "description": "CLEF 2026 FinMMEval Dataset Index",
        "datasets": all_metadata,
        "by_language": {},
    }
    
    # Group by language
    for meta in all_metadata:
        lang = meta["language"]
        if lang not in index["by_language"]:
            index["by_language"][lang] = []
        index["by_language"][lang].append({
            "name": meta["name"],
            "splits": list(meta["splits"].keys()) if "error" not in meta else [],
        })
    
    # Add summary stats
    index["summary"] = {
        "total_datasets": len(all_metadata),
        "successful": len([m for m in all_metadata if "error" not in m]),
        "failed": len([m for m in all_metadata if "error" in m]),
        "languages": list(index["by_language"].keys()),
    }
    
    index_path = DATA_DIR / "index.json"
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2, ensure_ascii=False)
    
    logger.info(f"\n✓ Index saved to: {index_path}")


def main():
    """Download all datasets and create index."""
    logger.info("=" * 60)
    logger.info("CLEF 2026 FinMMEval - Dataset Download")
    logger.info("=" * 60)
    logger.info(f"Output directory: {DATA_DIR}")
    logger.info(f"Number of datasets: {len(DATASETS)}\n")
    
    # Create data directory
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    # Download all datasets
    all_metadata = []
    for config in DATASETS:
        metadata = download_dataset(config)
        all_metadata.append(metadata)
        print()  # Empty line between datasets
    
    # Create index
    create_index(all_metadata)
    
    # Print summary
    successful = len([m for m in all_metadata if "error" not in m])
    failed = len([m for m in all_metadata if "error" in m])
    
    logger.info("\n" + "=" * 60)
    logger.info("DOWNLOAD COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Successful: {successful}/{len(DATASETS)}")
    logger.info(f"Failed: {failed}/{len(DATASETS)}")
    
    if failed > 0:
        logger.info("\nFailed datasets (may require HuggingFace login):")
        for meta in all_metadata:
            if "error" in meta:
                logger.info(f"  - {meta['name']}: {meta['error'][:100]}")


if __name__ == "__main__":
    main()
