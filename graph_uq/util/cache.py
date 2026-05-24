"""Caching utilities for teacher models and dataset splits."""

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict

import torch
from typeguard import typechecked

from graph_uq.config.data import DataConfig
from graph_uq.config.model import ModelConfig


@typechecked
def get_cache_key_components(
    dataset_name: str,
    seed: int,
    split_idx: int,
    init_idx: int,
    member_idx: int,
    distribution_shift_config: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Generate cache key components for teacher model.
    
    Args:
        dataset_name: Name of the dataset
        seed: Random seed
        split_idx: Dataset split index
        init_idx: Initialization index
        member_idx: Ensemble member index
        distribution_shift_config: Distribution shift configuration for OOD detection tasks
        
    Returns:
        Dictionary containing cache key components
    """
    components = {
        "dataset_name": dataset_name,
        "seed": seed,
        "split_idx": split_idx,
        "init_idx": init_idx,
        "member_idx": member_idx,
    }
    
    # For OOD detection tasks, include distribution shift configuration
    if distribution_shift_config is not None:
        # Only include relevant OOD configuration fields
        ood_config = {
            "type": distribution_shift_config.get("type_"),
            "left_out_classes": distribution_shift_config.get("left_out_classes"),
            "num_left_out_classes": distribution_shift_config.get("num_left_out_classes"),
            "leave_out_classes_type": distribution_shift_config.get("leave_out_classes_type"),
        }
        # Remove None values
        ood_config = {k: v for k, v in ood_config.items() if v is not None}
        if ood_config:
            components["ood_config"] = ood_config
    
    return components


@typechecked
def get_cache_filename(
    teacher_name: str,
    cache_components: Dict[str, Any],
) -> str:
    """Generate cache filename for teacher model.
    
    Args:
        teacher_name: Name of the teacher model
        cache_components: Cache key components from get_cache_key_components
        
    Returns:
        Filename for the cached model
    """
    # Base filename with core components
    filename_parts = [
        teacher_name,
        f"seed{cache_components['seed']}",
        f"split{cache_components['split_idx']}",
        f"init{cache_components['init_idx']}",
        f"member{cache_components['member_idx']}",
    ]
    
    # Add OOD configuration hash if present
    if "ood_config" in cache_components:
        ood_str = json.dumps(cache_components["ood_config"], sort_keys=True)
        ood_hash = hashlib.md5(ood_str.encode()).hexdigest()[:8]
        filename_parts.append(f"ood{ood_hash}")
    
    return "_".join(filename_parts) + ".pt"


@typechecked
def get_teacher_cache_dir(
    cache_base_dir: Path,
    dataset_name: str,
) -> Path:
    """Get the cache directory for teacher models.
    
    Args:
        cache_base_dir: Base directory for cache
        dataset_name: Name of the dataset
        
    Returns:
        Path to the cache directory
    """
    cache_dir = cache_base_dir / "teacher_models" / dataset_name
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


@typechecked
def save_teacher_model(
    model: torch.nn.Module,
    cache_dir: Path,
    filename: str,
    verbose: bool = True,
) -> None:
    """Save teacher model to cache.
    
    Args:
        model: The teacher model to save
        cache_dir: Directory to save the model
        filename: Filename for the cached model
        verbose: Whether to log the save operation
    """
    cache_path = cache_dir / filename
    torch.save(model.state_dict(), cache_path)
    if verbose:
        logging.info(f"Saved teacher model to {cache_path}")


@typechecked
def load_teacher_model(
    model: torch.nn.Module,
    cache_dir: Path,
    filename: str,
    verbose: bool = True,
) -> bool:
    """Load teacher model from cache.
    
    Args:
        model: The teacher model to load weights into
        cache_dir: Directory containing the cached model
        filename: Filename of the cached model
        verbose: Whether to log the load operation
        
    Returns:
        True if model was loaded successfully, False otherwise
    """
    cache_path = cache_dir / filename
    if cache_path.exists():
        try:
            model.load_state_dict(torch.load(cache_path))
            if verbose:
                logging.info(f"Loaded teacher model from {cache_path}")
            return True
        except Exception as e:
            logging.warning(f"Failed to load teacher model from {cache_path}: {e}")
            return False
    return False


@typechecked
def get_cache_args_from_config(
    config: DataConfig,
    model_config: ModelConfig,
    seed: int,
    split_idx: int,
    init_idx: int,
    member_idx: int,
    cache_base_dir: str | None = None,
) -> Dict[str, Any] | None:
    """Generate cache arguments from configuration.
    
    Args:
        config: Data configuration
        model_config: Model configuration
        seed: Random seed
        split_idx: Dataset split index
        init_idx: Initialization index
        member_idx: Ensemble member index
        cache_base_dir: Base directory for cache (default: output/cache)
        
    Returns:
        Dictionary containing cache arguments, or None if caching is disabled
    """
    # Check if model supports caching (XGEPN models)
    from graph_uq.config.model import ModelType
    if model_config.get("type_") != ModelType.XGEPN:
        return None
    
    # Default cache directory
    if cache_base_dir is None:
        cache_base_dir = "output/cache"
    
    # Get distribution shift config for OOD tasks
    distribution_shift_config = config.get("distribution_shift")
    
    # Generate cache key components
    cache_components = get_cache_key_components(
        dataset_name=config["name"],
        seed=seed,
        split_idx=split_idx,
        init_idx=init_idx,
        member_idx=member_idx,
        distribution_shift_config=distribution_shift_config,
    )
    
    # Get teacher name from model config
    teacher_config = model_config.get("teacher")
    teacher_name = teacher_config["name"] if teacher_config else "teacher"
    
    return {
        "cache_base_dir": Path(cache_base_dir),
        "dataset_name": config["name"],
        "cache_components": cache_components,
        "teacher_name": teacher_name,
    }
