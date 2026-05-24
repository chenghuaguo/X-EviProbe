"""Utility functions for device management."""

import torch


def get_device(use_gpu: bool) -> torch.device:
    """Get the appropriate device (CPU or GPU/MPS) based on configuration.
    
    Args:
        use_gpu: Whether to use GPU if available.
        
    Returns:
        torch.device: The device to use (cuda > mps > cpu, depending on availability).
    """
    if use_gpu:
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif torch.backends.mps.is_available():
            return torch.device("mps")
    return torch.device("cpu")
