"""
Reproducibility utility for setting random seeds across Python, NumPy, PyTorch, and DeepXDE.
"""
import os
import random
import numpy as np
import torch


def set_seed(seed=42, deterministic=True):
    """
    Set random seeds across Python, NumPy, PyTorch (CPU & CUDA), and DeepXDE.
    
    Args:
        seed (int): The integer random seed (default: 42).
        deterministic (bool): If True, configures cuDNN to use deterministic algorithms.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # If available on modern PyTorch versions, enforce deterministic algorithms
        if hasattr(torch, "use_deterministic_algorithms"):
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception:
                pass

    # DeepXDE config if imported
    try:
        import deepxde as dde
        dde.config.set_random_seed(seed)
    except ImportError:
        pass

    return seed
