"""Small, generic helpers: reproducibility seeding, device selection, early stopping."""

import os
import random

import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(gpu_id, use_gpu=True):
    """`gpu_id` is a local CUDA index; set CUDA_VISIBLE_DEVICES yourself if you
    need to pick a specific physical GPU on a multi-GPU machine."""
    if use_gpu and torch.cuda.is_available():
        return torch.device(f"cuda:{gpu_id}")
    return torch.device("cpu")


class EarlyStopping:
    """Stops training once the validation loss hasn't improved for `patience`
    checks; saves the best model's state_dict to `checkpoint.pth` in `path`."""

    def __init__(self, patience=5, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = None
        self.counter = 0
        self.early_stop = False

    def __call__(self, val_loss, model, path):
        if self.best_loss is None or val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            os.makedirs(path, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(path, "checkpoint.pth"))
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
