"""Reconstruction loss: plain MSE."""

import torch.nn as nn


def mse_loss(pred, true):
    return nn.functional.mse_loss(pred, true)
