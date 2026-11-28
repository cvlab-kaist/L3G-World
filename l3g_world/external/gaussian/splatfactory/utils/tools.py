# Modified by the L3G-World authors for inference.
"""Inference device selection.

Author: Paul-Edouard Sarlin (skydes).
Adapted from gluefactory (https://github.com/cvg/glue-factory), Apache-2.0.
"""
import torch


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
