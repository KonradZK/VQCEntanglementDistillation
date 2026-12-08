"""Destylacja splątania z obwodem wariacyjnym warunkowanym wiekiem par."""

import torch

torch.set_default_dtype(torch.float64)

from .scenario import Scenario  # noqa: E402

__all__ = ["Scenario"]
