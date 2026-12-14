"""Use the same PyTorch-only Transformers setup as the training scripts."""

import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
