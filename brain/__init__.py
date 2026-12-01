"""Bio-inspired Sleep-Wake Neural Brain (PyTorch + CUDA)."""
import os
import sys

# Windows PyTorch CUDA allocator does not support expandable_segments (triggers UserWarning);
# use max_split_size_mb:128 on Windows and expandable_segments:True on Linux.
os.environ.setdefault(
    "PYTORCH_CUDA_ALLOC_CONF",
    "max_split_size_mb:128" if sys.platform == "win32" else "expandable_segments:True",
)
