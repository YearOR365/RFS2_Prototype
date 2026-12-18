"""RFS2: experimental chunked storage container for neural-network tensors."""
from .reader import RFS2Reader
from .writer import RFS2Writer

__all__ = ["RFS2Reader", "RFS2Writer"]
__version__ = "2.0.6-w15.6-transformers-parity"
