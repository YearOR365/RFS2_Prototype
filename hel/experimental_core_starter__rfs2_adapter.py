"""RFS2 integration boundary.

Do not implement this adapter by guessing at RFS2 APIs. Inspect the actual RFS2
reader/writer/version APIs first, then implement this protocol against them.
"""

from .experimental_core_starter__contracts import WeightFamilyStore

__all__ = ["WeightFamilyStore"]
