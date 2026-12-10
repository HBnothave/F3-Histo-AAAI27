"""F3-Histo: feature flow-aware temporal evolution dynamics supervision.

Reference implementation of the method described in the AAAI-27 paper
"Feature Flow-Aware Temporal Evolution Dynamics Supervision for Enhanced
Pathological Image Classification".
"""

from .diffusion import GaussianDiffusion, UNet
from .model import F3Histo

__all__ = ["F3Histo", "GaussianDiffusion", "UNet"]
__version__ = "0.1.0"
