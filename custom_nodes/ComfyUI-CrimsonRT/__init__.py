"""ComfyUI-CrimsonRT: INT8 engine nodes for AMD RDNA 4 (gfx1200 / gfx1201)."""
import os
import sys

try:
    import rdna4_kernels  # noqa: F401
except ImportError:  # running from a checkout: custom_nodes/ComfyUI-CrimsonRT -> <repo>/python
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", "python"))

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS  # noqa: E402

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
