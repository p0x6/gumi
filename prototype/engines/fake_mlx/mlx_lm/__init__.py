"""numpy stand-in for mlx_lm (TEST ONLY, see ../README.md)."""
__version__ = "0.32.2+fake"
FAKE = True
from .generate import stream_generate  # noqa: E402
from .utils import load  # noqa: E402
