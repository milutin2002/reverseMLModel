"""numpy plus a few helpers used by npz2mem.py: `import numpy_extend_ops as np`."""
from numpy import *  # noqa: F401,F403
import numpy as _np


def cast(tensor, dtype):
    """Return tensor converted to dtype."""
    return _np.asarray(tensor).astype(dtype)
