"""Restricted unpickler: loads plain containers and numbers only.

Any attempt by the pickle to import a class or call a function (other than a
small allow-list of harmless container constructors) raises an error, so no
code from the file is executed.
"""
import collections
import pickle

import numpy as np
from numpy._core import multiarray as _ma

_ALLOWED = {
    ("collections", "OrderedDict"): collections.OrderedDict,
    ("builtins", "set"): set,
    ("builtins", "frozenset"): frozenset,
    ("builtins", "complex"): complex,
    # numpy array/scalar reconstruction (data only, no user code)
    ("numpy._core.multiarray", "scalar"): _ma.scalar,
    ("numpy._core.multiarray", "_reconstruct"): _ma._reconstruct,
    ("numpy", "dtype"): np.dtype,
    ("numpy", "ndarray"): np.ndarray,
    ("numpy.core.multiarray", "scalar"): _ma.scalar,
    ("numpy.core.multiarray", "_reconstruct"): _ma._reconstruct,
}


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _ALLOWED:
            return _ALLOWED[(module, name)]
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def safe_load(path):
    with open(path, "rb") as f:
        return SafeUnpickler(f).load()
