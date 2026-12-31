"""Find duplicated cells and mislabelled samples in merged single-cell atlases."""
from ._core import Params, ScanResult, scan, scan_arrays
from ._io import inspect

__version__ = "0.2.0"
__all__ = ["Params", "ScanResult", "scan", "scan_arrays", "inspect", "__version__"]
