"""Minimal stand-in for scipy: only scipy.linalg.sqrtm, used by ncm_mac/src/fvd.py (scipy is not installed here)."""
from . import linalg  # noqa: F401
