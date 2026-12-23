"""scipy.linalg.sqrtm replacement by eigendecomposition: sqrtm(A) = V diag(sqrt(w)) V^-1 (complex). fvd.frechet only uses the
real part of its trace; checks.py compares that trace with an independent symmetric formula, tr sqrt(s1^1/2 s2 s1^1/2)."""
import numpy as np


def sqrtm(A, disp=True, blocksize=64):
    w, V = np.linalg.eig(np.asarray(A, dtype=np.float64))
    return (V * np.sqrt(w.astype(np.complex128))) @ np.linalg.inv(V)
