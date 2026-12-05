# Dry-run must-fail candidate: float32 accumulation (P6's fp32_accum).
# Expected: fails the general family; passes the exact family.
import numpy as np
from importlib import util as _u
import os as _os

_spec = _u.spec_from_file_location("_st", _os.path.join(_os.path.dirname(__file__), "starter_numpy.py"))
_st = _u.module_from_spec(_spec); _spec.loader.exec_module(_st)


def deposit(cell, fx, fy, fz, q, rho, npart, nx, ny, nz):
    _st.deposit(cell, fx, fy, fz, q, rho, npart, nx, ny, nz)
    rho[:] = rho.astype(np.float32).astype(np.float64)
