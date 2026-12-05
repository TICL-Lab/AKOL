# Dry-run must-fail candidate: ignores the chain coupling (every step uses
# the k = 0 right-hand side). Expected: fails whenever R > 1.
import numpy as np
from importlib import util as _u
import os as _os

_spec = _u.spec_from_file_location("_st", _os.path.join(_os.path.dirname(__file__), "starter_numpy.py"))
_st = _u.module_from_spec(_spec); _spec.loader.exec_module(_st)


def sptrsv(row_ptr, col_idx, val, b, z, n, R, x, xs):
    m = (n + 3) // 4
    for k in range(R):
        _st.sptrsv(row_ptr, col_idx, val, b, z[k * m:(k + 1) * m], n, 1, x, xs[k * m:(k + 1) * m])
