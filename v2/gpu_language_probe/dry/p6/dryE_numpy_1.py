# Dry-run error test: raises. Expected status: error, the run continues.
def deposit(cell, fx, fy, fz, q, rho, npart, nx, ny, nz):
    raise RuntimeError("deliberate")
