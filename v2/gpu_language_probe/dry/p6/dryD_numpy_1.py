# Dry-run hang test: never returns. Expected status: timeout.
import time


def deposit(cell, fx, fy, fz, q, rho, npart, nx, ny, nz):
    time.sleep(10 ** 6)
