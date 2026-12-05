# Dry-run crash test: dies hard (like a CUDA illegal address) on its first
# call. Expected status: crash; the runner restarts the child for the rest.
import os


def deposit(cell, fx, fy, fz, q, rho, npart, nx, ny, nz):
    os._exit(1)
