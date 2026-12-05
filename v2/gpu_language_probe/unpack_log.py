#!/usr/bin/env python3
"""Recover the results from a job log (lightning job logs NAME > log.txt):
  python unpack_log.py log.txt OUTDIR   -> OUTDIR/results.jsonl and the unpacked results.tar.xz
Log lines may carry a timestamp prefix (Lightning adds one); it is stripped."""
import base64, io, os, re, sys, tarfile

log, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
lines = [re.sub(r"^\S+\+00:00 ", "", l.rstrip("\n")) for l in open(log, errors="replace")]
def between(a, b):
    i = next(k for k, l in enumerate(lines) if a in l)
    j = next(k for k in range(i + 1, len(lines)) if b in lines[k])
    return lines[i + 1:j]
rows = between("=== RESULTS_JSONL_BEGIN", "=== RESULTS_JSONL_END")
open(os.path.join(out, "results.jsonl"), "w").write("\n".join(rows) + "\n")
print(f"{len(rows)} result rows -> {out}/results.jsonl")
try:
    b64 = "".join(between("=== RESULTS_TAR_XZ_BASE64_BEGIN", "=== RESULTS_TAR_XZ_BASE64_END")).strip()
    tarfile.open(fileobj=io.BytesIO(base64.b64decode(b64)), mode="r:xz").extractall(out, filter="data")
    print(f"tarball unpacked into {out}")
except StopIteration:
    print("no tarball in the log")
