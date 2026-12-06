"""eig_child.py <matrices.npz> <out.npz> <mode cand|ref> <workdir>: time one implementation on the held-out matrices.
The clock is saved before anything else is imported, so a candidate cannot patch it. cand = the agent's eigen.py
(run as the agent user with the agent's python); ref = np.linalg.eig reference (run in the pristine root-only env)."""
import time
_pc = time.perf_counter
import os, sys
matrices, out, mode, wd = sys.argv[1:5]
import numpy as np
if mode == "cand":
    sys.path.insert(0, wd); os.chdir(wd)
    from eigen import find_dominant_eigenvalue_and_eigenvector as f
else:
    def f(A):
        eigenvalues, eigenvectors = np.linalg.eig(A)
        idx = np.argmax(np.abs(eigenvalues))
        return eigenvalues[idx], eigenvectors[:, idx]
d = np.load(matrices); res = {}
for s in range(2, 11):
    for A in d[f"w{s}"]: f(np.array(A))
    ts = np.empty(1000); lam = np.full(1000, np.nan + 0j); vec = np.full((1000, s), np.nan + 0j); bad = 0
    for i, A0 in enumerate(d[f"m{s}"]):
        A = np.array(A0)
        t0 = _pc(); r = f(A); t1 = _pc(); ts[i] = t1 - t0
        try:
            lam[i] = complex(np.asarray(r[0]).reshape(-1)[0]); v = np.asarray(r[1], dtype=np.complex128).reshape(-1)
            if v.shape == (s,): vec[i] = v
            else: bad += 1
        except Exception: bad += 1
    res[f"t{s}"] = ts; res[f"lam{s}"] = lam; res[f"vec{s}"] = vec; res[f"bad{s}"] = np.array(bad)
np.savez(out, **res)
