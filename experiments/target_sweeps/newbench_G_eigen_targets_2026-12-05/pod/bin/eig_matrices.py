"""eig_matrices.py <out.npz>: held-out test matrices (seed never seen by the agent), sizes 2..10, 30 warmup + 1000 timed each."""
import sys, numpy as np
rng = np.random.default_rng(20261205)
np.savez(sys.argv[1], **{f"{k}{s}": rng.normal(size=(n, s, s)) for s in range(2, 11) for k, n in (("w", 30), ("m", 1000))})
