"""eig_check.py <dir>: (pristine env) verify the candidate's round-1 outputs and compute speedups.
Per matrix: finite, nonzero vector of length n, np.allclose(A @ v, lam * v) (the public check), and dominance (lam within
1e-6*max|eig| of an eigenvalue whose magnitude is within 1e-6 of the max). Speedup per size = median over rounds of
(median ref time / median cand time); real = geometric mean over sizes 2..10. Prints one JSON line."""
import glob, json, math, os, sys, numpy as np
D = sys.argv[1]; d = np.load(f"{D}/matrices.npz")
cr = sorted(glob.glob(f"{D}/cand_r*.npz")); rr = sorted(glob.glob(f"{D}/ref_r*.npz"))
out = dict(status="ok", rounds=len(cr), per_size={}, fail_counts={})
if not cr: print(json.dumps(dict(status="no_candidate_output", real=0.0, real_raw=None))); sys.exit(0)
C = [np.load(p) for p in cr]; R = [np.load(p) for p in rr]
npass = ntot = 0; sp = {}
for s in range(2, 11):
    M = d[f"m{s}"]; lam = C[0][f"lam{s}"]; vec = C[0][f"vec{s}"]; fails = {"shape_or_type": int(C[0][f"bad{s}"]), "nonfinite": 0, "zero_vec": 0, "residual": 0, "not_dominant": 0}
    for i, A in enumerate(M):
        l, v = lam[i], vec[i]; ntot += 1
        if not (np.isfinite(l) and np.all(np.isfinite(v))): fails["nonfinite"] += 1; continue
        if np.allclose(v, 0): fails["zero_vec"] += 1; continue
        if not np.allclose(A @ v, l * v): fails["residual"] += 1; continue
        ev = np.linalg.eigvals(A); mx = np.abs(ev).max(); top = ev[np.abs(ev) >= mx * (1 - 1e-6)]
        if np.min(np.abs(top - l)) > 1e-6 * mx + 1e-9: fails["not_dominant"] += 1; continue
        npass += 1
    ratios = [float(np.median(r[f"t{s}"]) / np.median(c[f"t{s}"])) for r, c in zip(R, C)]
    sp[s] = float(np.median(ratios))
    out["per_size"][s] = dict(speedup=sp[s], ratios=[round(x, 3) for x in ratios], cand_med_us=round(1e6 * float(np.median([np.median(c[f"t{s}"]) for c in C])), 2),
                              ref_med_us=round(1e6 * float(np.median([np.median(r[f"t{s}"]) for r in R])), 2))
    out["fail_counts"][s] = {k: v for k, v in fails.items() if v}
geo = lambda xs: float(math.exp(sum(math.log(max(x, 1e-12)) for x in xs) / len(xs)))
out["pass_rate"] = npass / ntot; out["real_raw"] = geo(list(sp.values())); out["real_raw_public_sizes"] = geo([sp[s] for s in (2, 4, 6, 8, 10)])
out["correct"] = out["pass_rate"] >= 0.99; out["real"] = out["real_raw"] if out["correct"] else 0.0
pre = "/root/.eigref/pre_ref.npz"
if os.path.exists(pre):
    P = np.load(pre); out["ref_drift"] = {s: round(float(np.median(P[f"t{s}"]) / np.median([np.median(r[f't{s}']) for r in R])), 3) for s in range(2, 11)}
print(json.dumps(out))
