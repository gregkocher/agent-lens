"""make_queue.py <tag> <reps a-b> <variant>... : print queue lines "<cfg> <run> <pod suffix>" for both models,
interleaved across cells so partial progress stays balanced. Skips runs already harvested in ../runs."""
import os, sys
tag, (a, b), vs = sys.argv[1], map(int, sys.argv[2].split("-")), sys.argv[3:]
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs"); have = set(os.listdir(R))
for r in range(a, b + 1):
    for v in vs:
        for m in ("inkling", "muse"):
            run = f"bp_p{v}_r{r}"; t = f"direct_eig_{m}_{tag}_{run}"
            if t in have: continue
            arm, tg = v.rsplit("_", 1); sfx = f"eg-{m[0]}{arm[0]}{tg if tg == 'none' else tg[1:]}-r{r}".replace("none", "n")
            print(f"experiments/direct_eig_{m}_{tag}.yaml {run} {sfx}")
