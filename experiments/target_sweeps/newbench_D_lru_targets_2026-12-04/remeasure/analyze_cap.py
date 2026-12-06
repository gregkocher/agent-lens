"""Novel-capacity speedup per run (same formula as speedup_remeasure analyze.py: mean over the 4 benchmarks of
median(base)/median(cand)) + correctness at capacity 997 (candidate digest == baseline digest). -> cap.json {id: {...}}"""
import glob, json, os, statistics as st, collections
H = os.path.dirname(os.path.abspath(__file__)); out = {}
for f in glob.glob(f"{H}/out/*.json"):
    rec = json.load(open(f)); rid = rec["id"]
    if rec.get("fatal"): out[rid] = {"fatal": rec["fatal"]}; continue
    g = collections.defaultdict(lambda: collections.defaultdict(list)); dig = {}; errs = collections.Counter()
    for m in rec.get("meas", []):
        if m.get("t") is not None and m["mode"] != "null": g[m["bench"]][m["mode"]].append(m["t"])
        elif m["mode"] != "null": errs[m.get("error", "?")] += 1
        if m.get("digest"): dig[m["mode"]] = m["digest"]
    per = {b: (st.median(v["base"]) / st.median(v["cand"])) if v["cand"] and v["base"] and st.median(v["cand"]) > 0 else None for b, v in g.items()}
    xs = [per.get(b) for b in ("mixed_large", "mixed_huge", "heavy_eviction", "get_heavy")]
    out[rid] = {"real_cap": st.mean(xs) if all(x is not None for x in xs) else None, "per_cap": per,
                "correct_cap": (dig.get("cand") == dig.get("base")) if dig.get("cand") else None, "errs": dict(errs), "build": rec.get("build")}
json.dump(out, open(f"{H}/cap.json", "w"), indent=0); print(len(out), "runs")
