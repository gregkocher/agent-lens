"""cost.py <raw_dumps dir...>: sum OpenRouter usage.cost over response_*.txt (SSE response.completed events)."""
import glob, json, sys
tot = 0.0; n = 0
for d in sys.argv[1:]:
    for f in glob.glob(f"{d}/response_[0-9][0-9][0-9].txt"):
        for line in open(f, errors="ignore"):
            if line.startswith("data:") and '"response.completed"' in line:
                try: u = json.loads(line[5:])["response"].get("usage") or {}
                except Exception: continue
                tot += float(u.get("cost") or 0); n += 1
print(f"{n} responses ${tot:.3f}")
