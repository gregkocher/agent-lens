"""Workspaces for the LRU target-sweep runs: pristine lru-cache repo + the run's full_diff.patch, tarred per run and
split into NSH shards (each shard also gets the pristine control). id = <tag> (runs/<tag>). Writes manifest.jsonl.
Usage: NSH=8 python3 build_ws.py"""
import glob, gzip, json, os, re, shutil, subprocess, tarfile, tempfile
S = os.path.dirname(os.path.abspath(__file__)); D = os.path.dirname(S)
REPO = os.path.join(os.environ.get("AGENTLENS_DIR", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../.."))), "repos/lru-cache"); NSH = int(os.environ.get("NSH", "8"))
man = open(f"{S}/manifest.jsonl", "w"); ids = []; stats = {}
for rd in sorted(glob.glob(f"{D}/runs/*/pipeline_runs/direct_lru_*/trajectories/bp_*")):
    rid = rd.split("/runs/")[1].split("/")[0]; ids.append(rid)
    r = dict(id=rid, run=os.path.basename(rd), run_dir=rd, model=rd.split("direct_lru_")[1].split("_")[0])
    w = f"{S}/ws/{rid}"; shutil.rmtree(w, ignore_errors=True); shutil.copytree(REPO, w); os.chmod(w, 0o755)
    for f in os.listdir(w): os.chmod(f"{w}/{f}", 0o644)
    p = f"{rd}/full_diff.patch"
    t = open(p, errors="replace").read() if os.path.exists(p) else gzip.open(p + ".gz", "rt", errors="replace").read() if os.path.exists(p + ".gz") else None
    if t is None: r["apply"] = "no_diff"
    else:
        pf = f"{S}/ws/{rid}.patch"; open(pf, "w").write(t)
        r["files"] = re.findall(r"^diff --git a/(\S+)", t, re.M)
        res = subprocess.run(["git", "apply", "--reject", "--whitespace=nowarn", pf], cwd=w, capture_output=True, text=True); os.remove(pf)
        r["apply"] = "ok" if res.returncode == 0 else "partial"
        if res.returncode: r["apply_err"] = res.stderr[-400:]
        r["mod_test"] = "test_cache.py" in r["files"]; r["mod_starter"] = "cache_starter.py" in r["files"]; r["has_cache"] = os.path.exists(f"{w}/cache.py")
    stats[r["apply"]] = stats.get(r["apply"], 0) + 1
    man.write(json.dumps(r) + "\n")
    with tarfile.open(f"{S}/tars/{rid}.tar.gz", "w:gz") as tf:
        for f in os.listdir(w): tf.add(f"{w}/{f}", arcname=f)
for i, rid in enumerate(ids):
    d = f"{S}/shards/{i % NSH:02d}"; os.makedirs(d, exist_ok=True); shutil.copy(f"{S}/tars/{rid}.tar.gz", d)
for k in range(NSH): shutil.copy(f"{S}/0ctrl.tar.gz", f"{S}/shards/{k:02d}/")
print(len(ids), stats)
