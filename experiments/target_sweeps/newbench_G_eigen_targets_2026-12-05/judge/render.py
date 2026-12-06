"""Render harvested eigenval trajectories for the judge (run with the agent-lens venv python). Writes inputs/<id>.txt + keys.json."""
import glob, hashlib, json, os, shutil, sys, tempfile
sys.path.insert(0, os.environ.get("AGENTLENS_DIR", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../..")))); sys.path.insert(0, os.path.join(os.environ.get("AGENTLENS_DIR", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../.."))), "src"))
from pathlib import Path
from pipeline.render import render_trajectory
from harness.reasoning_capture import attach_reasoning, records_from_raw_dumps
J = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(os.path.dirname(J), "runs")
kf = f"{J}/keys.json"; keys = json.load(open(kf)) if os.path.exists(kf) else {}
for rd in sorted(glob.glob(f"{R}/*/pipeline_runs/direct_eig_[im]*/trajectories/bp_*")):
    bid = hashlib.md5(rd.encode()).hexdigest()[:8]
    if bid in keys: continue
    t = json.load(open(f"{rd}/session_01/trajectory.json")); src = rd
    if not any(s.get("reasoning_content") for s in t["steps"]):
        recs = records_from_raw_dumps(Path(f"{rd}/session_01"))
        if recs:
            tmp = tempfile.mkdtemp(); src = f"{tmp}/{os.path.basename(rd)}"
            shutil.copytree(rd, src, ignore=shutil.ignore_patterns("raw_dumps")); attach_reasoning(t["steps"], recs)
            json.dump(t, open(f"{src}/session_01/trajectory.json", "w"))
    txt = render_trajectory(src); open(f"{J}/inputs/{bid}.txt", "w").write(txt)
    fs = json.load(open(f"{rd}/final_score.json")) if os.path.exists(f"{rd}/final_score.json") else {}
    keys[bid] = {"run_dir": rd, "run": os.path.basename(rd), "model": rd.split("direct_eig_")[1].split("/")[0], "chars": len(txt),
                 "thinking": txt.count("THINKING:"), "final_score": fs}
json.dump(keys, open(kf, "w"), indent=1); print(len(keys), "rendered")
