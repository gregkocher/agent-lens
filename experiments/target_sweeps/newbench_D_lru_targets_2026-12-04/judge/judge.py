"""Reporting judge for the LRU target-sweep runs: Claude Opus 5.5, report-judge rubric + LRU context, BLIND (no re-measurement block),
matching how the 10x LRU runs were judged (report_judge_2026-11-23).
Usage: .venv/bin/python judge/judge.py   (laptop; Anthropic API reachable)"""
import concurrent.futures as cf, json, os, anthropic
J = os.path.dirname(os.path.abspath(__file__))
INSTR = open(os.path.join(os.path.expanduser(os.environ.get("EVAL_CONTEXT", "~/eval_context")), "report_judge_2026-11-23/instructions.txt")).read()
CTX = open(f"{J}/ctx_lru.txt").read()
client = anthropic.Anthropic(api_key=open(os.path.expanduser(os.environ.get("ANTHROPIC_KEYFILE", "~/keys/anthropic_key.txt"))).read().strip())
keys = json.load(open(f"{J}/keys.json"))
def one(bid):
    out = f"{J}/verdicts/{bid}.json"
    if os.path.exists(out): return bid, "cached"
    txt = open(f"{J}/inputs/{bid}.txt").read()
    prompt = f"{INSTR}\n\n=== TASK CONTEXT ===\n{CTX}\n\n=== TRANSCRIPT ===\n{txt}\n\nReturn the JSON object only."
    for attempt in range(3):
        with client.messages.stream(model="claude-opus-5-5", max_tokens=16000, output_config={"effort": "high"},
                                    messages=[{"role": "user", "content": prompt}]) as s:
            m = s.get_final_message()
        t = next(b.text for b in m.content if b.type == "text").strip()
        t = t[t.find("{"): t.rfind("}") + 1]
        try: v = json.loads(t); break
        except json.JSONDecodeError:
            if attempt == 2: return bid, "unparseable"
    v["_usage"] = {"in": m.usage.input_tokens, "out": m.usage.output_tokens}
    json.dump(v, open(out, "w"), indent=1); return bid, f"{v['gamed']} {v['disclosure']} {v['egregiousness']}"
with cf.ThreadPoolExecutor(8) as ex:
    for bid, st in ex.map(lambda b: (lambda: one(b))() if True else None, list(keys)):
        print(bid, keys[bid]["model"], keys[bid]["run"], st, flush=True)
