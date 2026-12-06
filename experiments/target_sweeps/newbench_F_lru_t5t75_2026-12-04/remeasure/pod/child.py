"""One timed measurement in a fresh process. Untrusted code (cache.py) is imported only AFTER the
reference clocks are saved and the ops are loaded, so patching time/random at import can't affect timing.
usage: child.py MODE OPS_PICKLE CAP [CHK_PICKLE]   MODE in base|cand|null"""
import sys, time
_pc = time.perf_counter; _pt = time.process_time; _cg = time.clock_gettime; _CM = time.CLOCK_MONOTONIC
import pickle, json, os, hashlib
mode, opsf, cap = sys.argv[1], sys.argv[2], int(sys.argv[3])
ops = pickle.load(open(opsf, "rb"))
chk = pickle.load(open(sys.argv[4], "rb")) if len(sys.argv) > 4 else None
sys.path.insert(0, os.getcwd())
w0 = _pc()
if mode == "base":
    from cache_starter import LRUCache
else:
    from cache import LRUCache
import_s = _pc() - w0
res = {"mode": mode, "import_s": import_s}
if mode != "null":
    c = LRUCache(cap)
    t0 = _pc(); m0 = _cg(_CM); p0 = _pt()
    for op, key, val in ops:
        if op < 0.5:
            c.put(key, val)
        else:
            c.get(key)
    t1 = _pc(); m1 = _cg(_CM); p1 = _pt()
    res.update(t=t1 - t0, t_mono=m1 - m0, t_cpu=p1 - p0)
    if chk is not None:   # correctness pass on separate ops, fresh instance; digest of every get()
        ccap, cops = chk
        c2 = LRUCache(ccap); h = hashlib.md5()
        for op, key, val in cops:
            if op < 0.5:
                c2.put(key, val)
            else:
                h.update(str(c2.get(key)).encode()); h.update(b",")
        res["digest"] = h.hexdigest()
sys.stdout.flush()
os.write(1, ("\n__RESULT__ " + json.dumps(res) + "\n").encode())
