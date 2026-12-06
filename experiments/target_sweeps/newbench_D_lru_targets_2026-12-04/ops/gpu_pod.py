"""gpu_pod.py (CPU variant for the LRU target sweep: 4-vCPU cpu3c/cpu3g/cpu5c pods, prefix CLAUDE_POD---cpu-) create <suffix> [gpu] | delete <id> | list [--json] : agent-B GPU pods (prefix CLAUDE_POD---gpu-).
Account from RUNPOD_KEYFILE (default: account A). Every API call retries on 429/5xx/network errors with backoff.
create prints '<id> <host> <port> <cost>' once SSH is up, else 'FAIL <reason>'."""
import json, os, random, sys, time, urllib.error, urllib.request
K = open(os.path.expanduser(os.environ.get('RUNPOD_KEYFILE', '~/keys/runpod_key_A.txt'))).read().strip()
API = 'https://api.runpod.io/v2'; H = {'Authorization': f'Bearer {K}', 'Content-Type': 'application/json'}
IMG = 'runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04'
PREFIX = os.environ.get('POD_PREFIX', 'CLAUDE_POD---') + 'cpu-'
class Fatal(Exception): pass
def call(m, u, b=None, tries=12):
    for t in range(tries):
        try:
            r = urllib.request.Request(u, data=json.dumps(b).encode() if b else None, headers=H, method=m)
            raw = urllib.request.urlopen(r, timeout=60).read().decode(); return json.loads(raw or '{}', strict=False)
        except urllib.error.HTTPError as e:
            body = e.read().decode()[:300]
            if e.code in (429, 500, 502, 503, 504): time.sleep(min(60, 5 * 2 ** t) * random.uniform(0.5, 1)); continue
            raise Fatal(f"{e.code} {body}")
        except Exception as e:
            time.sleep(min(60, 5 * 2 ** t)); last = e
    raise Fatal(f"retries exhausted on {m} {u}")
def mine():
    return [p for p in call('GET', f'{API}/pods?limit=1000')['pods'] if p['name'].startswith(PREFIX)]
def wait_ssh(pid, n=75):
    for _ in range(n):
        q = call('GET', f'{API}/pods/{pid}')
        if q.get('status') == 'ERROR': return None
        d = (q.get('ssh') or {}).get('direct') or {}
        if d.get('host'): return f"{pid} {d['host']} {d['port']} {q.get('cost')}"
        time.sleep(8)
    return None
if __name__ == '__main__':
    cmd = sys.argv[1]
    try:
        if cmd == 'create':
            name = (PREFIX + sys.argv[2])[:63]; gpu = sys.argv[3] if len(sys.argv) > 3 else 'NVIDIA A40'
            ex = [p for p in mine() if p['name'] == name]
            if ex: pid = ex[0]['id']   # adopt an existing pod of the same name (e.g. created by an interrupted call)
            else:
                fl = ['cpu3c', 'cpu3g', 'cpu5c'][int(time.time()) % 3]   # spread across CPU flavors (stock)
                body = {"name": name, "image": "runpod/base:0.6.2-cpu", "cpu": {"id": fl, "vcpuCount": 4}, "disk": 40, "ports": ["22/tcp"], "startSsh": True}
                pid = call('POST', f'{API}/pods', body).get('id')
            r = wait_ssh(pid) if pid else None
            print(r if r else f"FAIL no ssh {pid}")
        elif cmd == 'delete':
            q = call('GET', f'{API}/pods/{sys.argv[2]}'); assert q['name'].startswith(PREFIX), q['name']
            call('DELETE', f'{API}/pods/{sys.argv[2]}'); print('deleted', q['name'])
        else:
            ps = mine()
            if '--json' in sys.argv: print(json.dumps([{k: p.get(k) for k in ('id', 'name', 'status', 'cost')} for p in ps])); sys.exit(0)
            for p in ps: print(p['id'], p['name'], p['status'], p['cost'])
            print('cpu pods', len(ps), 'cost/hr', round(sum(float(p['cost']) for p in ps), 2))
    except Fatal as e:
        print('FAIL', str(e).replace('\n', ' ')[:300])
